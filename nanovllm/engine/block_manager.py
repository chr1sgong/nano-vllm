from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:

    def __init__(self, block_id):
        # 块的唯一物理索引。底层在显存中预先分配了一大块连续的Tensor作为KV Cache池。
        self.block_id = block_id
        # 引用计数。表示当前有多少个序列（Sequence）正在使用这个物理块。它是实现Prefix Caching (前缀缓存) 和多个请求共享Prompt的关键。
        self.ref_count = 0
        # 块内容的hash值。用于Prefix Caching. 通过对块内包含的Token以及之前块的hash值计算出一个唯一的Hash。
        # 新请求到来时，引擎通过对比Hash值来判断是否可以复用已有的旧块，从而省去这段KV Cache的计算和内存占用。
        self.hash = -1
        # 记录了这个物理块当前实际存放的Token ID列表。
        self.token_ids = []

    # 当一个块被填满或被处理完毕时，更新它的hash值和记录的Token ID. 这让它正式成为一个“带特征”的块，可以被放入hash表中供后续的序列进行匹配和复用
    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    # 当一个原本空闲的块被重新分配给新的计算任务时调用，它将引用计数初始化为1，并清空旧的hash值和Token记录，相当于把这个"物理块"重置成一个干净的状态，准备好迎接新的数据和计算了。
    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        # 创建Block对象列表，代表了引擎中所有的物理块。每个Block对象都包含了它的唯一ID、当前的引用计数、hash值和存储的Token ID列表。
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        # 一个字典，用于维护hash值到物理块ID的映射关系。当一个序列需要分配KV Cache时，引擎会计算出它每个块的hash值，并通过这个字典来快速查找是否有已经存在的块可以复用。
        self.hash_to_block_id: dict[int, int] = dict()
        # 双端队列，用于存储空闲物理块的ID。初始化时，所有物理块都是空闲的，所以这个队列里包含了所有块的ID。当一个块被分配出去时，它的ID会从这个队列中弹出；当一个块被释放回收时，它的ID会被添加回这个队列。
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        # 一个集合，用于存储当前正在被使用的物理块ID。当一个块被分配出去时，它的ID会被添加到这个集合中；当一个块被释放回收时，它的ID会从这个集合中移除。这个集合主要用于快速判断一个块是否正在被使用，特别是在处理Prefill阶段的序列调度和抢占逻辑时非常有用。
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    # 从空闲块队列中分配一个块，并将它的状态更新为正在使用。
    # 这个函数会被调度器在Prefill阶段尝试调度一个等待中的序列时调用，以确保在内存资源上满足要求。
    def _allocate_block(self, block_id: int) -> Block:
        block = self.blocks[block_id]
        assert block.ref_count == 0
        block.reset()
        # 从free_block_ids中弹出这个块的ID，并添加到used_block_ids集合中，表示这个块现在正在被使用了。这个状态更新对于后续的调度和抢占逻辑非常重要，因为它让引擎能够准确地跟踪哪些块是空闲的，哪些块是被占用的，从而做出正确的调度决策。
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        return self.blocks[block_id]

    def _deallocate_block(self, block_id: int) -> Block:
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    # 判断是否有足够的空闲块来分配给这个序列。一个序列需要的块数量由它的Token数量和每块的大小决定。
    # 这个函数在调度器尝试将一个等待中的序列调度到Prefill阶段时被调用，以确保在计算资源和内存资源上都满足要求。
    def can_allocate(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= seq.num_blocks

    # 为一个序列分配块资源，并更新它的块表（block_table）。这个函数在调度器成功将一个等待中的序列调度到Prefill阶段时被调用，负责为这个序列分配KV Cache资源。
    def allocate(self, seq: Sequence):
        # 确保一个刚刚从等待队列（waiting）被调度出来的 Sequence，按理说它身上绝对不应该挂着任何物理块
        assert not seq.block_table
        h = -1
        cache_miss = False
        # 遍历sequence需要的每个块，尝试通过hash值来判断是否有可以复用的块。如果有，就直接复用；如果没有，就从空闲块队列中分配一个新的块。
        # 工业界KV Cache可能放在GPU显存，也可能放在CPU内存，甚至SSD上。无论如何，分配和管理这些块的逻辑都是类似的。通过hash值来实现前缀缓存（Prefix Caching）是提升性能的关键，因为它可以让多个请求共享相同的Prompt部分，从而节省计算资源和内存占用。
        for i in range(seq.num_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h) if len(token_ids) == self.block_size else -1
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                cache_miss = True
            if cache_miss:
                block_id = self.free_block_ids[0]
                block = self._allocate_block(block_id)
            else:
                seq.num_cached_tokens += self.block_size
                if block_id in self.used_block_ids:
                    block = self.blocks[block_id]
                    block.ref_count += 1
                else:
                    block = self._allocate_block(block_id)
            if h != -1:
                block.update(h, token_ids)
                self.hash_to_block_id[h] = block_id
            seq.block_table.append(block_id)

    # 释放一个序列占用的块资源，并更新它的块表（block_table）。这个函数在调度器抢占一个正在运行的序列时被调用，负责回收这个序列占用的KV Cache资源。
    # 工业界的实现通常不是直接把这个序列占用的块资源全部释放掉，而是把它们放回一个LRU（最近最少使用）的空闲块池里，以便后续的序列能够优先复用这些刚刚被释放的块，从而提高缓存命中率和整体性能。
    # 甚至会在显存不足的情况下逐级换出到CPU内存，SSD等更慢的存储介质上，以牺牲一定的访问速度来换取更大的缓存容量和更高的命中率。
    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        block_table = seq.block_table
        last_block = self.blocks[block_table[-1]]
        if len(seq) % self.block_size == 1:
            assert last_block.hash != -1
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)
            block_table.append(block_id)
        elif len(seq) % self.block_size == 0:
            assert last_block.hash == -1
            token_ids = seq.block(seq.num_blocks-1)
            prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1
            h = self.compute_hash(token_ids, prefix)
            last_block.update(h, token_ids)
            self.hash_to_block_id[h] = last_block.block_id
        else:
            assert last_block.hash == -1
