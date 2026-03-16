from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        # prefill
        scheduled_seqs = []
        num_seqs = 0
        num_batched_tokens = 0
        while self.waiting and num_seqs < self.max_num_seqs:
            seq = self.waiting[0]
            # 调度约束检查，必须同时满足两个条件：
            # 1. 计算量约束 (Computational Budget): 确保单次Prefill处理的总Token数不会过大，避免单步计算时间过长或在计算过程中OOM。
            # 2. 内存容量约束 (Memory Capacity): 确保有足够的空闲KV Cache物理块来存储整个序列的Key-Value状态。
            if num_batched_tokens + len(seq) > self.max_num_batched_tokens or not self.block_manager.can_allocate(seq):
                break
            num_seqs += 1
            # 分配KV Cache资源，并将这个序列的状态改为RUNNING
            self.block_manager.allocate(seq)
            num_batched_tokens += len(seq) - seq.num_cached_tokens
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            self.running.append(seq)
            scheduled_seqs.append(seq)
        # 成功调度到了任何Prefill任务，就立即返回
        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        while self.running and num_seqs < self.max_num_seqs:
            seq = self.running.popleft() # 拿出最新进入运行队列的序列
            # 检查KV Cache是否还能再塞下一个Token
            while not self.block_manager.can_append(seq):
                # 内存不足，出发抢占（preemption）
                if self.running:
                    self.preempt(self.running.pop())  # 牺牲队尾的（最新进来的）序列
                else:
                    self.preempt(seq)  # 只剩下这个序列了，也只能牺牲它自己了
                    break
            else:
                num_seqs += 1
                self.block_manager.may_append(seq) # 需要的话，就分配一个新的block
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))  # 保持队列原本顺序
        return scheduled_seqs, False

    # 抢占（preemption）函数：将一个正在运行的序列暂停，并将它放回等待队列的最前面。同时，释放它占用的KV Cache资源
    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> list[bool]:
        for seq, token_id in zip(seqs, token_ids):
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
