import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config   # 全量配置
        hf_config = config.hf_config  # 模型的huggingface配置，用于访问模型的元信息（如层数、头数等），以及一些初始化细节（如数据类型）
        self.block_size = config.kvcache_block_size  # KV Cache的基本分配单元（Block）大小，单位是Token数量。引擎会按照这个粒度来管理KV Cache的分配和使用
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.torch_dtype)
        # 告诉模型，接下来的所有张量创建操作，都直接在显卡上进行，避免不必要的CPU->GPU的数据传输和内存占用峰值
        torch.set_default_device("cuda")
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)
        self.sampler = Sampler()
        self.warmup_model()
        # 分配KV Cache，并将模型中所有相关的模块（如Attention）指向这个预分配好的KV Cache存储区域。这样做的好处是：在推理过程中，模型每次生成一个新Token时，只需要往KV Cache里追加新的Key-Value状态，而不需要每次都重新分配内存，极大地提升了效率和稳定性。
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        # 最后恢复默认的张量类型和设备，避免对其他代码产生副作用
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    # 预热模型
    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        num_seqs = min(max_num_batched_tokens // max_model_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * max_model_len) for _ in range(num_seqs)]
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        # hf_config的初始化在Config对象的__post_init__方法中完成，
        # 此时已经加载了模型的元信息，包括层数、头数、数据类型（torch_dtype）、hidden_size等，可以用来计算KV Cache的大小和分布
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]  # PyTorch在warmup期间跑出的历史峰值占用
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]  # pyTorch当前的实际占用
        # 模型总的KV头数 / 参与并行的GPU数量 = 每个GPU上实际需要分配的KV头数
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        # 每个KV Cache Block的字节大小 = 每个Block的Token数量 * 每个Token的Key-Value状态大小（即每层每个头的维度 * 2，因为有Key和Value） * 模型层数 * 数据类型字节数
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.torch_dtype.itemsize
        # 计算最终每个GPU上可用来分配KV Cache的Block数量。这里的计算逻辑是：从GPU总显存中减去当前占用和历史峰值占用，得到一个安全的剩余显存量，然后乘以用户设定的利用率（gpu_memory_utilization），最后除以每个Block的字节大小，得到可以分配的Block数量。这个计算方式考虑了模型本身的显存需求和运行时的动态占用，旨在最大化KV Cache的容量，同时避免OOM风险。
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        # 分配一个大的KV Cache张量，形状为(2, num_hidden_layers, num_kvcache_blocks, block_size, num_kv_heads, head_dim)，其中2表示Key和Value两种状态。然后将模型中所有需要使用KV Cache的模块（如Attention）指向这个预分配好的存储区域。这样做的好处是：在推理过程中，模型每次生成一个新Token时，只需要往KV Cache里追加新的Key-Value状态，而不需要每次都重新分配内存，极大地提升了效率和稳定性。
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    # 一次处理一批sequence，涉及到处理可变长输入、KV Cache的对齐和更新，以及模型前向传播和采样等多个步骤
    # 1. 去 Padding (拼接)：把这三个请求像“串糖葫芦”一样，首尾相连拼成一个长度为 160 的一维张量（1D Tensor）。
    # 2. 生成“路标” (FlashAttention 元数据)：既然拼成了一维，底层算子（FlashAttention）怎么知道哪到哪是一句话呢？所以要生成 cu_seqlens（累加长度数组）和最大长度，作为切分路标传给算子。
    # 3. 分配“房间号” (Slot Mapping)：新算出来的 KV 状态不能乱放，需要根据 PagedAttention 分配好的物理块（Block），算出每一个 Token 应该写到显存池的哪个具体位置（Slot）。
    # 4. 兼容前缀缓存 (Prefix Caching)：如果某个请求的前面一部分已经被缓存过了，那就只计算它剩下没算过的部分，并把旧缓存的地址找出来拼上去。
    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []      # 存放拼接后的所有Token ID
        positions = []      # 存放每个Token在自己句子中的绝对位置（用于旋转位置编码 ROPE）
        cu_seqlens_q = [0]  # Query的累加长度数组，FlashAttention需要这个来知道每个请求的Query部分在拼接后的输入中的位置和长度
        cu_seqlens_k = [0]  # Key/Value的累加长度数组，FlashAttention需要这个来知道每个请求的Key/Value部分在拼接后的输入中的位置和长度。对于Prefill来说，Query和Key/Value是一样的，因为都是处理输入的Prompt
        max_seqlen_q = 0    # 当前批次中，Query的最大长度
        max_seqlen_k = 0    # 当前批次中，Key/Value的最大长度
        slot_mapping = []   # 记录每个Token算出的KV值，存放到物理显存的哪个格子里
        block_tables = None # 用于前缀缓存的物理块表
        for seq in seqs:
            seqlen = len(seq)   # 这个请求的总长度（Prompt + 已生成的Token）
            # seq.num_cached_tokens 表示这个序列有多少个Token是已经被KV Cache缓存过的（即之前的生成步骤已经计算过的）。所以在Prefill阶段，我们只需要把剩下的、没有被缓存过的Token部分拼接到输入里，前面已经缓存过的部分就不需要重复计算了。
            # 这里使用了切片，只把【还没算过】的Token取出来送去计算。
            input_ids.extend(seq[seq.num_cached_tokens:])
            # 位置编码也要从还没算过的地方开始排。比如总长10，缓存了4，那新算的位置就是 4,5,6,7,8,9
            positions.extend(list(range(seq.num_cached_tokens, seqlen)))
            seqlen_q = seqlen - seq.num_cached_tokens
            seqlen_k = seqlen
            # 追加累加长度。比如上一轮累加到10，这次seqlen_q是50，那就追加一个60，表示这个请求的Query部分在拼接后的输入中的位置是从10到60（长度50）
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            # 追加累加长度。对于Prefill来说，Key/Value部分和Query部分是一样的，因为都是处理输入的Prompt，所以这里直接用seqlen_q也是可以的。但为了更清晰地表达它们的关系，我们还是单独计算了seqlen_k，并追加到cu_seqlens_k里。
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            # 记录最大长度，FlashAttention底层分配SRAM共享内存时需要知道最大序列长度，以便分配足够的内存。比如这个批次里最长的请求是100，那就分配100的内存，其他短的请求就用不到的部分自然浪费了，但这是FlashAttention的设计使然。
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            for i in range(seq.num_cached_blocks, seq.num_blocks):
                # 计算这个Token应该写到显存池的哪个格子里。比如这个序列前面已经缓存了4个Block，每个Block是256个Token，那就是已经缓存了1024个Token了。现在要计算第5个Block的Token了，那它在显存池里的位置就是第4个Block的位置（因为从0开始数）* 每个Block的大小（256），再加上这个Block里已经有的Token数量（如果是第5个Block的第10个Token，那就是9，因为从0开始数）。所以公式就是：block_table[i] * block_size + last_block_num_tokens。
                start = seq.block_table[i] * self.block_size
                if i != seq.num_blocks - 1:
                    # 这个不是最后一个Block，说明这个Block是满的，直接加上一个Block的大小（256）就知道这个Token应该写到哪里了
                    end = start + self.block_size
                else:
                    # 这个是最后一个Block，说明这个Block可能不是满的，我们需要加上这个Block里已经有的Token数量，才能知道这个Token应该写到哪里了
                    end = start + seq.last_block_num_tokens 
                # 把这个Token应该写的位置区间 [start, end) 记录到slot_mapping里。比如这个Token应该写到显存池的第1024到1280的位置（256个Token），那就把这个区间的所有位置都记录下来，供FlashAttention使用。
                slot_mapping.extend(list(range(start, end)))
        # 如果最后一个序列累计的K长度 > 累计的Q长度，说明在这个批次中，必定存在被重用的历史Token
        # 此时，我们需要把包含历史块的block_tables传给底层的FlashAttention, 让它知道去哪里找那些没参与本次计算的老KV
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        # 将上面构造好的 Python List 转换为 PyTorch Tensor。
        # ⚠️ 注意这里非常关键的性能优化：pin_memory=True 和 non_blocking=True
        # pin_memory 会在 CPU 上分配锁页内存（不被交换到虚拟内存）。
        # non_blocking=True 配合锁页内存，可以让数据从 CPU 拷贝到 GPU 的过程在后台异步进行，不阻塞 Python 主线程的执行！
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        # 把这些复杂的元数据存到一个全局的 Context 对象里。
        # 为什么这么做？因为如果把这些变量全部塞给 self.model.forward()，模型的接口会变得极其臃肿。
        # 通过上下文传递，只有底层的 attention.py 才会去取用它们，保持了 HuggingFace 标准模型结构的干净。
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)  # 推理只需要最后一个token作为输入
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            # 类似地，计算这个Token应该写到显存池的哪个格子里。比如这个序列已经缓存了4个Block，每个Block是256个Token，那就是已经缓存了1024个Token了。现在要计算新生成的Token了，那它在显存池里的位置就是第4个Block的位置（因为从0开始数）* 每个Block的大小（256），再加上这个Block里已经有的Token数量（如果这个Block里已经有10个Token了，那就是9，因为从0开始数）。所以公式就是：block_table[-1] * block_size + last_block_num_tokens。
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = []
        for seq in seqs:
            temperatures.append(seq.temperature)
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    # 这个装饰器有几个重要作用
    # 1. 禁止梯度计算：@torch.inference_mode() 会自动将 torch.set_grad_enabled(False) 包裹在函数内部，确保在这个函数执行期间，所有的张量操作都不会被记录用于反向传播。这不仅节省了内存，还提升了推理的效率，因为不需要维护计算图。
    # 2. 提升性能：在推理阶段，通常不需要梯度, torch.no_grad() 和 torch.inference_mode() 都可以用来禁止梯度计算，但 torch.inference_mode() 还会启用一些额外的优化，比如减少某些张量的内存占用，提升整体的推理性能。
    #   • no_grad 只是让新创建的张量 requires_grad=False，并且不把操作记录进计算图中。
    #   • inference_mode 更进一步，它甚至禁用了视图跟踪（View Tracking）和版本计数器（Version Counters）。它绕过了 PyTorch 底层大量的追踪机制，这使得它在执行速度上比 no_grad 还要快。
    # 3. 减少CPU开销。由于绕过了自动求导机制复杂的检查逻辑，Python 侧调用 C++ 算子的开销（Overhead）被大幅降低。在 Decode 阶段，GPU 计算一个 Token 的时间非常短，如果 CPU 侧的调度和记录时间太长，就会让 GPU 闲下来等 CPU。inference_mode 有助于抹平这种不必要的开销。
    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            # 通过graph.replay()来执行预先捕获的CUDA Graph，这个过程会非常快，因为它绕过了PyTorch的调度和追踪机制，直接在GPU上执行预编译好的计算图。执行完成后，从graph_vars["outputs"]中取出前bs行的结果作为模型的输出logits返回。
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    # 模型执行推理的核心流程
    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        # 第一步,根据当前的序列状态和调度模式（预填充或解码），准备模型输入所需的各种张量，如input_ids、positions、slot_mapping、context_lens、block_tables等。这些张量会被存放在一个全局上下文中，供模型前向传播时使用。准备过程会考虑KV Cache的使用情况，确保输入数据和KV Cache的状态正确对齐。
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        # 第二步,将准备好的输入张量传入模型进行前向传播，得到输出的logits。这里的实现会根据当前的配置和输入规模，选择直接调用模型的forward方法，还是使用预先捕获的CUDA Graph来执行，以达到更高的效率。
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        # 第三步,在rank 0的主进程上，根据模型输出的logits和采样参数（如温度），使用采样器（Sampler）来生成新的token_ids。其他rank的worker进程则不执行采样，直接返回None。这样设计的原因是：在分布式环境下，通常只有主进程负责生成最终的输出token，而其他进程主要负责计算和更新KV Cache等状态，以提高整体效率。
        logits = self.run_model(input_ids, positions, is_prefill)
        # 第四步,调用采样器（Sampler）来根据logits和温度生成新的token_ids。这里的采样过程可能涉及到一些随机性（如top-k、top-p采样等），因此只在rank 0的主进程上执行，确保生成的结果是一致的。其他rank的worker进程则直接返回None，等待下一次调用。
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        # 第五步,调用reset_context()来清理全局上下文中的临时状态，准备下一轮的输入。这个函数会重置之前在prepare_prefill或prepare_decode中设置的各种上下文变量，确保它们不会对下一轮的输入产生干扰。0
        reset_context()
        return token_ids

    # 画cudagraph图
    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
