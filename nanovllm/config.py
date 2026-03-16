import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass
class Config:
    model: str   # 模型路径，必须是一个包含Hugging Face权重与配置的本地目录
    max_num_batched_tokens: int = 16384   # 单次前向传播（Forward）能够处理的最大Token总数。在Prefill阶段起限制作用，长文本请求会本拦在这条线以下
    max_num_seqs: int = 512   # 单次Batch能够同时处理的最大请求（序列）数量。主要在Decode阶段决定了并发能力
    max_model_len: int = 4096 # 引擎允许的一个序列的最大上下文长度（包含Prompt和生成的文本）。如果超过这个长度，该序列会被截断或终止
    gpu_memory_utilization: float = 0.9 # profiling阶段用于分配KV Cache的线粗占用比例上限。0.9白哦是用掉当前剩余可用显存的90%来做KV Cache存储池
    tensor_parallel_size: int = 1       # 张量并行（TP）的大小。即将模型权重切分到多少张GPU上并行推理，支持1~8
    enforce_eager: bool = False         # 如果设置为True，则强制使用急切执行模式，不使用类似CUDA Graph等图捕获加速优化（具体取决于底层的算子实现逻辑）
    hf_config: AutoConfig | None = None # 存放用transformers.AutoConfig加载出来的原始模型元数据（如层数、头数等），在初始化后生成，用户不需要手动传
    eos: int = -1   # 结束符（End of Sequence）的TokenID。引擎会在运行中通过Tokenizer获取真实值，并在这里缓存用于判断序列生成是否结束
    kvcache_block_size: int = 256  # PagedAttention中KV Cache的基本分配单元（Block）大小。必须是256的倍数。vLLM官方通常用16
    num_kvcache_blocks: int = -1  # 引擎可用的KV Cache Block总数。启动时有Profiler（内存预估器）自动计算填入，用户通常不需要手动管理。

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        assert self.max_num_batched_tokens >= self.max_model_len
