import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        self.ps = []
        self.events = []
        # Python启动多进程的几种方式：fork、spawn、forkserver
        # fork：父进程复制一份自身，子进程和父进程共享内存空间
        # spawn：父进程创建一个新的Python解释器，子进程和父进程不共享内存空间
        # forkserver：父进程创建一个新的Python解释器，子进程和父进程不共享内存空间
        # 为什么用spawn？
        # 在含有CUDA操作的Pytorch程序中，强烈建议（甚至强制）使用spawn模式，fork直接克隆父进程极易导致CUDA环境崩溃（比如死锁报错 CUDA initializaion...）
        # spwan则会启动一个干净全新的Python解释器
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            # Event是一个跨进程的事件锁机制。用于进程间通信，比如：主进程准备好了数据，发送信号（events.set()），让其他在等待的worker进程接收到通知后一起开始前向传播，保证各张卡的进度严格对齐。
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        # 主进程自己跑一个ModelRunner (Rank 0)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        # 注入分词器的eos_token_id
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        # 注册退出函数，确保程序退出时能正确清理资源
        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    # 执行单步推理
    def step(self):
        # 调度器根据当前的系统负载（如KV Cache剩余量、最大并发数等）和等待队列，决定这一步要处理哪些序列
        seqs, is_prefill = self.scheduler.schedule()
        # 模型运行器执行前向传播，得到新生成的token_ids
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        # 调度器接收新生成的token_ids, 将它们追加到对应的Sequence对象中。同时，检查是否有序列达到了终止条件，参考具体实现
        self.scheduler.postprocess(seqs, token_ids)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        # 计算当前步骤处理的token数量。预填充阶段为正数（处理的总token数），解码阶段为负数（-batch_size）。
        # 使用正负号是为了在generate循环中区分两种模式，以分别计算吞吐量。
        num_tokens = sum(len(seq) for seq in seqs) if is_prefill else -len(seqs)
        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        # 这是一个进度条
        if use_tqdm:
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        # 为每个prompt添加一个生成请求
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        # 不断调用step()，直到所有请求都完成
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if use_tqdm:
                if num_tokens > 0:
                    prefill_throughput = num_tokens / (perf_counter() - t)
                else:
                    decode_throughput = -num_tokens / (perf_counter() - t)
                pbar.set_postfix({
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                if use_tqdm:
                    pbar.update(1)
        # 回复原始输入顺序
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        # 将token_ids解码成文本
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        if use_tqdm:
            pbar.close()
        return outputs
