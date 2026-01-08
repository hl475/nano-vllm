<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# Nano-vLLM

A lightweight vLLM implementation built from scratch.

## Key Features

* 🚀 **Fast offline inference** - Comparable inference speeds to vLLM
* 📖 **Readable codebase** - Clean implementation in ~ 1,200 lines of Python code
* ⚡ **Optimization Suite** - Prefix caching, Tensor Parallelism, Torch compilation, CUDA graph, etc.

## Installation

```bash
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
```

## Model Download

To download the model weights manually, use the following command:
```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## Quick Start

See `example.py` for usage. The API mirrors vLLM's interface with minor differences in the `LLM.generate` method:
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

## Benchmark

See `bench.py` for benchmark.

**Test Configuration:**
- Hardware: RTX 4070 Laptop (8GB)
- Model: Qwen3-0.6B
- Total Requests: 256 sequences
- Input Length: Randomly sampled between 100–1024 tokens
- Output Length: Randomly sampled between 100–1024 tokens

**Performance Results:**
| Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|----------------|-------------|----------|-----------------------|
| vLLM           | 133,966     | 98.37    | 1361.84               |
| Nano-vLLM      | 133,966     | 93.41    | 1434.13               |


## Architecture and Flow

The codebase mirrors vLLM’s request lifecycle in a compact form:

- **Configuration** (`nanovllm/config.py`): A `Config` dataclass validates model path, KV cache block size, max model length, tensor parallel size, and loads the Hugging Face config. It caps `max_model_len` to the model’s positional limit and ensures batching constraints are sane.
- **Front door** (`nanovllm/llm.py` → `engine/llm_engine.py`): `LLM` extends `LLMEngine`, which builds a tokenizer, a `Scheduler`, and one or more `ModelRunner` processes (using `torch.multiprocessing` + NCCL). Rank 0 owns scheduling and sampling; extra ranks share work via shared memory events.
- **Request ingestion**: `LLMEngine.add_request` tokenizes prompts (or accepts token IDs) into `Sequence` objects. A `Sequence` tracks prompt vs. generated tokens, KV-cache block table, cached prefix length, temperature, max tokens, and EOS handling.
- **Scheduling loop** (`LLMEngine.generate`): The main loop repeatedly calls `step()` until all sequences finish:
  1. **Schedule** (`Scheduler.schedule`): Prefill stage packs as many waiting sequences as allowed by `max_num_seqs`, `max_num_batched_tokens`, and KV cache availability. Decode stage iterates over running sequences, optionally preempting to free KV blocks when needed.
  2. **Run model** (`ModelRunner.call("run")`): Prefill builds packed inputs with cumulative sequence lengths and optional block tables for prefix caching; decode feeds only the last token per sequence with its slot mapping. `ModelRunner` warms up once, allocates KV cache tensors sized from available GPU memory, and (when not enforcing eager) captures CUDA graphs for fast decode.
  3. **Sampling** (`layers/sampler.py`): Rank 0 applies temperature-based sampling over logits to pick the next token for each sequence.
  4. **Post-process** (`Scheduler.postprocess`): Appends sampled tokens, flips status to FINISHED on EOS or max token budget, and deallocates KV blocks.
- **KV cache & prefix reuse** (`engine/block_manager.py`): Token blocks are hashed (`xxhash`) so identical prefixes across requests reuse cache entries. Blocks track reference counts; allocation/deallocation keeps `free_block_ids` and `used_block_ids` in sync. `may_append` grows block tables during decode and finalizes hashes when a block fills.
- **Tensor parallel support**: When `tensor_parallel_size > 1`, `LLMEngine` spawns extra `ModelRunner` processes. Rank 0 writes commands to shared memory; other ranks block on events, execute the same call, and synchronize through NCCL barriers.
- **Context plumbing** (`utils/context.py`): Prefill/decode builds pinned-memory tensors for `input_ids`, positions, cumulative lengths, slot mappings, and block tables, then transfers them to CUDA and publishes them to attention kernels via a lightweight context object.
- **Outputs**: Finished sequences are gathered in submission order and detokenized to `{ "text": ..., "token_ids": ... }`. Optional tqdm displays live prefill/decode throughput.

This end-to-end flow fits in ~1.2k lines, making it easy to trace from `LLM.generate` down to KV-cache management and sampling.

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=GeeeekExplorer/nano-vllm&type=Date)](https://www.star-history.com/#GeeeekExplorer/nano-vllm&Date)
