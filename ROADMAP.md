# The Roadmap

Six stages (plus a half-step on RL post-training). Each one ends with **exit criteria**: concrete things you must be able to do before moving on. The stages compound: Stage 2 assumes you can profile; Stage 3 assumes you understand collectives.

> **How to read this file:** pick your stage, read only that section, build the matching project in [PROJECTS.md](PROJECTS.md), and come back when the exit criteria are true. Struggle first, search second, ask third.

**Jump to:** [Stage 0](#stage-0-foundations) · [Stage 1](#stage-1-single-gpu-fluency) · [Stage 2](#stage-2-single-node-multi-gpu-and-real-serving) · [Stage 2.5](#stage-25-rl-post-training) · [Stage 3](#stage-3-multi-node-training-and-distributed-inference) · [Stage 4](#stage-4-platform-engineering) · [Stage 5](#stage-5-frontier-performance-and-scale) · [Cross-cutting skills](#cross-cutting-skills)

---

## Stage 0: Foundations

> **Goal:** be dangerous in a terminal, literate in the units of the field, and able to reason about bytes and bandwidth.
> **Prereq:** you can write code in some language.
> **Skip if:** you've operated Linux servers and know what a GPU's HBM bandwidth is.

The most common reason people bounce off AI infra is not AI; it's that they can't debug a container, read a profiler, or reason in bytes. Fix that first. It is a bounded amount of work, and everything above depends on it.

### Skills checklist

- [ ] **Linux:** processes, threads, `cgroups`/namespaces, virtual memory, page cache, `htop`/`iotop`/`nvtop`, `ssh`, `tmux`, `systemd`, `dmesg`
- [ ] **Python at infra level:** packaging (`uv`/`pip`), virtualenvs, type hints, `asyncio` basics, generators, and reading someone else's stack trace
- [ ] **Containers:** images vs layers, `Dockerfile`, volumes, user/UID issues, and GPU passthrough (`--gpus all`)
- [ ] **Kubernetes basics:** pod, deployment, job, service, configmap, `kubectl logs/exec/describe`, and *why* a pod is `Pending`
- [ ] **Networking:** IP/TCP, DNS, latency vs bandwidth, NICs, and the idea of RDMA/InfiniBand (not the details yet)
- [ ] **Storage:** POSIX vs object storage, the S3 API, throughput (GB/s) vs IOPS, and why many small files are poison for training
- [ ] **Units and precision:** bytes vs GB vs GiB, FLOPs vs FLOPS, TFLOPS vs effective TFLOPS, fp32/fp16/bf16/fp8/int8/int4, and what each costs in bytes
- [ ] **Python profiling:** `cProfile`, `py-spy`, and reading a flame graph

### The three numbers to internalize

| Quantity | Order of magnitude | Why it matters |
|---|---|---|
| HBM bandwidth (H100) | ~3.35 TB/s | Most LLM inference at batch 1 is *bandwidth*-bound, not compute-bound |
| NVLink (H100) | ~900 GB/s per GPU | Intra-node tensor parallelism lives or dies here |
| InfiniBand (NDR, per port) | ~50 GB/s | Inter-node all-reduce is ~18x slower than NVLink; this drives every multi-node design |

### Estimate before you measure

The habit that separates infra engineers from framework users is that they **write down a predicted number before running anything**. Not to be right, but to be *wrong in an informative way*: an estimate that is 3x off tells you which term you forgot.

Before any benchmark in this repo, answer the five data-movement questions in [HARDWARE.md](HARDWARE.md#0-the-five-questions-start-here-every-time):

> **What must move? How much? How many times? Through which interface? Who must wait for it?**

Then compare against the memory hierarchy. **If your plan needs more bandwidth than an interface has, the plan is impossible** — and you learned that in five minutes with a pencil instead of a week with a profiler.

This is a trainable skill, and it is trained by being wrong repeatedly in private. See Lab 0 below.

### Debug like a scientist

Most of this job is figuring out why something that should be fast is slow, or why a run that should finish is hung. The method is the same every time:

1. **Reproduce it small.** Get the shortest command and input that still fails.
2. **Locate the layer.** CPU, memory, disk, network, kernel, scheduler, or model — use observations from this stage, not guesses.
3. **Change one variable.** Record what each observation eliminates; if you changed two things, you learned nothing.
4. **Write the falsifying test.** State what you expect to see if your hypothesis is right, then run it.
5. **Bisect.** Disable halves of the pipeline, step ranges, or ranks, and keep a timeline of facts.

When stuck, read [The Art of Debugging](https://github.com/stas00/the-art-of-debugging) or work through the runbooks in the [cluster-ops cheatsheet](cheatsheets/cluster-ops.md).

### Labs

0. **Predict, then measure (do this one first).** Before running anything, write down five predictions with units: (a) the size of a 7B model in bf16, (b) peak tok/s decoding it on your GPU (bandwidth ÷ weight bytes), (c) your machine's memory bandwidth, (d) the time to read a 10 GB file from disk, (e) the time to send 1 GB over your network. Then measure all five. Score yourself: within 2x is competent, within 20% is good. **For every miss, name the term you forgot.** This single lab builds more intuition than any course, and it is the habit every later stage depends on.
0b. **Parameter accounting (the CS336 A1 discipline).** Do this entirely on paper first. For four model sizes and two context lengths, hand-compute a full forward pass broken out by component — **embedding, attention, MLP, and the LM head** — separating *parameters*, *FLOPs*, and *memory reads*. Then, before measuring anything, answer: **how do the component proportions shift as context length grows?** Finally verify one configuration on a real GPU with `torch.profiler`. The point is not the arithmetic; it is that you predicted the *shape* of the cost curve before touching hardware. **The result to look for:** for an 8B-class GQA model the MLP holds roughly 60% of the parameters at *any* context, but the attention score term (`QKᵀ`, which scales with context) goes from about **1.5% of FLOPs at 512 tokens to over 90% at 32k**. Parameters are constant; the cost curve is not. That single realization is why long-context serving needs different optimizations from short-context serving, and you should be able to state it before running anything.
1. **Bytes by hand.** For a 7B-parameter model, compute the size in fp32 / bf16 / fp8 / int4. Then compute the *training* memory including gradients and Adam states. Then the *serving* memory including KV cache. Verify against reality with `torch.cuda.memory_summary()`.
2. **Read a GPU.** Run `nvidia-smi -q`, `nvidia-smi dmon`, and `dcgmi dmon`. Identify power draw, memory used, SM utilization, and temperature under load.
3. **Containerize with a GPU.** Write a `Dockerfile` that runs a torch program with CUDA access, run it with `--gpus all`, and prove `torch.cuda.is_available()` inside.
4. **Measure bandwidth.** Write a benchmark that copies 1 GB through RAM, through disk (page cache vs `O_DIRECT`), and across PCIe to the GPU. Report GB/s for each. You now know the hierarchy.
5. **Find a bottleneck.** Run a deliberately slow data-loading loop; use `htop`/`iotop`/`py-spy` to identify whether CPU, disk, or GPU is the limit.

### Free resources

| Resource | Why |
|---|---|
| [MIT Missing Semester](https://missing.csail.mit.edu/) | Shell, git, debugging, profiling, the actual prereqs |
| [MIT 6.172 Performance Engineering](https://ocw.mit.edu/courses/6-172-performance-engineering-of-software-systems-fall-2018/) | Makes you think in cache lines and cycles |
| [Kubernetes docs + "Kubernetes the Hard Way"](https://github.com/kelseyhightower/kubernetes-the-hard-way) | Understand K8s instead of cargo-culting it |
| [Brendan Gregg: Systems Performance](https://www.brendangregg.com/systems-performance-2nd-edition-book.html) | The USE method; free chapters online |
| [Latency Numbers Every Programmer Should Know](https://gist.github.com/jboner/2841832) | Memorize these |
| [Machine Learning Systems (CS249r)](https://mlsysbook.ai/) | Harvard's open textbook. Free, broadest curriculum here; pairs with Stage 0's estimation habit |
| [Systems thinking cheatsheet](cheatsheets/systems-thinking.md) | Little's Law, the utilization trap, Amdahl, and the critical path |
| [Stanford CS336: Language Modeling from Scratch](https://stanford-cs336.github.io/) | Start watching now; it pays off in Stage 1 |

### Exit criteria

- You can state, without looking it up, why a 7B model needs ~14 GB of free VRAM in bf16 *before* activations.
- You can run a GPU container and show `nvidia-smi` output from inside it.
- You know your machine's memory bandwidth, disk bandwidth, and PCIe generation.
- You can look at a stuck process and say whether it's CPU-, memory-, IO-, or GPU-bound.
- **You predicted five numbers before measuring them and got them within 2x**, and for each miss you can name the term you forgot.
- **You can answer the five data-movement questions for any workload** (what moves, how much, how many times, through which interface, who waits) and say which interface is the binding constraint.
- Given a proposed design, you can rule it out in under five minutes if it exceeds a bandwidth or capacity limit.

**Common trap:** collecting courses. Do the labs; skip anything that doesn't end in a number.

**The deeper trap:** measuring before predicting. A benchmark tells you *what* happened; an estimate tells you *why*, and whether you are near the physical limit or 5x away from it. Engineers who only measure can optimize a system that was never the bottleneck.

---

## Stage 1: Single-GPU fluency

> **Goal:** own one GPU end to end: train, fine-tune, serve, profile, and predict.
> **Prereq:** Stage 0.
> **Skip if:** you've profiled a training run and can compute a KV cache size.

### Skills checklist

- [ ] **PyTorch internals that matter:** autograd, `dtype`s, the caching allocator, `torch.cuda.memory_summary()`, `torch.compile`, `torch.amp`
- [ ] **Precision:** bf16 vs fp16 (and when loss scaling is required), fp8 on modern GPUs, and where numerical error actually shows up
- [ ] **Memory accounting:** params + gradients + optimizer states + activations + KV cache; activation checkpointing (recomputation) as a memory/speed trade
- [ ] **Profiling:** `torch.profiler`, Nsight Systems (`nsys`) for timeline, Nsight Compute (`ncu`) for a single kernel
- [ ] **The roofline model:** arithmetic intensity, compute-bound vs memory-bound, and why LLMs are usually memory-bound
- [ ] **MFU:** model FLOPs utilization = achieved / peak. Connect it to your training bill.
- [ ] **Fine-tuning:** full FT vs LoRA vs QLoRA, dataset formats, chat templates, packing, and *evaluation of the fine-tune*
- [ ] **Local inference:** llama.cpp/Ollama, GGUF quantization levels, and the context-length ↔ KV-cache ↔ VRAM relationship
- [ ] **The KV cache formula** (memorize it): `bytes ≈ 2 × layers × kv_heads × head_dim × seq_len × batch × dtype_bytes`

### Labs

1. **Train a tiny LLM.** Use `nanoGPT` or train GPT-2-small on a small corpus. Record tokens/sec, step time, and MFU. Compute MFU by hand and check your number.
2. **Fine-tune a 7B with QLoRA.** Measure peak VRAM and time. Then try LoRA with a larger rank and compare quality on a held-out set.
3. **Serve locally and measure.** Run a 7B at 4k, 16k, and 32k context in llama.cpp. Record tok/s and VRAM. Predict VRAM with the KV cache formula, then verify. Explain the gap.
4. **Profile and fix.** Profile a training step with `nsys` + `torch.profiler`. Find the dominant kernel. Make the step measurably faster (dtype, fusion, `torch.compile`, or flash-attention) and write down the delta.
5. **Choose a quantization policy.** Given a hardware target and memory budget, choose a scheme (bf16/fp16, FP8, INT8, AWQ/GPTQ, NVFP4, Q4_K_M) and justify it from hardware support and whether the workload is memory- or compute-bound. Validate it on a held-out task eval against fp16, write the rollback threshold, and report the quality/latency trade. Then quantize the KV cache separately: K per-channel vs V per-token, with the same eval. Quantify the trade, don't vibe it.
6. **Roof a model.** For your GPU, compute the roofline crossover point (ops/byte) and decide whether your workload is compute- or memory-bound. Defend it.

### The formula that matters most

```text
KV cache bytes = 2 (K and V) × n_layers × n_kv_heads × head_dim × seq_len × batch × bytes_per_value

Example, Llama-3 8B (32 layers, 8 KV heads, head_dim 128, bf16):
  4k context, batch 1  → 2×32×8×128×4096×1×2  ≈ 0.54 GB
  32k context, batch 1 →                                ≈ 4.3 GB
  32k context, batch 32 →                               ≈ 138 GB   ← why long-context serving is hard
```

This one line explains GQA, prefix caching, paged attention, KV quantization, chunked prefill, and most of vLLM's design.

### Free resources

| Resource | Why |
|---|---|
| [Sebastian Raschka: LLMs from Scratch](https://github.com/rasbt/LLMs-from-scratch) | Build a transformer from scratch, with no gaps |
| [Karpathy: Zero to Hero](https://karpathy.ai/zero-to-hero.html) + [nanoGPT](https://github.com/karpathy/nanoGPT) | The clearest path from math to code |
| [Hugging Face LLM Course](https://huggingface.co/learn/llm-course) | Transformers, tokenizers, fine-tuning, PEFT |
| [Unsloth notebooks](https://github.com/unslothai/unsloth) | Fastest way to a working fine-tune |
| [Horace He: Making Deep Learning Go Brrrr](https://horace.io/brrr_intro.html) | The best intuition for compute- vs memory-bound |
| [PyTorch profiler recipes](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) | Actually use the profiler |
| [GPU MODE lectures](https://github.com/gpu-mode/lectures) | CUDA/Triton/performance, straight from practitioners |
| [Modal / Together LLM fine-tuning guides](https://modal.com/docs/examples) | Practical recipes with cost math |

### Exit criteria

- Given a model, GPU, and batch size, you predict VRAM and throughput within 2x; then explain the error.
- You can explain why single-stream LLM inference is memory-bandwidth-bound and what changes at large batch.
- You compute a KV cache for any config in under a minute.
- You produce an MFU number for your training run and say whether it's good.
- You can state the quality/size/speed trade of at least three quantization schemes.

**Common trap:** fine-tuning before evaluation. If you can't measure the delta, you didn't fine-tune. You perturbed the weights and hoped.

---

## Stage 2: Single-node multi-GPU and real serving

> **Goal:** use all 8 GPUs in a box well, and serve a model to a latency/cost target.
> **Prereq:** Stage 1.
> **Skip if:** you've published a latency-throughput curve and a $/1M-token figure.

### Skills checklist

- [ ] **Collectives:** all-reduce, all-gather, reduce-scatter, all-to-all; ring vs tree; why all-to-all is the MoE tax
- [ ] **Topology:** NVLink/NVSwitch vs PCIe, NUMA affinity, and how topology dictates parallel strategy
- [ ] **Data parallel → sharded:** DDP → FSDP/ZeRO-1/2/3, and the memory-vs-communication trade at each stage
- [ ] **Parallelism basics:** tensor parallel (TP) and pipeline parallel (PP): enough to configure them, not just name them
- [ ] **Serving engine internals:** PagedAttention, continuous batching, chunked prefill, prefix caching, KV-cache blocks, scheduling
- [ ] **Serving metrics:** TTFT, TPOT/ITL, tokens/sec, **goodput**, and p50/p95/p99, plus how batch size moves each
- [ ] **Serving quantization:** FP8, AWQ, GPTQ, NVFP4, with an accuracy check
- [ ] **Advanced decoding:** speculative decoding, structured output/grammars, and multi-LoRA serving
- [ ] **Benchmarking discipline:** warmup, steady state, concurrency sweeps, fixed prompt distributions, reproducible configs

### Labs

1. **Scaling sweep.** Run the same training job as DDP (8×1) and FSDP (1×8). Report tokens/sec and scaling efficiency. Explain the gap using NCCL topology.
2. **Latency-throughput curve.** Serve a 7B-13B on vLLM. Sweep concurrency from 1 → 512. Plot TTFT vs throughput and identify the knee. Save the plot; it's your portfolio artifact.
3. **Beat your own baseline.** Starting from Lab 2, enable prefix caching, FP8 KV cache, chunked prefill, and `--max-num-seqs` tuning. Log each change with its delta in ms and $.
4. **Cost per token.** From measured throughput and the GPU's $/hour, compute $/1M input and output tokens. Optimize *cost per token at fixed SLO*, not raw tok/s.
5. **Multi-LoRA.** Serve one base model with 5 adapters. Measure memory overhead and per-adapter latency. Explain why this is cheaper than 5 models.
6. **Write an SLO.** Define p95 TTFT < 500 ms and p99 ITL < 50 ms for a chat product. Find the cheapest config that satisfies it. Write the one-page memo.

### Free resources

| Resource | Why |
|---|---|
| [vLLM docs](https://docs.vllm.ai/) + [vLLM paper (PagedAttention)](https://arxiv.org/abs/2309.06180) | Read the docs *and* the paper |
| [SGLang docs](https://docs.sglang.ai/) + [RadixAttention paper](https://arxiv.org/abs/2312.07104) | The other major engine; prefix-cache-first design |
| [Hugging Face: Efficient Training on Multiple GPUs](https://huggingface.co/docs/transformers/perf_train_gpu_many) | FSDP/TP/PP decision guide |
| [DeepSpeed ZeRO tutorial](https://www.deepspeed.ai/tutorials/zero/) | The canonical sharding explanation |
| [NVIDIA: Mastering LLM Techniques: Inference](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/) | Batching, KV cache, quantization in one place |
| [Databricks: LLM Inference Performance Engineering](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices) | Real numbers and best practices |
| [Anyscale: Continuous batching & serving](https://www.anyscale.com/blog/continuous-batching-llm-inference) | Understand the scheduler |
| [vLLM `benchmarks/`](https://github.com/vllm-project/vllm/tree/main/benchmarks) | Steal their methodology |
| [Systems thinking cheatsheet](cheatsheets/systems-thinking.md) | Little's Law for fleet sizing, and why 95% utilization destroys your tail |

### Exit criteria

- You have a latency-throughput curve for a real model and can pick a config for a stated SLO.
- You produce a $/1M-token number and defend the assumptions.
- You explain PagedAttention and continuous batching without notes.
- Given two GPUs with different interconnects, you predict scaling efficiency.
- You can read an `nsys` trace and point at the communication bottleneck.
- **You size a fleet from an arrival rate and an SLO** using Little's Law, and state what headroom you added and why.
- **You can explain why running at 95% utilization is a latency decision, not an efficiency win**, with the multiplier.

**Common trap:** optimizing tok/s at batch 512 when your users are chatting at concurrency 5. Optimize for *your* workload's SLO, then look at cost.

---

## Stage 2.5: RL post-training

> **Goal:** run an RL post-training loop and know where the time and the money go — and why it is not just "training."
> **Prereq:** Stage 2 (you need a rollout engine and a KV-cache intuition).
> **Skip if:** you have measured the generation/training/weight-sync split on a real RL run.

This sits between serving and multi-node for a reason: RL post-training is where the serving stack and the training stack get wired together, and the seams are the whole problem. See [cheatsheets/rl-post-training.md](cheatsheets/rl-post-training.md).

Why it deserves its own stage: RL is no longer a fine-tuning footnote. It is where a large share of frontier compute now goes, and it has a genuinely different systems profile — a **rollout engine** (memory-bandwidth-bound generation), a **trainer** (compute-bound backprop), and a **verifier/sandbox tier**, feeding each other in a loop.

### Skills checklist

- [ ] **The two-workload model:** why rollout is bandwidth-bound and training is compute-bound, and why that difference drives every architectural choice
- [ ] **RL algorithm memory:** PPO vs GRPO/DAPO in terms of *resident models*, and why dropping the critic is what made single-node RL feasible
- [ ] **Rollout KV math:** the serving KV formula applied at long context and huge batch, and why generation saturates
- [ ] **The skewness bubble:** right-skewed output lengths, batch collapse late in a round, and why RL makes it worse as it succeeds
- [ ] **Colocated vs disaggregated:** resource coupling, and the economics of buying different silicon per stage
- [ ] **Weight resharding:** what it concretely is, why it is on the critical path, and how it is optimized (fused engines, delta sync)
- [ ] **Async/off-policy:** the asynchrony ladder, one-step async, and staleness correction
- [ ] **Verifiers and sandboxes as infrastructure:** programmatic rewards, autoscaling sandboxes, isolation as a security boundary
- [ ] **Agentic RL:** trajectories as the unit of work, environment servers, trajectory storage, and group-completion throughput
- [ ] **RL observability:** separating `T_gen` / `T_train` / `T_sync`; P50 vs P99 trajectory latency

### Labs

1. **Reproduce the rollout bottleneck.** Run GRPO on a small model (1.5B-3B) with TRL, sweeping max completion length across roughly 1k/4k/8k/16k. Report the generation-time *fraction* and peak memory at each length. You should see the fraction climb steeply; if it does not, your task is not producing long CoTs.
2. **Verify the KV formula under rollout.** Instrument a rollout engine across concurrency and context length. Predict KV with the formula, then compare. Report prediction error and show throughput saturating while KV grows linearly — that saturation is the bandwidth bound.
3. **Measure the reshard tax.** Time the weight-update path as a fraction of iteration wall-clock, and bytes transferred per step. Compare a fused reshard against a naive full-materialization sync. This is the most under-taught number in RL infra.
4. **Sync vs one-step async.** Run the same task synchronously and with one-step async. Report **both** the throughput speedup *and* the final-reward delta. The lesson is the combination; reporting only one proves nothing.
5. **Quantify the long tail.** Sample a few hundred rollouts and histogram output lengths. Report P50/P95/P99 and estimate the fraction of decoding time spent at low batch occupancy. The mean-to-P99 gap is the bubble you must schedule around.
6. **Wire up one environment.** Build a single environment (the free Colab path is fine), connect it to a trainer, and train a small multi-turn agent. Report **groups/hour** and mean vs P99 trajectory latency — and show that P99, not the mean, governs throughput.

### Free resources

| Resource | Why |
|---|---|
| [verl docs](https://verl.readthedocs.io/en/latest/) + [HybridFlow paper](https://arxiv.org/abs/2409.19256) | The architecture behind the ecosystem default |
| [StreamRL](https://arxiv.org/abs/2504.15930) | The colocated-vs-disaggregated paper; resource coupling and the two bubbles |
| [DeepSeekMath](https://arxiv.org/abs/2402.03300) | GRPO's original paper. Cite this, not R1, for the algorithm |
| [DAPO](https://arxiv.org/abs/2503.14476) + [verl-recipe](https://github.com/verl-project/verl-recipe) | A reproducible large-scale RL recipe, end to end |
| [TRL docs](https://huggingface.co/docs/trl/index) | The accessible path; RL on one GPU |
| [OpenEnv docs](https://huggingface.co/docs/openenv) | Environment interface with a free tutorial |
| [slime](https://github.com/THUDM/slime) + [its docs](https://thudm.github.io/slime/) | Smallest complete Megatron+SGLang loop; readable end to end |
| [rllm docs](https://docs.rllm-project.com/) | Solver-judge workflow for agent RL |

### Exit criteria

- You report a `T_gen` / `T_train` / `T_sync` breakdown for a real RL run and say which one dominates.
- You explain why generation saturates while training keeps scaling, using your own measured numbers.
- You compute rollout KV for a given concurrency and context, and predict OOM before hitting it.
- You can state the reshard as a percentage of iteration time.
- You explain why optimizing per-GPU utilization can *reduce* agentic RL throughput.
- You have both a throughput number and a quality number for a sync-vs-async comparison.

**Common trap:** treating RL as "SFT with more steps." The moment you add a rollout engine you have a distributed systems problem with a scheduler, a data plane, and two different bottlenecks — plus a reward verifier that can become the bottleneck itself.

---

## Stage 3: Multi-node training and distributed inference

> **Goal:** cross the node boundary: the place where most people's intuition breaks.
> **Prereq:** Stage 2, plus access to at least two nodes (cloud spot instances are fine).
> **Skip if:** you've debugged an NCCL hang across nodes to a specific rank and link.

### Skills checklist

- [ ] **Parallelism taxonomy:** DP, TP, PP, EP, SP, CP, FSDP/HSDP, and 2D/3D/4D composition, plus how to *choose* for a given model/cluster
- [ ] **Interconnects:** InfiniBand vs RoCE, fat-tree vs rail-optimized topology, NCCL algorithm selection, and NVLink vs IB bandwidth ratios
- [ ] **MoE specifics:** expert parallelism, all-to-all, capacity factors, load balancing, and communication cost
- [ ] **Checkpointing:** sharded, async, and resumable; storage bandwidth required to hit your recovery objective
- [ ] **Fault tolerance:** node/GPU failure, elastic training, stragglers, silent data corruption, NCCL timeouts, and flight recorder
- [ ] **Schedulers:** Slurm (`sbatch`/`srun`, `--gres`, topology-aware placement) **or** K8s (JobSet, LeaderWorkerSet, Kueue, Volcano, GPU Operator, DRA)
- [ ] **Disaggregated inference:** prefill/decode separation, KV-cache transfer (NIXL), routing, and when it actually helps
- [ ] **GPU health:** XID errors, ECC, `dcgmi diag`, burn-in tests, and how to quarantine a bad card

### Labs

1. **Measure the wire.** Run `nccl-tests` `all_reduce_perf` across 2 nodes. Compare IB vs Ethernet. Report bus bandwidth and the algorithmic crossover point.
2. **Compose parallelism.** Train with TP=2 × PP=2 × DP=2 and with pure DP on the same total GPU count. Compare MFU. Explain the delta using the interconnect numbers from Lab 1.
3. **Break it on purpose.** Run a multi-node job, kill a node mid-run, and resume from the last checkpoint. Use FSDP2 + `torch.distributed.checkpoint` (DTensor) so the checkpoint is reshardable, and add an async write that overlaps training. Write the failure story: detection time, data loss, recovery time, and checkpoint write time as a fraction of step time.
4. **Go disaggregated.** Deploy prefill/decode separation (Dynamo or llm-d) with a long-prompt workload. Show the TTFT improvement vs a colocated deployment and the conditions where it *hurts*.
5. **Serve MoE.** Run an MoE model with expert parallelism. Measure all-to-all time as a fraction of step time and tune batch size.
6. **Health playbook.** Inject a bad GPU (or simulate with `CUDA_VISIBLE_DEVICES` + error injection). Detect it via DCGM/XID before it corrupts a run. Document the quarantine procedure.
7. **Make a corpus trainable.** Take 10k raw documents, filter/dedup/tokenize them (see [P18](PROJECTS.md#p18--raw-corpus--training-ready-shards) or CS336 A4), and measure token yield and throughput. Train your tiny model briefly on filtered vs unfiltered data and report the loss delta; keep the funnel table.

### Free resources

| Resource | Why |
|---|---|
| [stas00/ml-engineering](https://github.com/stas00/ml-engineering) | The best free book on the debugging half of this stage |
| [Megatron-LM docs & paper](https://github.com/NVIDIA/Megatron-LM) | The reference for TP/PP/EP at scale |
| [NCCL tests & NVIDIA docs](https://github.com/NVIDIA/nccl-tests) | Measure before you theorize |
| [Google: How to Scale Your Model](https://jax-ml.github.io/scaling-book/) | Rigorous, hardware-grounded scaling math (JAX-flavored, universally useful) |
| [DeepSpeed / FSDP + TP docs](https://huggingface.co/docs/transformers/perf_train_gpu_many) | Practical configs |
| [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo) + [llm-d](https://github.com/llm-d/llm-d) | Production disaggregated serving |
| [Slurm quickstart](https://slurm.schedmd.com/quickstart.html) | The HPC scheduler you'll meet at every lab |
| [Kueue](https://kueue.sigs.k8s.io/) + [LeaderWorkerSet](https://github.com/kubernetes-sigs/lws) | K8s-native multi-node ML |
| [MetaRoCE: RDMA transport for AI-scale Ethernet](https://engineering.fb.com/2026/08/24/networking/metaroce/) | The 2026 lossy-fabric shift: out-of-order delivery and receiver-driven congestion control; read alongside the IB docs |

### Exit criteria

- Given a model, cluster, and budget, you write a parallelism plan and defend each axis.
- You read `nccl-tests` output and say whether the fabric is healthy.
- You can take an NCCL timeout and find the slow rank and the layer where it stalled.
- You explain why MoE changes network requirements and which topology you'd want.
- You can show a checkpoint/resume with a documented RTO and RPO.
- You checkpoint with FSDP2/DTensor and `torch.distributed.checkpoint`, and report async checkpoint overlap as a fraction of step time.

**Common trap:** assuming "more parallelism = faster." Every added axis adds communication. The skill is finding the minimum parallelism that fits.

---

## Stage 4: Platform engineering

> **Goal:** run a shared GPU platform that other teams trust, and know what it costs.
> **Prereq:** Stage 3.
> **Skip if:** you've owned an SLO for a shared AI service and a FinOps dashboard that changed a decision.

At this stage the bottleneck stops being technical and becomes organizational: fairness, cost, reliability, and other people's deadlines.

### Skills checklist

- [ ] **Multi-tenancy:** quotas, fairness, gang scheduling, preemption, priorities, MIG partitioning, time-slicing, HAMi, and what isolation you can and *cannot* actually guarantee
- [ ] **Compute supply:** reserved vs on-demand vs spot, autoscaling (Karpenter), gang scheduling for training, and capacity planning with headroom math
- [ ] **Storage architecture:** object store + parallel FS + caching tiers, the many-small-files problem, and checkpoint-write bandwidth
- [ ] **Data platform:** lakehouse formats (Iceberg/Delta/Lance/Hudi), batch vs streaming, feature stores, labeling workflows, dataset versioning and lineage
- [ ] **MLOps → LLMOps lifecycle:** experiment tracking → registry → lineage → reproducible pipelines → prompt/version management → routing/cascade with a measured cost-quality frontier → rollout/rollback, with CI/CD for models, eval gates, per-tenant cost attribution, and a feedback-capture loop
- [ ] **Observability:** metrics (DCGM/Prometheus/Grafana), distributed traces (OTel → Langfuse/Phoenix), logs, and AI-specific SLOs
- [ ] **FinOps:** $/GPU-hour, utilization vs allocation, idle waste, right-sizing, cost per 1M tokens, chargeback/showback
- [ ] **Security & governance:** model supply chain (safetensors over pickle, scanning, Sigstore/SBOM), secrets, network policy, tenant isolation, egress control, audit, and the OWASP LLM Top 10 (2026 reordering: **Excessive Agency moved up to LLM03**; System Prompt Leakage became Hidden Context Exposure)
- [ ] **Cache-level side channels:** content-addressed prefix caches can be shared across tenants, and a cache hit leaks the existence of another tenant's prompt prefix. Know when your KV/prefix cache crosses a trust boundary.
- [ ] **Reliability:** SLO/SLI, error budgets, DR, capacity headroom, incident response, and model-regression rollback

### Labs

1. **Build the mini-platform.** K8s + GPU Operator + Kueue quotas + Prometheus/Grafana with DCGM dashboards. Show per-namespace GPU utilization and quantify idle waste in dollars.
2. **Cost dashboard that changes a decision.** Build $/1M tokens per endpoint and $/GPU-hour by team. Use it to kill or right-size one workload. Write the before/after.
3. **Data lake for multimodal.** Object store + Iceberg or Lance + Ray Data preprocessing. Report throughput (GB/s) and $/TB processed.
4. **Ship with gates.** CI/CD: train → eval gate → registry → canary → automated rollback. Define the eval threshold that blocks a release.
5. **Prove isolation — and find its limits.** Demonstrate a runaway tenant cannot starve a neighbor (quotas + gang scheduling + preemption). Then attack your own boundary: show what a co-tenant *can* still learn (timing, cache residency, launch patterns). Write the honest residual-risk statement.
6. **Write the SLOs.** Define SLIs/SLOs/error budgets and a capacity plan. Simulate a 30% capacity loss and show what breaks.
7. **Red-team the supply chain.** Take an untrusted model artifact and a malicious one; show that your loading path (`torch.load` with `weights_only=False`, or a pickled checkpoint) executes code, then switch to safetensors and add scanning + provenance verification to the pipeline.
8. **Run an incident.** Pick two failure scenarios (straggler rank, bad deploy, storage saturation), write runbooks mapped to SLOs, execute one as a game day with a timestamped timeline, and publish a blameless postmortem with owners and due dates. The runbook and postmortem are the artifacts; the fix is secondary.

### Free resources

| Resource | Why |
|---|---|
| [Google SRE Book](https://sre.google/books/) | SLOs, error budgets, and incident management. Free |
| [The Datacenter as a Computer](https://research.google/pubs/the-datacenter-as-a-computer-an-introduction-to-the-design-of-warehouse-scale-machines/) | Warehouse-scale thinking, free PDF |
| [Kubernetes + Kueue + Volcano docs](https://kueue.sigs.k8s.io/) | The quota/fairness primitives |
| [Designing Machine Learning Systems: Chip Huyen](https://www.oreilly.com/library/view/designing-machine-learning/9781098107956/) | The lifecycle; companion [MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp) is free |
| [MLFinOps / DCGM + Prometheus](https://github.com/NVIDIA/dcgm-exporter) | GPU telemetry you can chart |
| [FinOps Foundation](https://www.finops.org/framework/) | The vocabulary your finance team uses |
| [CNCF Landscape](https://landscape.cncf.io/) | Where the platform pieces come from |
| [Eval math cheatsheet](cheatsheets/eval-math.md) | How many samples your eval needs, and why pass@k lies |

### Exit criteria

- You defend a capacity plan with utilization, growth, and headroom numbers.
- You show a cost dashboard that changed a real decision.
- A new team can onboard onto your platform in a day using your docs.
- You can walk through recovery from a storage outage and a scheduler outage.
- Your eval gate has blocked at least one bad model.

**Common trap:** building a platform nobody asked for. Measure adoption and time-to-first-model, not features shipped.

---

## Stage 5: Frontier performance and scale

> **Goal:** be the person who makes the whole system faster, cheaper, and harder to break.
> **Prereq:** Stage 4, or deep specialization in one layer.
> **Skip if:** your changes already move production dashboards by 2x.

### Skills checklist

- [ ] **Kernels:** write a real Triton kernel; understand GEMM tiling, flash-attention, epilogues, warp specialization, and FP8/FP4 numerics
- [ ] **Compilers:** `torch.compile`, XLA, TVM, MLIR/IREE; graph capture, CUDA graphs, fusion, and layout choice
- [ ] **Serving architecture at scale:** disaggregation, KV-cache-aware routing, SLO-aware autoscaling, cascades, speculative decoding, cache-aware load balancing
- [ ] **Modern model shapes:** MoE, long context (ring/sequence parallel, sparse or linear attention), multimodal towers, and their infra implications
- [ ] **Hardware co-design:** read a chip datasheet (HBM, SRAM, TMA/TC, interconnect) and shape the algorithm to it
- [ ] **Placement and the edge:** deciding what runs on-device, at the edge, or in the cloud — comparing *total task time* (transfer + compute + round trips) rather than model latency, and knowing when the network dominates
- [ ] **Benchmarking rigor:** MLPerf/InferenceMAX methodology, warmup, thermal effects, tail latency, statistical honesty
- [ ] **Research literacy:** read and reproduce MLsys/OSDI/NSDI/SOSP/SC/ICML results
- [ ] **Leverage:** design docs, incident reviews, mentoring, vendor strategy, and knowing when *not* to build

### Labs

1. **Climb the kernel ladder.** Use [P16](PROJECTS.md#p16--kernel-ladder-naive--triton): naive → tiled/shared-memory → tensor-core → Triton, each rung correct and profiled. Beat the PyTorch baseline for a real op and place it on the roofline.
2. **Reproduce a paper.** Pick a quant/attention/scheduling paper and reproduce its headline result end-to-end. Publish the delta and what didn't replicate.
3. **2x the economics.** Cut $/1M tokens by 2x at a fixed SLO without changing hardware. Write the design doc and the rollback plan.
4. **Red-team your own endpoint.** Run `garak` + `promptfoo` against a deployed service. Fix the top 3 findings and re-test.
5. **Design a big cluster.** Spec a 4,096-GPU (or largest defensible) cluster: topology, network, storage, power, failure domains, scheduler, and a cost model.
6. **Place the computation.** Take one multimodal task (image editing, speech, or a screenshot agent). Model total task time as `transfer + compute + round trips` for three placements: on-device, edge, cloud. Then measure it on real hardware. **Report the crossover point where moving to the cloud stops paying**, and what happens to that point when you speed the model up 10x. (This is the Amdahl's-law argument for the edge: past a certain point, optimizing the model buys nothing, and the network is the whole problem.)

### Free resources

| Resource | Why |
|---|---|
| [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/) | Learn kernels for real |
| [How to Scale Your Model (Google)](https://jax-ml.github.io/scaling-book/) | Roofline-to-cluster scaling, free |
| [MLSys / OSDI / NSDI / SOSP / SC proceedings](https://www.mlsys.org/) | Where the next 5 years are published |
| [GPU MODE kernelbot](https://github.com/gpu-mode/kernelbot) | Leaderboard and competitions to pressure-test your kernels |
| [MLPerf & InferenceMAX results](https://mlcommons.org/benchmarks/) | The benchmark methodology standard |
| [SemiAnalysis](https://semianalysis.com/) + [GPU MODE](https://github.com/gpu-mode/lectures) | Hardware reality and kernel craft |
| [Efficient Deep Learning Systems (Yandex)](https://github.com/mryab/efficient-dl-systems) | Free course, systems-level |

### Exit criteria

- Your optimizations appear as numbers on a production dashboard.
- You read a hardware datasheet and predict performance before benchmarking.
- A design doc you wrote got adopted by another team.
- You can reproduce a frontier-lab result (at small scale) and explain the gap.

---

## Cross-cutting skills

These are not a stage. They're multipliers that start at Stage 2 and never stop.

| Skill | What "good" looks like | Start learning |
|---|---|---|
| **Measurement** | Every claim has a number, a config, and a date | Stage 1 |
| **Debugging** | You bisect to the failing layer and can name the observation that ruled out each alternative | Stage 0 |
| **Cost modeling** | You can price a workload before you build it | Stage 2 |
| **Reliability** | You design for failure, not around it | Stage 3 |
| **Throughput accounting** | You can name where every millisecond of a step goes and defend the split | Stage 2.5 |
| **Security** | Supply chain, isolation, and prompt-injection are in your threat model | Stage 4 |
| **Writing** | A one-page design doc beats a two-hour meeting | Stage 1 |
| **Teaching** | You can explain PagedAttention to a smart backend engineer | Stage 2 |

---

## A suggested build order

If you are starting from scratch, do the work in this order. There is deliberately no schedule attached: how long each step takes depends on how much time you have and how much of it you already know.

| Order | Do this | Proof you did it |
|---|---|---|
| 1 | Stage 0 labs 1 to 4, plus one CS336 or GPU MODE lecture | A bytes-and-bandwidth memo with your machine's real numbers |
| 2 | Stage 1 labs 1 to 3 | A fine-tune with a loss curve, plus a tok/s table at three context lengths |
| 3 | Stage 1 labs 4 to 6, then Stage 2 labs 1 and 2 | A profile showing a real speedup, plus a latency-throughput plot |
| 4 | Stage 2 labs 3 to 6 | A benchmark report with $/1M tokens and an SLO memo |
| 5 | Stage 3 labs 1 and 2, using spot instances if you have no cluster | An `nccl-tests` report and a parallelism plan with an MFU comparison |
| 6 | Write it all up | One public blog post with real numbers |

Go at whatever pace you can sustain, and repeat any step that did not stick. The blog post at the end, with real numbers and honest failures, is worth more than any certificate, and it is the artifact that gets you interviews.

---

**Next:** [PROJECTS.md](PROJECTS.md) for the buildable version of every lab, [STACK.md](STACK.md) to choose tools, [cheatsheets/](cheatsheets/) for the formulas.
