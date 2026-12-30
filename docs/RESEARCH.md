# SOMAR research log

30 December 2026 · Felipe Sistemas · Experimental release 0.9.0

**30 December 2026 · [Matrix 1.3.0-rc1](MATRIX.md)** compares consecutive layers, split matrices and Equilíbrio on Qwen2.5-32B. [Read the complete experiments in Portuguese](SOMAR-MATRIX.pt-BR.md).

**Follow-up study.** The [SOMAR Matrix notebook in Portuguese](SOMAR-MATRIX.pt-BR.md) covers a separate three-host CPU prototype, paired 14B and 32B measurements, numerical disagreements and a proposed study of processor cache use. The release results and archived datasets below retain their original scope.

**The strongest result on this hardware was local prompt processing.** The new strategy reduced calls into the inference graph for two short requests from 20 to 10. Total batch time fell from a median 520 ms under Trio IA 0.8 to 365 ms under SOMAR 0.9. An older experiment had favored distributed execution for a larger batch, which makes it particularly important to publish both the wins and the losses.

[Data](data) · [Reproduction scripts](../research) · [Historical notebook](../RESEARCH.pt-BR.md) · [Prior analysis](../ANALISE-EXPERIMENTOS.md) · [Extended trials](../RELATORIO-ENSAIOS-2026-12.md)

## First prototype to current system

| Property | Trio IA 0.1 | SOMAR 0.9 |
| --- | --- | --- |
| Entry point | Windows WPF and C# | Single Go program with local browser UI and CLI on Windows and Linux x86-64 |
| Topology | Fixed local CPU plus two auxiliary roles | Local inference, mixed devices, stage chains and independent replica workers |
| Model scheduling | Three allocations in a CPU/RPC plan | Manual or measured placement, optional per-host CPU projection calibration and dynamic replica dispatch |
| Hardware | Windows CPU clients | CPU and Vulkan in the general path. CPU-only custom stage graphs and replica queue |
| Control | Explicit user configuration | Optional bounded search, phase-specific settings, per-layer overrides and expiring local history |
| Evidence | [Preserved code](../src/Inference.cs) and [test driver](../tests/Check.cs) | Go and Python tests, Windows/Linux runs, scripts and sanitized records |
| Speed | No matched 0.1 benchmark survives | The directly repeated baseline is 0.8. A speedup relative to 0.1 cannot be calculated. |

### Evidence by milestone

| Version | Observation | Interpretation |
| --- | --- | --- |
| 0.2 | 18.02 tokens/s local CPU, 17.18 on two virtual CPUs, 16.03 on four virtual participants, 7.56 mixed CPU/iGPU, 1.71 iGPU alone | Early reported numbers from a single physical host with changing settings. No controlled comparison with later releases. |
| 0.3 | One coordinator and 17 virtual workers participated | Functional coverage only. All shared the same physical resources. |
| 0.4 | Physical split across Windows and Linux. Qwen2.5 14B Q4_K_M and 32B IQ2_XXS reached 2.80 and 1.22 decode tokens/s in specific answers. Loading took roughly 384 and 413 seconds. | Evidence of capacity and real traffic. Prompt, weight format and output lengths differ. |
| 0.5 | With compression, two CPUs reached 32.28 tokens/s on 0.5B compared with 37.63 on Linux locally. | Moving fewer bytes did not close the latency gap. |
| 0.6 | On a 13 + 12 stage split the medians were 30.13 in 0.5 and 31.74 in 0.6. | Comparable placement mattered. A different 0.5 setup also exceeded the latter result. |
| 0.7 | Replica startup dropped from 4.52 to 2.97 seconds. Warm throughput moved from 56.90 to 57.36 tokens/s. | A startup improvement can dominate short sessions even with similar warm performance. |
| 0.8 | With 16 requests, 8 output tokens each, the grouped two-stage pipeline reached 41.45 tokens/s. The first local control was 34.96. | A different workload from the short 0.9 experiment. Replication with the new engine is below. |
| 0.9 | CPU graph blocks up to 32, remainder packing, per-projection trials, local history, optional thermal policy. | Benefits depend on the execution path and hardware. |

The historical documents retain methodology, repeated trials, inconclusive tests and hypotheses. They include memory limits, affinity, SMT, oversubscription, vectorization, compression, cache behavior, speculative inference, MoE, queue policies, token differences and the network bottleneck. Some older results exist only in narrative form. The repository contains the surviving records, without private machine logs or invented samples.

## Controlled local comparison

Windows 10, Intel Core i5-8400, six physical cores and six threads, 12 GB RAM. Qwen2.5 Instruct 0.5B Q4_K_M catalog file, b13801 CPU backend, 24 layers. Both executables ran on the same computer in the order **0.8 → 0.9 → 0.9 → 0.8**. Five repetitions of each mode per launch, ten per version. The order of modes alternated within each launch. There was a control pass before the timed rounds. The 0.9 profiles were warm. This is a small single-site experiment on a shared workstation.

| Executable and strategy | Median output tokens/s | Median first emission | Median elapsed |
| --- | ---: | ---: | ---: |
| 0.8 whole, width 8 | 23.229 | 301 ms | 517 ms |
| 0.8 automatic, width 8 | 23.095 | 304 ms | 520 ms |
| 0.9 whole control | 22.904 | 302 ms | 524 ms |
| 0.9 adaptive, maximum 32 | **32.852** | **244 ms** | **365 ms** |

Each round runs the same two built-in token sequences, with six greedy outputs per sequence. Throughput is generated tokens divided by wall time, **including input processing**. Setup, model checks, initial calibration and an optional second validation pass are separate. The reported first-emission value is the median of per-round request medians. The two 0.8 startups took 2.991 and 2.958 seconds. The two 0.9 startups took 2.770 and 3.066 seconds. Startup remains significant for one-off use.

The 42.2% rate increase is the ratio of median automatic rates. It combines changes in prompt width, handling of leftover rows and batching independent outputs. The control rates were similar. The experiment cannot isolate a speedup from splitting a particular projection. It says little about a long answer from one autoregressive stream.

## Does a second machine help?

The second physical host ran Ubuntu with an AMD Ryzen 5 3400G, 16 GB installed, two compute threads pinned to logical CPUs 0 and 1. It served layers 0–6 over SSH. The Windows coordinator served layers 7–23 and the output. A verified model copy was present on each machine. Setup and warmup were excluded from the rates. Linux used a 76 °C pause threshold and 58 °C resume threshold. The Windows CPU had no usable thermal sensor in this test.

| 0.9 strategy | 2 requests × 6 outputs | 16 requests × 8 outputs |
| --- | ---: | ---: |
| Windows local, control | 22.904 | 35.800 |
| Windows local, adaptive | **32.852** | **43.898** |
| Two hosts, serial control | 14.525 | 18.110 |
| Two hosts, serial adaptive | 20.038 | 23.786 |
| Two hosts, overlapped control | **23.943** | **37.772** |
| Two hosts, overlapped adaptive | 22.768 | 35.512 |

Rates are median output tokens/s. Two-host short results used five rounds per strategy. The larger batch used three rounds per strategy, local first. The short and long distributed runs peaked at 68.2 and 73.8 °C respectively on the monitored host without a thermal pause. Neither host was dedicated to the benchmark. OS, CPU and memory changed together, so comparisons between the hosts cannot rank Linux against Windows. This comparison uses CPU inference only.

Overlapping stages helped the distributed control. Larger blocks reduced the number of calls, but also left fewer independent chunks available for overlap. That is a hypothesis for the reversal, not a measured causal result. The new local path won both workloads. An earlier three-stage check used **two physical hosts**, with two processes on Windows. There is no evidence here for three independent machines or a 20-PC deployment.

## When a proposed optimization lost

- **Thermal queue.** Ten uneven jobs totaling 142 generated tokens per round, two slots per PC, three repetitions. The dynamic queue reached 55.22 tokens/s. The sustainable queue reached 50.95 and 51.11 in successive sessions. The history persisted. The Linux sensor never triggered a pause, so this run did not establish a thermal benefit. Synthetic sensor tests cover reduction and recovery. The default remains dynamic.
- **Layer-by-layer search.** One experiment forced three projections of one layer and measured the other 69 independently at width 32. A fresh load took 10.374 seconds and a second load reused 69 choices in 3.265 seconds. Different system load and file-cache effects prevent attributing the full change to persistence. Median adaptive throughput across the four trials was 13.281 tokens/s versus 19.888 for the control. Per-layer calibration is optional.
- **Numerical drift.** An older 32B prototype changed one of eight compared tokens. The stage engine can run a control after an optimized query and return the control on disagreement. Enable `verificar` for sensitive experiments. Every fixed-length timed row in the current engine archive matched its own within-run reference, covering 4,152 generated token positions including control repetitions. Repetition is not independent quality evidence or a cross-version bit-for-bit guarantee. No new 14B or 32B speed claim is made for 0.9.
- **Thread count and GPU selection.** Earlier i5 trials degraded from 37.47 to 1.88 tokens/s at 384 threads versus six in that configuration. UHD 630 experiments also lost to the local CPU on this model. Discrete GPUs, other memory systems and same-CPU dual-boot comparisons remain open.

## How decisions are made

The staged CPU planner tries whole projections, groups of four and, for eight rows, six plus two. It rejects relative error above 0.001. A split needs a median improvement over 5% and a majority of paired wins. The fast default shares results for equivalent projections with matching dimensions and actual GGUF type. `por_camada` includes the layer index in the profile. A manual split applies only at the requested full width. The initial profile shown by Studio describes the prebuilt width. Additional widths are built lazily and can contribute to measured time.

The stage coordinator remembers divergent runs and repeated slowdowns for seven days. A new comparison can replace that decision. Studio skips an alternative for seven days after two comparable scores below 80% of its initial control. The replica policy tracks moving milliseconds per output token, including service and transport time. It limits new work after a thermal event, without canceling active jobs. It has a one-slot floor and recovers concurrency after successive cool samples. These are measured rules and cached choices. No model weights are trained.

## Reproducibility and remaining work

Use the [lab guide](../research/README.md) and [build instructions](../CONTRIBUTING.md). The release passed 71 Go tests on each OS, Go vet on Windows and 20 Python tests on Windows. The Studio presets and plan generator were exercised in a Windows browser. A verified two-request interactive smoke test ran across both hosts. The six-token limit truncated the answers. No test of semantic quality was inferred from that smoke test.

Next, vary the layer cut and block width together, record actual idle time per stage, and compare repeated pairs under sustained load. Test a third physical host independently, then add more hosts one at a time. For larger models, hold precision, output length and memory budget constant and record paging. A matched CPU, compiler and memory configuration is required for an OS claim.
