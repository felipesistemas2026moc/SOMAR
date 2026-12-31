![SOMAR — Self-Optimizing Matrix Algebra Runtime](docs/figures/somar.png)

# SOMAR

**Can ordinary computers run a language model together, and when does that actually help?** SOMAR is an experimental inference manager and a collection of reproducible CPU, GPU and network experiments from Felipe Sistemas. It runs on Windows and Linux x86-64.

[Download 0.9.0](https://github.com/felipesistemas2026moc/SOMAR/releases/tag/v0.9.0) · [Guia em português](gestor/LEIA-ME.md) · [Research and limitations](docs/RESEARCH.md) · [Benchmark data](docs/data) · [MIT](LICENSE)

## Research paused · Dedicated GPU experiments welcome

Felipe Sistemas has paused active development. The code, measurements and discussions remain public for anyone who wants to continue. **We had no dedicated GPU available for these tests.** Our GPU measurements came from an integrated Intel UHD 630. The full AniSora reference ran on a CPU.

**The question we would pursue first** is whether keeping separate parts of a model in GPU memory can shorten a complete response when the model exceeds one card's VRAM. We saw a large saving from avoiding repeated weight preparation on the integrated GPU. We also saw [three CPUs finish one shared calculation 2.49× faster](docs/VIDEO.md#where-distribution-helped), including communication. These are separate experiments. Whether a second card saves more time than it costs in transfers and synchronization is still open.

**One card is enough to contribute.** [Start with the dedicated GPU test plan](CONTRIBUTING.md#dedicated-gpu-test-plan) or [read the closing notes in Portuguese](docs/SOMAR-MATRIX.pt-BR.md#pausa-da-pesquisa-e-testes-em-gpus-dedicadas). Share results in [video experiments](https://github.com/felipesistemas2026moc/SOMAR/discussions/2) or [language model experiments](https://github.com/felipesistemas2026moc/SOMAR/discussions/1). Reports of slowdowns and failed replications are welcome.

## Video lab · When is a lower precision worth it?

**[Can we avoid moving the same weights twice?](docs/VIDEO.md#resident-weights-and-a-low-rank-correction)** On an Intel UHD 630, addressing resident weights by group took **407 ms vs 860 ms** to prepare and replay the same half of one feed-forward network (FFN) eight times. All 1,966,080 output values matched. Computing both halves on this GPU took longer than one full evaluation. Predicting the missing part introduced substantial error. [Layout trials](docs/data/anisora-layout.csv) · [Prediction trials](docs/data/anisora-representation.csv)

We replayed eight steps from an AniSora shot on an Intel UHD 630. Across four sampled feed-forward projections, using 16-bit operands with 32-bit accumulation cut the sum of median times by **26.3%**. Accumulating in 16 bits saved **48.0%** and increased numerical error. On block 5, the i5 running quantized GGML still finished the same workload faster. These are isolated operations. The full video ran on a CPU, and dedicated GPU results are open.

[Measurements and reproduction guide](docs/VIDEO.md) · [Medians by block](docs/data/anisora-precision.csv) · [Caderno em português](docs/SOMAR-MATRIX.pt-BR.md#anisora-previsão-temporal-e-gpu-integrada--31-de-dezembro-de-2026)

The video lab is available from source. The downloads below have their own version numbers and do not include these experiments.

## SOMAR Matrix 1.3.0-rc1 · Two CPUs, one answer

[Windows x64 pre-release](https://github.com/felipesistemas2026moc/SOMAR/releases/tag/v1.3.0-rc1) · [Setup and protocol](docs/MATRIX.md) · [Caderno completo em português](docs/SOMAR-MATRIX.pt-BR.md) · [Discuss a replication](https://github.com/felipesistemas2026moc/SOMAR/discussions)

What happens if both PCs work on the same layer of a dense 32B model? On an i5-8400 and a Ryzen 5 3400G, Qwen2.5-32B IQ2_XXS generated **0.729 tokens/s** with consecutive layers, **1.027** with a fixed matrix split and **1.714** with **Equilíbrio**. These are short, warm, two-host runs. In a separate test, Equilíbrio took **53.91 s** to reach ten numbers against **51.43 s** for the fixed split. It generated 22 extra tokens. We want to understand where both speed and task completion improve.

Use **Windows · Server → Equilíbrio → 1,024 tokens** to try the fastest decode profile in that comparison. The first setup still needs a Linux source for the exact weights and an authorized Windows Server. Matrix is a separate, unsigned research build. For a single PC, general GGUF use or the cross-platform manager, start with **Studio 0.9** below.

**Matrix GPU evidence.** Shared buffers reduced the time of one integrated GPU operation by 11.1%. Six CPU threads were still faster on that operation. The Matrix chat split runs on CPUs. [GPU results and proposed tests](docs/MATRIX.md#could-dedicated-gpus-change-the-result)

**Join the experiment.** A single computer is enough to help. [Run a local baseline](CONTRIBUTING.md), share a reproducible result, translate the interface or help us understand a regression. Reports of slower configurations are especially useful.

## What changed in 0.9

On an i5-8400, moving from Trio IA 0.8 to SOMAR 0.9 raised median throughput from **23.10 to 32.85 output tokens/s** in a short, two-request CPU experiment. That is a **42.2%** increase including prompt processing. On the same two requests, the fastest two-PC strategy reached **23.94 tokens/s**. A separate, earlier 16-request workload favored two hosts. Workload size changes the result.

![Five measured throughput values across one and two hosts](docs/figures/benchmarks.svg)

The 0.9 release experiments used two physical computers. The historical 14B and 32B results used quantized weights and different configurations. See the [experimental protocol, full comparison and negative results](docs/RESEARCH.md).

In a separate [three-computer SOMAR Matrix study (Portuguese)](docs/SOMAR-MATRIX.pt-BR.md), three CPUs split individual operations within one response. Short runs showed faster generation than the Linux reference. Thermal pauses and differences in generated tokens on an open question still need investigation. The prototype runs separately from Studio 0.9.

## Run a first experiment with Studio 0.9

1. Download [SOMAR.exe](https://github.com/felipesistemas2026moc/SOMAR/releases/download/v0.9.0/SOMAR.exe) or [SOMAR-Linux-x64.tar.gz](https://github.com/felipesistemas2026moc/SOMAR/releases/download/v0.9.0/SOMAR-Linux-x64.tar.gz) with [SHA256SUMS](https://github.com/felipesistemas2026moc/SOMAR/releases/download/v0.9.0/SHA256SUMS). Verify the checksum. Binaries are unsigned.
2. Run `SOMAR.exe` as a normal Windows user. On Linux, install the OpenMP runtime (`libgomp1` on Ubuntu 24.04), extract the archive, then run `./SOMAR` inside `SOMAR-Linux`. Keep the accompanying files together. Studio opens on loopback. The current interface is in Brazilian Portuguese.
3. Select **Solo** in **Máquinas**, select or download a trusted GGUF under **Modelo**, and inspect memory estimates before loading. Choose **Consultas** for ordinary llama.cpp inference. Model weights are separate downloads with their own terms.
4. To reproduce the CPU experiment, unload the model, install Python 3.11+ on each participant and select **Laboratório → Motor por estágios**. Choose the exact Qwen2.5 Instruct 0.5B Q4_K_M catalog file. You can also edit the model paths in [solo.json](examples/solo.json) or [duo.json](examples/duo.json) and use the CLI.

```sh
# Linux, from the extracted package. On Windows use .\SOMAR.exe instead.
./SOMAR engine --plano /path/to/solo.json --comparar --repeticoes 5
./SOMAR engine --plano /path/to/solo.json --consultar
```

Keep peers on a trusted private network or VPN. Protect the Studio URL, session invitations and SSH configuration. Treat plans as executable configuration and review every path before use. Never expose the RPC service or Studio to the public Internet. See [deployment boundaries](SECURITY.md).

## Choose a strategy

| Studio preset | What it selects |
| --- | --- |
| **Solo** | Local CPU. Adjust cores and threads manually for a baseline. |
| **Hybrid** | Local CPU plus detected Vulkan GPUs. Compare with Solo before keeping it. |
| **Cluster** | CPUs of connected participants. Adjust CPUs, GPUs and roles per host. |
| **Adaptive** | Prepares device, phase and microbatch trials in the lab. Review the budget, start the experiment, then choose whether to apply its winner. |

![Inference paths, control plane and measurements](docs/figures/architecture.svg)

| Component | Entry point | Responsibility |
| --- | --- | --- |
| Studio | `SOMAR studio` | Local browser interface and plan editor |
| Optimizer | `SOMAR optimizer` | Measured configuration search and optional persistent history |
| Engine | `SOMAR engine` | CPU-only staged Qwen graphs, flexible blocks and projection calibration |
| Core | `SOMAR core plan.json` | CPU replica queue with dynamic dispatch and optional thermal feedback |
| Link | `SOMAR link` | Terminal coordinator over the private TLS transport |
| Node | `SOMAR node` | Terminal worker joining by invitation |
| Cloud | `SOMAR cloud` | Worker for an existing private VPN. No provisioning or billing API. |

The names describe capabilities of one program. The original Portuguese commands remain available. Model splitting, staged experiments and replica queues use distinct paths. A replica requires a complete model on each host. GPU support is in the general llama.cpp path. The custom Engine has a 64-position context per request, up to 32 requests and up to 32 input rows per block. The extended RPC scheduler has a 128-device array, well beyond the hardware tested.

## Research archive

- [0.1 through 0.9, methods, measurements and open questions](docs/RESEARCH.md)
- [Trio IA laboratory notebook through 0.8](RESEARCH.pt-BR.md), [analysis of inconclusive experiments](ANALISE-EXPERIMENTOS.md) and [extended trial report](RELATORIO-ENSAIOS-2026-12.md) in Portuguese
- [Matrix and inference experiments](research), [test plans](examples), [available raw measurements](docs/data), [Go source and tests](gestor), [historical C# prototype](src) and [Python and C# tests](tests)
- [Build, validate and contribute](CONTRIBUTING.md)

**Research question for contributors.** Does the crossover between local execution and distributed pipelining move with prompt length, model quantization, network speed or the number of requests? Independent replications with the same controls are welcome.

## License

Felipe Sistemas distributes its own code and accompanying research under the [MIT License](LICENSE). Include the copyright and license notice in copies or substantial portions. See [NOTICE](NOTICE) for project attribution. Bundled dependencies and separately obtained models retain their respective licenses. See [third-party notes](THIRD_PARTY.md).
