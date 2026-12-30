# SOMAR Matrix 1.3.0-rc1

[Download the Windows x64 research build](https://github.com/felipesistemas2026moc/SOMAR/releases/tag/v1.3.0-rc1) · [Full notebook in Portuguese](SOMAR-MATRIX.pt-BR.md) · [Protocol source](../research/mesh_compare.py) · [Share a replication](https://github.com/felipesistemas2026moc/SOMAR/discussions)

## Which setup should I try?

For one dense Qwen2.5-32B answer on the two Windows CPUs below, try **Windows · Server → Equilíbrio** at **1,024 tokens**. Both computers work on feed-forward projections in each layer. The server computes attention. This was the fastest profile for decoding in our short comparison. The fixed split completed one list task sooner. Keep the reference runs if answer stability matters.

**Adaptativo** remains the default in the application. For a single PC, a different GGUF, the general Linux manager or a simple local baseline, use [Studio 0.9](../README.md#run-a-first-experiment-with-studio-09). The Matrix installer targets our specific lab topology and model. It still needs a Linux source on first setup.

## What happened on 30 December 2026?

We compared the same dense **Qwen2.5-32B-Instruct IQ2_XXS** on two physical Windows PCs. The i5-8400 used six threads and the Ryzen 5 3400G used eight. The context allocation was 1,024 tokens. All timings below exclude connection, preparation and model transfer.

| Warm measurement | Consecutive layers | Fixed matrices | Equilíbrio |
| --- | ---: | ---: | ---: |
| Method | 20 / 44 layers | 32 / 76 FFN blocks | 54 / 54 FFN blocks + active attention span |
| Time to first token for a 30-token prompt | 40.65 s | 27.92 s | 16.94 s |
| Time to 32 generated tokens including the first | 83.18 s | 58.12 s | 35.04 s |
| Decode after the first token | 0.729 tokens/s | 1.027 tokens/s | 1.714 tokens/s |
| Separate 43-token arithmetic prompt, answer `20` | 60.84 s | 37.77 s | 27.37 s |
| Additional probe through the comma after 10 | 81.05 s | 51.43 s | 53.91 s |
| Output tokens for that additional probe | 30 | 30 | 52 |

Decode is 31 divided by the time between the first and 32nd output tokens. **Equilíbrio decoded about 67% faster than the fixed split** in the capped run. The two controls produced identical token IDs. Equilíbrio added an introduction and reached only the fourth number at the cap. In the separate ten-number probe the extra words made it **4.8% slower** than fixed and 33.5% faster than consecutive layers. With the next 31 input IDs forced to the reference trajectory, Equilíbrio reached 1.697 tokens/s and the first prediction still differed. Changes to FP32 summation order can change greedy choices.

The combined profile changes more than one variable. In isolation, the 54/54 cut gave mixed results. Skipping unused positions in attention gave the clearest improvement in the isolated trials. The short prompts here used a 128-position active span. See the [isolated trials](SOMAR-MATRIX.pt-BR.md#ensaios-isolados) and [earlier studies](RESEARCH.md) before attributing the gain to one change.

First preparation after server model verification took 31.49 s in one session and 6.15 s with a reused calibration. Initial transfers can cost much more. We did not obtain Windows CPU temperatures. These are short observations with limited repetitions, no single-host control in this comparison and no estimate of sustained speed. We have no general accuracy, energy or Wi-Fi result for this profile.

## Could dedicated GPUs change the result?

**The most promising case to test is a model that spills out of one card's VRAM.** A second GPU could keep the remaining weights resident. A useful comparison is the fastest single GPU with CPU offload versus two GPUs holding separate partitions, with the same quantization, context and prompt. If the whole model fits one card, include that single-card control too. The extra synchronization may outweigh the work saved.

| First-layer gate projection, 8,192 × 5,120 | Warm time |
| --- | ---: |
| Intel UHD 630, explicit copies | 2.824 ms |
| Intel UHD 630, shared virtual memory | 2.512 ms |
| i5-8400, six CPU threads | 0.846 ms |

Shared buffers cut 11.1% from the GPU path in this one operation. The GPU received a prequantized input and the CPU timing included quantization. Both produced matching results on the seven test vectors. Changing GPU weight access from strided to contiguous reduced a separate measurement from 8.065 to 2.822 ms. Neither experiment establishes an end-to-end GPU speedup. Splitting rows between this iGPU and six CPU threads gave no consistent advantage.

[OpenCL lab](../research/igpu_lab.py) requires unified memory with fine-grained SVM buffers. [The original measurements](SOMAR-MATRIX.pt-BR.md#cpu-gpu-e-memória-compartilhada) include the test commands. The Matrix chat path here runs on CPUs. **Dedicated GPU execution of this split is an open research question.**

A practical contribution would be a controlled experiment on discrete GPUs in a runtime that already supports the devices, or a backend for Matrix. Please identify the runtime. First measure a single card, then two cards on one host if available, then two hosts. Vary one factor per comparison. Separate GPU compute from host copies and network waits, record peak VRAM per device and report time to first token, decode, complete task time and output agreement. Test both a model that fits and a larger one that spills. Keep each model fixed within its own comparison. [Join the discussion](https://github.com/felipesistemas2026moc/SOMAR/discussions/1).

## Set up a private lab

1. Read [the network and data boundaries](../SECURITY.md). Use authorized, isolated hosts. The Windows installer is unsigned and per user. Download it and `SHA256SUMS` from the release. Run `Get-FileHash .\SOMAR-Matrix-1.3.0-rc1-x64.exe -Algorithm SHA256` in PowerShell and compare the digest before installing. The tested machines support AVX2, FMA and F16C.
2. Prepare Windows PowerShell 5.1 and an existing authorized WinRM connection to the Windows Server, OpenSSH on the client and OpenSSL on PATH or in Git for Windows. The Windows helper deploys a temporary process on the server. Each connection requires authorization for a temporary inbound TCP 49328 firewall rule limited to the client and worker. Verify cleanup on exit.
3. Set up a Linux SSH alias with a verified host key and noninteractive key authentication. Install Python 3.11+ and the OpenMP runtime. Check that `systemd-run --user` works with memory limits. Place the compatible b13801 engine files from [the 0.9 Linux package](https://github.com/felipesistemas2026moc/SOMAR/releases/tag/v0.9.0) under `~/TrioIA/TrioIA-Linux/motor/`. The historical directory names are significant.
4. Supply the legally obtained model at `~/TrioIA/Modelos/Qwen2.5-32B-Instruct-IQ2_XXS.gguf`. Check it with `sha256sum`. The [pinned layout](../gestor/pipeline_qwen.py) expects **9,028,250,496 bytes**, SHA-256 `48f89b4e11bb844ac98062d32bbde6dec6cc4b7aca06afdcf22b807c6c0de4dd`. Other files with the same quantization name may differ. Weights are excluded from this release.
5. Open **Configurar rede** in the SOMAR Matrix Start menu group. Enter three distinct private IPv4 addresses, the authorized Windows account, the Linux network interface and SSH alias. Enter credentials only in the Windows prompt. On cold start the Linux source supplies weights. With valid caches, the two Windows participants can compute without a live Linux worker.
6. Reserve space for the model on the server, the client partition, working memory and an additional **1,558,576,480 bytes** for the optional client supplement. Open **SOMAR Matrix**, choose **Windows · Server**, **Equilíbrio**, **1,024** and **Conectar**. Check the displayed split. Low headroom can retain 32/76 or stop the session. The two timing orders of the thread calibration must agree on an advantage over 3% with identical probe outputs. Results can be reused for seven days per context.
7. Try a short public prompt. **Pensando...** stays visible while the chat collects the reply. The app presents the completed answer together. Disconnect before running a comparison.

## Reproduce the comparison

From PowerShell in the installed SOMAR Matrix directory, run one command at a time, approving only the intended session. Check that the final cleanup record is true before continuing.

```powershell
Set-Location "$env:LOCALAPPDATA\Programs\SOMAR Matrix"
.\runtime\python.exe -B .\research\mesh_compare.py --interactive layers
.\runtime\python.exe -B .\research\mesh_compare.py --interactive fixed
.\runtime\python.exe -B .\research\mesh_compare.py --interactive balanced
```

The harness warms each engine, runs the capped list and arithmetic questions and reports token IDs, elapsed time, time to first token and free memory. The ten-number and forced-ID probes in the notebook were additional experiments outside these commands. `--reverse` reverses the questions. Rotate the order of the three commands yourself between runs. The actual split and attention span matter when comparing results.

A useful replication would run five or more paired rounds in alternating order. Report medians and ranges, load time separately, model hash, CPUs, threads, RAM, link rate, round-trip latency, context, answer completeness and the first differing token on public prompts. Report fallbacks and failed runs too. Remove addresses, accounts and private text before posting.

## Source and validation

- [Window and model partitioning](../research/mesh_balance.py), [node](../research/mesh_node.py), [native step](../research/step.c), [IQ2 experiments](../research/cache_iq2.c), [chat](../research/chat_desktop.py) and [older lab protocols](../research/README.md).
- In a source checkout, run `python -B -m unittest discover -s tests -p "test_*.py"`. Some tests need native libraries or exact model fixtures. Review skips when reporting results.
- [Packaging](../research/mesh_build.py) uses CPython 3.13 x64 with Tcl/Tk, Inno Setup 6, the verified Studio 0.9 Windows executable in the repository root and a private staging directory. It expects the launcher built from [mesh_launcher.c](../research/mesh_launcher.c) as `SOMAR.exe` in a separate temporary work directory. Stage the [icon](../research/somar.ico), GGML libraries, IQ2 and step libraries for both systems in `.somar/chat` as listed in the packaging script. Run `python -B research/mesh_build.py <work-directory>`. This packages a prepared lab environment. A clean, bit-for-bit rebuild from source remains unverified.
