# Replicating SOMAR

## Dedicated GPU test plan

Development at Felipe Sistemas is paused. You can publish a replication in Discussions or continue the work in a fork. Please identify the SOMAR commit, any changes you made and any other runtime you used. The [last experimental code](https://github.com/felipesistemas2026moc/SOMAR/commit/d5a8cc3a19fcb8941d2fc447874f6e6444622a0c) includes the OpenCL video experiments. The Matrix chat split runs on CPUs. A dedicated GPU version of that split would require a new backend or a port.

### If you have one card

Start with [the video lab setup](docs/VIDEO.md#run-a-local-replication) and [the 128 × 96 capture instructions](docs/VIDEO.md#reproduce-the-new-experiments). The current replay requires OpenCL with `cl_khr_fp16` and a compatible host CPU. With the private capture ready, run this control from the repository root.

```powershell
python -m research.wan_representation $trace $models $engine --gpu --layer 5 --packing-only --groups --rounds 5
```

This compares host repacking, gathering on the GPU and direct indexing for the same subset. It checks all outputs. Separate the first call, preparation and eight products. Next compare the full operation with your fastest tuned library using the same shapes, precision and inputs. A key question is how often the subset must change before indexing pays off. If your implementation keeps a fixed subset resident, include that baseline.

### If you have two cards

Compare one GPU with CPU offload against two GPUs holding distinct weights of **one model serving one request**. Try both a model that fits one card and a model that exceeds its VRAM but fits the pair. Keep the model, quantization, context, prompt and output budget fixed within each comparison. Start on one host before introducing a network. See the [Matrix measurements and proposed split](docs/MATRIX.md#could-dedicated-gpus-change-the-result).

### What to report

- GPU model and count, VRAM per card, driver, CPU, interconnect, software versions and workload.
- First run, at least five alternating warm trials, median, peak VRAM, host copies, synchronization and network waits.
- Full task time and output agreement. For text, include time to first token, decode rate and token differences. For video, hold seed, resolution, original frame count, sampler steps and decoder fixed. Check motion and artifacts alongside numerical error.

Post sanitized measurements in the [video thread](https://github.com/felipesistemas2026moc/SOMAR/discussions/2) or the [language model thread](https://github.com/felipesistemas2026moc/SOMAR/discussions/1). State whether you timed an isolated operation or a complete generation. Keep model files, raw activations, private inputs, credentials and machine addresses out of reports.

## Studio and Matrix

For the **Matrix 1.3.0-rc1** comparison, use [the replication guide](docs/MATRIX.md) and share public-prompt results in [Discussions](https://github.com/felipesistemas2026moc/SOMAR/discussions). Include slower outcomes, changed answers and memory fallbacks. Remove private network details and credentials. The build below covers Studio 0.9.

## Build on Ubuntu 24.04 x86-64

Install Go 1.23 or newer, Python 3.12, CMake, Ninja, g++, binutils and the POSIX MinGW-w64 cross compiler (`g++-mingw-w64-x86-64-posix`). Use the [upstream b13801 source archive](https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b13801). The build verifies the pinned SHA-256 before patching a temporary source tree. Set `WORK` to a new temporary directory containing that file as `source.tar.gz`. Run from the checkout root.

```sh
python3 gestor/compilar_motor.py --fonte "$WORK/source.tar.gz" --saida "$WORK/nativo"
python3 gestor/build.py --nativo "$WORK/nativo" --saida "$WORK"
```

The first step rebuilds the scheduler, RPC and related native parts. The second combines these with hash-checked CPU and Vulkan modules from [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases/tag/b13801) and packages the Go application. Use `--alvo linux` or `--alvo windows` at both steps for one target. Use `--pacotes DIRECTORY` during packaging for previously downloaded runtime archives. On Windows, `./build.ps1 -Nativo PATH` takes the previously compiled native directory. The published 0.9 packages reuse the native components of the validated 0.8 builds. The Go executable and bundled scripts were refreshed. Native files were compared byte by byte with 0.8. Archive timestamps and toolchains can change release checksums.

## Tests from source

```sh
(cd gestor && go test -count=1 ./... && go vet ./...)
python3 -B -m unittest discover -s tests
python3 -B research/report.py --check
```

The tests above do not download weights. A plain Go build is insufficient for inference without the packaged native libraries. See [the lab guide](research/README.md) for experimental dependencies. The legacy [WPF build](build-0.1.ps1) has a separate C# test driver. The historical client is for study only.

## A useful replication

1. Start with a local reference. Use the same model file, quantization, tokenizer, output budget and question set in every arm.
2. Report processor, OS, RAM, driver, physical cores, logical CPUs, link speed, device selection and thermal availability. Replace names, absolute paths, account IDs and addresses with placeholders.
3. Record cold loading and calibration separately. Alternate the order of trials, report raw samples, medians and counts. Keep the slow runs and say when throttling or paging occurred.
4. Separate single-stream decoding, time to first token and aggregate throughput. Compare token IDs, not only timings. Do not paste private prompts or model contents.
5. Open a pull request with a small script, a sanitized plan and the results. Avoid models, binaries, generated profiles, credentials and local configuration. Identify any third-party material and its terms. Contributions to SOMAR are intended for distribution under MIT.

Areas of interest include memory-constrained model splits, discrete GPUs, longer inputs, CPU topology, queue fairness, thermal sampling and replication on three or more physical hosts.
