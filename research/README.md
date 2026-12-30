# Reproducing the experiments

Start with [the results and methodology](../docs/RESEARCH.md). All data are from a small research setup. A missing raw observation stays missing. Results reported only in the earlier notebooks have not been reconstructed.

## Check the archive without running inference

From the repository root run `python -B research/report.py --check` with Python 3.11 or later. It recomputes the displayed medians, checks throughput arithmetic, tests for token disagreement in the headline cases and compares the chart with the committed SVG. Run without `--check` to regenerate the figure.

| Dataset | Unit of observation |
| --- | --- |
| [engine.ndjson](../docs/data/engine.ndjson) | One stage configuration, timed round, summary or thermal reading. Group by `series` and `session`. Filter to rows with `modo` for timings. |
| [queue.ndjson](../docs/data/queue.ndjson) | One ten-request round with job counts by host, throughput, batch completion percentiles and available Linux sensor data. |
| [matrix.ndjson](../docs/data/matrix.ndjson) | 1,431 historical records across 33 series. Some records aggregate several inner samples. Host identifiers and absolute monotonic timestamps are omitted. |
| [replay.ndjson](../docs/data/replay.ndjson) | A separate Windows smoke run of the adapted CPU and full-model research scripts. |

On engine rows, `segundos` is total wall time, `primeiro_ms` is median first emission, `calculo_ms` and `chamadas` are per-stage times and call counts. `divergentes` counts differing token positions versus the serial control within each invocation. `inteiro` means control, `grupos` means grouped, `serie` means serial and `pipeline` means overlapped. Launch records show `carga_s` separately. The calibration key includes the model, CPU, affinity, threads, projection, dimensions and GGUF type. A profile label such as `down/qtype14/32/4` indicates width 32 measured with chunks of four.

## Reproduce the staged comparison

Use [the release package](https://github.com/felipesistemas2026moc/SOMAR/releases/tag/v0.9.0) and the exact catalog model on every worker. Start from [the local plan](../examples/solo.json) or [the two-host plan](../examples/duo.json). Replace sample paths, SSH alias and CPU IDs for your machine. Verify the SSH host identity outside SOMAR. The Windows coordinator must have Python on PATH. A Linux worker uses `python3`. The optional [per-layer plan](../examples/individual.json) also exercises manual projection splits on layer zero.

```powershell
.\SOMAR.exe engine --plano .\examples\solo.json --comparar --repeticoes 5
.\SOMAR.exe engine --plano .\examples\duo.json --comparar --repeticoes 5
.\SOMAR.exe core .\examples\sustentavel.json
```

- **abba-v08 and abba-solo** use two requests, six fixed outputs each and five repetitions per launch. Build the historical `trio-0.8` tag using its own packaging scripts. For the old executable remove `adaptar` and `verificar`, use `bloco` 8 and `grupos` auto. Invoke `TrioIA.exe fluxo` using that plan. Alternate old, new, new, old. Use the same model and six threads. The local chart pools ten rounds per version. For a warm reproduction run a preliminary comparison with both versions.
- **abba-duo** uses one additional five-round distributed launch after the four local launches. The stage cut is 7 + 17. **batch-solo** and **batch-duo** use 16 requests, eight fixed outputs and three repetitions per strategy.
- **first, solo, duo, triple and legacy** are exploratory 0.9 development runs. The three-process run used only two computers. **final-** series include release-candidate checks performed during other workstation activity. They are retained separately. **final-individual** uses three samples per calibration, two repetitions per session, and two sessions.
- **Replica queue** uses the sustainable example. Change `Politica` to `dinamica` for the default control. The recorded sequence was one control session followed by two sustainable sessions. All sessions used two complete replicas and two slots per host. This order leaves possible warmup and thermal effects.
- Use a new `SOMAR_HOME` directory per host for a cold profile, or `SOMAR_HISTORY=0` to disable persistence. Record which you used. Setting `SOMAR_TERMICO=76,58` on the Linux worker mirrors the experimental pause and resume thresholds. A sensor may be unavailable.

## Historical matrix suite

The scripts below preserve experiments and hardware assumptions. Some have been adapted to use 0.9 graph allocation, configurable paths and example SSH settings. They are research drivers, and several execute a full trial when invoked. Review RAM and temperature requirements first. Use an isolated environment with OpenBLAS-backed NumPy and threadpoolctl. Set `OPENBLAS_NUM_THREADS=1` before starting. GPU tests also require PyOpenCL and a compatible OpenCL driver. The product's GPU path itself uses Vulkan.

| Script | Experiment |
| --- | --- |
| [bench.py](bench.py) | FP32 matrix multiplication, thread counts, batching and reuse, with FP64 checks. Run `python -B research/bench.py`. |
| [block.c](block.c), [tile.py](tile.py) | CPU cache blocking, prefetch, loop order and fusion. Build an AVX2/FMA shared library on a compatible machine. On Linux use `cc -O3 -mavx2 -mfma -fPIC -shared research/block.c -o "$WORK/block.so"`, then set `SOMAR_BLOCK` to its absolute path. |
| [gpu.py](gpu.py), [gpu10.py](gpu10.py) | OpenCL kernel shapes, copies, precision and mixed CPU/GPU work over timed windows. |
| [qffn.py](qffn.py), [precision.py](precision.py), [shape.py](shape.py), [edges.py](edges.py), [sweep.py](sweep.py) | Weight types, shapes, tails, isolated FFNs and scheduling. Use CPU libraries matching b13801 and a Haswell-compatible CPU. |
| [full.py](full.py), [tails.py](tails.py), [prompts.py](prompts.py) | End-to-end prototype with flexible widths. Run `python -B research/full.py 05`. The 14 and 32 cases require the corresponding models and ample RAM. |
| [net.py](net.py), [dist.py](dist.py), [ten.py](ten.py), [term.py](term.py) | SSH activation transfer, scheduling of independent products and ten-second windows. The Linux thermal wrapper is for the Ryzen k10temp test setup. |

For GGML scripts set `SOMAR_MODELS` to a folder with just one matching file per model and `SOMAR_MOTOR` to the native library directory. On Linux use the release's `motor` folder. Windows users can extract the DLLs from the ZIP payload of their verified executable. Do not load arbitrary libraries. Only CPU bench and the small full-model replay were re-executed from this archived suite for the release. Other scripts preserve the earlier experiments and may require hardware-specific adjustments.

The network drivers assume a Windows coordinator running from this directory, and the same scripts plus Python dependencies on an authorized Linux machine. Set `SOMAR_SSH` to a configured SSH host alias and `TRIO_R` to the remote temporary directory matching `/tmp/trio-matriz.<alphanumeric>`. The worker runs from that directory. The pause log is local to the experiment. These scripts do not set up remote access.

For historical matrix rows, the prefix `L` generally denotes Linux. `ms` and the inner samples `s` from the CPU comparison driver are milliseconds, `g` is GFLOP/s, and `err` is the recorded check for that driver. The full-model records use seconds. The ten-second drivers count completed products with resident inputs, separate from the network activation tests. The archive also retains rejected arithmetic and library trials whose standalone drivers are unavailable. Inspect the individual tags before aggregating results.
