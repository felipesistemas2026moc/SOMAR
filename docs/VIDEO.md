# SOMAR video lab

**How much work can an integrated GPU save on one projection, and what does it cost in accuracy?** On an Intel UHD 630, the most promising compromise was to read 16-bit weights and activations and keep a 32-bit running sum. It saved 26.3% of the summed median times across four blocks. The relative L2 difference stayed below 0.02% in each block.

This experiment replays one operation from a video model. All eight denoising steps of the reference video ran on one CPU. We have no end-to-end GPU speedup, dedicated GPU comparison or visual equivalence result. The experimental code runs separately from Studio and Matrix chat.

[Results CSV](data/anisora-precision.csv) · [Full notebook in Portuguese](SOMAR-MATRIX.pt-BR.md) · [OpenCL source](../research/wan_precision.py)

## What we measured

We recorded 48 of 432 positions at each of eight steps of a single AniSora v3 Q4_K_M shot. Each timing covers eight multiplies of a 48 × 5,120 input by a 5,120 × 13,824 weight matrix from the first projection of a feed-forward network (FFN). The positions span three latent time slices. We tested blocks 0, 19, 39 and 5 in that order on an Intel UHD 630, driver 31.0.101.2140.

| Block | FP32 (ms) | FP16 inputs and weights, FP32 sum (ms) | Relative L2 | FP16 including the sum (ms) | Relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 498.957 | 363.352 | 0.0070% | 256.400 | 0.7262% |
| 5 | 504.275 | 367.080 | 0.0138% | 258.005 | 0.8570% |
| 19 | 498.840 | 366.449 | 0.0184% | 257.837 | 0.8651% |
| 39 | 499.879 | 379.143 | 0.0171% | 269.187 | 0.8783% |
| **Sum of medians** | **2,001.951** | **1,476.024** | | **1,041.429** | |

- Each cell is a median of five timed repetitions following warm-up. We reversed mode order each round. Reductions are `1 - sum(variant medians) / sum(FP32 medians)`. The CSV retains the recorded medians. The benchmark reports individual trial times on each run.
- We unpacked GGUF Q4_K weights and Q8_K inputs before timing. Weights stayed resident, packed in strips of 64 columns. Timing includes activation conversion, submission, input and output transfers, and waiting for each output. It excludes loading, compilation, initial dequantization and weight packing. All outputs were stored in FP32.
- Error is `100 * norm(candidate - FP32) / norm(FP32)` over all output elements in a block. FP32 is the OpenCL baseline on dequantized operands. It was checked against the CPU trace. This metric cannot predict the appearance or motion of a rendered clip.
- The controls are our own kernels. A different packed FP32 routine took 457.941 ms in a separate block 5 run. The same shape with quantized GGML on an i5-8400 took 141.657 ms. Comparing different backends mixes hardware, arithmetic and memory layout. A useful next control would be the device vendor's tuned matrix library.

## Can we skip rows?

The input changed at every step. None of 1,536 sampled Q8_K rows repeated exactly within its layer, and none of 26,880 consecutive quantized block pairs matched. We tried predicting a row from its history and checking 64 evenly spaced output columns before accepting reuse. A succession of small changes can leave the unobserved columns far behind.

At a 10% pilot threshold on block 5, comparing to the previous step admitted 161 rows, 120 of which exceeded that threshold on hidden columns. Comparing to the **last fully computed value of each row** admitted 91 rows, with three violations. Reusing the entire FFN from the first projection's signal still gave 47 violations in 91 rows. This is why the estimator stays offline.

A separate trial combined FP16 and reuse on block 5. The FP16 replay control took 267.374 ms. A 10% pilot threshold took 245.205 ms with a 3.36% overall difference from full FP32. At 30%, time fell to 156.665 ms but that difference reached 16.25%. Captured inputs stayed fixed. This does not measure how errors propagate through a generated video.

## Where distribution helped

In a separate CPU experiment, three computers each processed 720 distinct positions from a single 2,160-position FFN. One Ryzen 5 3400G took 4.6206 s. The Ryzen and two i5-8400s took 1.8548 s including communication, with byte-identical outputs. The 2.49× ratio applies to that FFN. Attention and other stages still occupied the coordinator. A later mixed-OS attention test failed the agreed byte-equality check. We excluded its timing from validated speedups.

The full reference used for the precision study took 1,042.8 seconds on a Ryzen 5 3400G for eight displayed frames at 16 fps and 256 × 144. Green and red artifacts and an abrupt motion change were already visible in this reference. A separate 14-second low-quality attempt with 112 native frames finished in 42 min 47 s but failed visual review. The target of 224 original frames in 30 minutes remains open.

## Run a local replication

Use a private folder outside the checkout. The examples below use PowerShell from the repository root. Keep the trace local. It contains activations from your own input. The repository excludes model weights, native binaries, original keyframes and traces. Replicas using other inputs will differ.

1. Use a compatible x86-64 CPU with AVX2, Python 3.11 or newer, NumPy, FFmpeg with libx264, and trusted shared libraries from stable-diffusion.cpp revision `75c49f8` with its matching GGML CPU backend. The native adapter depends on this specific ABI. The test ran with Python 3.13.5 and NumPy 2.2.6. The OpenCL precision test additionally used PyOpenCL 2026.1.5 and a GPU exposing `cl_khr_fp16`.
2. Put `AniSora-v3-Q4_K_M.gguf`, `clip_vision_h.safetensors`, `umt5-xxl-encoder-Q4_K_M.gguf` and `Wan2_1_VAE_fp32.safetensors` in one model directory. Use the exact files matching [these digests](../research/wan_video.py). The first projection is also checked by layer. Use models and images you have permission to use.
3. In the private working folder, put your own `start1.png`, `end1.png` and a one-item `shot.json`. For example, `[{"prompt":"A paper boat drifts across a pond","seed":7357}]`. This example is a new input. Set the three environment variables below to existing absolute directories. Choose an unused output name and a trace directory that does not yet exist.
4. Capturing the trace is the expensive part. Allow room for the model, working memory and about 150 MiB for trace files. Check available memory first. The example uses one local process and a RAM reserve. Windows temperature monitoring was unavailable.

```powershell
$work = $env:SOMAR_PRIVATE
$models = $env:SOMAR_MODELS
$engine = $env:SOMAR_ENGINE
if (!$work -or !$models -or !$engine) { throw "Set SOMAR_PRIVATE, SOMAR_MODELS and SOMAR_ENGINE" }
$trace = Join-Path $work 'trace'
python -m research.wan_live solo --engine-dir $engine --models $models --anisora --storyboard "$work/shot.json" --end-frame --width 256 --height 144 --frames 9 --fps 16 --steps 8 --threshold 400 --basis-dir $trace --forecast-trace --output "$work/reference.mp4" --verify-files --reserve 1500
```

The capture should log 320 fused FFNs and create `reference-01.mp4` plus 32 matched pairs of `.bin` and `.q8` samples. The conditioned first frame is omitted. Reuse the same capture for all comparisons.

```powershell
python -m research.wan_forecast $trace --per-layer
python -m research.wan_replay $trace $models $engine --rounds 7
python -m research.wan_replay_ffn $trace $models $engine
python -m research.wan_replay $trace $models $engine --gpu
foreach ($block in 0,19,39,5) {
    python -m research.wan_precision $trace $models $engine --short --layer $block --rounds 5
}
python -m research.wan_precision $trace $models $engine --short --layer 5 --reuse
```

Use `--gpu-index` to select an OpenCL device. The CPU projection and FFN replay commands default to block 5. The forecast evaluation trains on even positions in the first five steps and evaluates odd positions in the final three, using true previous outputs. It does not establish generalization to other shots.

## Temporal prediction and partial FFNs

An FFN has two weight matrices separated by a nonlinear activation. If we select a hidden neuron, we need its row in the first projection, its bias and its matching column in the second projection. The quantized CPU path moves complete groups of 256 neurons. OpenCL can also reorder individual neurons after dequantization. The output of each part is additive before the final output bias. Changing the order of summation can still affect rounding.

We used a separate 64 × 64 capture with eight steps and a single image guide. On block 5, computing half of the groups on the UHD 630 and predicting the rest took 200.56 ms instead of 379.26 ms for the final four steps with everything ready. The relative L2 error was 36.69%. Selecting individual neurons brought the error down to 23.42%. Preparing both partitions and their history on the original path cost about 1.96 seconds. This made the shortcut slower for a single shot.

Other results from the same study include the following.

- Recursive prediction on held-out positions of block 5 reached 30.07%, 52.10% and 68.20% relative error at horizons one, two and three. The neural predictor had access to the first five steps.
- Picking precision on the first step subject to 0.05% relative error selected mixed precision in 20 of 20 trials. Including calibration reduced the time saved on four first projections from 27.60% to 8.88% versus our FP32 implementation.
- A separate CPU-only test of online softmax reduced peak **score matrix** storage from 6.22 MB to 2.07 MB in three chunks. Median time went from 14.32 to 13.44 ms on synthetic inputs. This excluded network transfer.

### Resident weights and a low-rank correction

We made a new 128 × 96 AniSora capture with the same initial guide and seed 7357 as the 64 × 64 test. A Ryzen 5 3400G ran the full model. Eight Euler steps took 510.79 s and VAE decoding took 20.46 s. The timed process took 585.6 s. The eight displayed frames at 16 fps were distinct, but colored streaks obscured the subject even in the reference. We sampled 48 of 144 positions per step at blocks 0, 5, 19 and 39. No GPU ran the complete model.

**Layout control, block 5.** With the full matrices already resident, pick 27 of 54 groups by change after GELU in the first four steps. Prepare this subset once per trial and replay it for eight calls. Each path returned exactly the same 8 × 48 × 5,120 values. All times in the table are medians in milliseconds across five warm trials on the UHD 630. The total is the median of paired sums.

| Layout | Preparation | Eight products | Combined | Reduction vs host repack |
| --- | ---: | ---: | ---: | ---: |
| Unpack and copy again from host | 473.60 | 386.39 | 859.85 | — |
| Gather resident weights on the GPU | 30.74 | 391.25 | 420.91 | 51.05% |
| Read by group index | 0.22 | 406.33 | 406.55 | 52.72% |

The first call includes kernel compilation and shared warm-up effects. Preparation alone took 1,104 ms on the host path, 1,137 ms for indexing and 537 ms for gathering in that order. Later calls saved preparation time. Indexed products themselves were slower. The first two runs saved 53.85% and 53.46% in combined time with indexing. The table uses run 3, after integration. **Individual neurons** require gathering instead of the group directory. For 6,912 selected neurons, combined time fell from 937.83 to 410.66 ms (56.21%), again with exact output agreement against the same subset. [All warm layout trials](data/anisora-layout.csv)

**Full workload control.** With kernels warm, splitting block 5 into two fixed halves on one GPU took 815.26 ms plus 1.90 ms of indexed preparation, compared with 761.34 ms for eight full calls. Recalculating both parts on steps 0, 1, 3, 5 and 7 and predicting one part on steps 2, 4 and 6 took 681.38 ms plus 1.90 ms. It saved 10.25% but introduced 13.46% relative L2 error. The worst row reached 59.15%. Both tests used the recorded inputs. The renderer still evaluates the complete FFN.

**Can the changing part be concentrated?** Select 6,912 individual neurons by activation change on steps 0–3. The table shows their share of squared activation changes before and after the cut, and two errors over steps 4–7 against complete mixed-precision OpenCL. Held-out changes include the transition from step 3 to 4.

| Block | Prefix share | Held-out share | Position-wise L2 error | Rank ≤ 144 correction L2 error |
| --- | ---: | ---: | ---: | ---: |
| 0 | 97.14% | 86.46% | 10.08% | 9.95% |
| 5 | 89.69% | 81.27% | 19.11% | 18.47% |
| 19 | 77.35% | 69.00% | 33.56% | 34.14% |
| 39 | 89.81% | 72.16% | 15.48% | 15.48% |

For block 5, weighting scores by the down projection and adding the low-rank correction reached 18.23% error and took 608.23 ms including setup versus 369.36 ms for full evaluation. The grouped i5-8400 control with six GGML threads took 138.16 ms. Its unweighted position-wise approximation took 204.31 ms including setup with 29.23% error. Group granularity, kernels and arithmetic differ across devices. All 24 approximate cases lost to their matching baseline once setup was counted. [Per-trial data and errors](data/anisora-representation.csv)

### Reproduce the new experiments

For a separate capture, use the command above with a new trace and output path, omit `--end-frame`, and set `--width 128 --height 96 --threshold 48`. For the earlier shot use 64 × 64 and the same threshold. Keep the same eight sampler steps and nine internal frames. Check that the log contains 320 FFN calls. Choose the BLAS thread limits before launching Python.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m research.wan_online_attention
python -m research.wan_forecast $trace --rollout
python -m research.wan_precision $trace $models $engine --short --calibrate-percent 0.05
python -m research.wan_delta $trace $models $engine --diagnose --counts 27
python -m research.wan_delta $trace $models $engine --gated --layer 0
python -m research.wan_delta $trace $models $engine --gpu --neurons --counts 27
python -m research.wan_delta $trace $models $engine --gpu --trajectory --warm-layout --counts 27
python -m research.wan_delta $trace $models $engine --gpu --indexed --trajectory --warm-layout --counts 27
python -m research.wan_representation $trace $models $engine --gpu --packing-only --groups
python -m research.wan_representation $trace $models $engine --gpu --packing-only
python -m research.wan_representation $trace $models $engine --layer 5
foreach ($block in 5,0,19,39) {
    python -m research.wan_representation $trace $models $engine --gpu --layer $block
}
```

`wan_delta --gpu` gathers resident FP16 weights by default for partitions. Use `--indexed` for a 256-channel directory, `--neurons` to select individual channels, or `--host-pack` to reproduce the old group layout. The `--packing-only` tests use identical subsets, time preparation and eight products separately, reverse order each round, synchronize and reject any unequal output. These layout checks include a replay of the calibration steps. They do not measure prediction or complete video generation. A fresh process may include compilation in the first partition time. The warm trajectory comparison above ran in the same OpenCL context after the layout check.

`wan_representation` uses the first four steps to decide what to compute at the last four. It compares changes after GELU, changes weighted by squared down-projection column norms, and weighted residuals from leaving one calibration step out at a time. The scores ignore cancellation between neurons. The CPU uses whole groups. GPU selection uses the same captured CPU activations, followed by evaluation against full mixed-precision OpenCL on the same device.

The active branch is evaluated directly. The remaining output history is the full prefix minus the active prefix. The position-wise estimator fits the current input from its own history. The other estimator learns a shared linear correction around the final prefix step. With input differences `R`, output differences `D` and a diagonal ridge term, the factors are `R.T` and `solve(R @ R.T + λI, D)`. This limits the rank to 144 with 48 sampled positions. The correction acts after the nonlinearity on the output branch. It does not assume GELU commutes with a change of basis.

Projection timings include transfers of inputs and outputs. The reported `net_ms` also charges measured norm computation, scoring, subset preparation, rebuilding the history and fitting when needed. The four common full prefix steps, initial model unpacking, capture and any cost of extracting intermediate activations in a live renderer are excluded. No approximate output controls a later denoising step.

## Contribute a result

Please report the GPU, driver, model revision, workload shape, median and spread, numerical error, and whether transfers and synchronization were included. Compare against your fastest available library with the same operands. Include cases where the library wins. For end-to-end experiments, hold inputs, seed, step count and decoder fixed and review motion and artifacts separately from latency.

[Open a discussion](https://github.com/felipesistemas2026moc/SOMAR/discussions) with aggregate results only. Do not attach raw activations, private prompts, hostnames or network addresses.
