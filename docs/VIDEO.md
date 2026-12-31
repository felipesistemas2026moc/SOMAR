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

## Contribute a result

Please report the GPU, driver, model revision, workload shape, median and spread, numerical error, and whether transfers and synchronization were included. Compare against your fastest available library with the same operands. Include cases where the library wins. For end-to-end experiments, hold inputs, seed, step count and decoder fixed and review motion and artifacts separately from latency.

[Open a discussion](https://github.com/felipesistemas2026moc/SOMAR/discussions) with aggregate results only. Do not attach raw activations, private prompts, hostnames or network addresses.
