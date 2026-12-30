# Reproducing the experiments

For **1.3.0-rc1**, start with the [Windows comparison guide](../docs/MATRIX.md) and [measured results](../docs/SOMAR-MATRIX.pt-BR.md#comparação-de-tarefas). The programs below include earlier prototypes and isolated experiments.

## SOMAR Matrix CPU experiments

See the [three-host research notebook (Portuguese)](../docs/SOMAR-MATRIX.pt-BR.md) for the measured configurations, timing definitions, token disagreements and proposed cache experiments.

The `matrix*.py` programs are experimental drivers for a single greedy stream of
dense Qwen2.5. They run separately from Studio. Use Python 3.11+ x64, the
project's b13801 native CPU libraries, Haswell-compatible CPUs and the exact
14B Q4_K_M and 32B IQ2_XXS files in the catalog. The coordinator currently
requires Linux with the AMD k10temp sensor. It checks the temperature between
groups of operations. The CPU workers can run on Windows or Linux. Only the
coordinator needs the GGUF originals. Keep the repository layout on each host
so the research drivers can import the matching modules from `gestor`.

Use a private, access-controlled test network and two trusted workers. Bind
only the coordinator's private IP and allow inbound connections only from the
two workers for the duration of the experiment. Provision a fresh, short-lived
TLS certificate with that IP in its subject alternative names. In an empty
private session directory on the coordinator place `session.pem`, its private
`key.pem` and an `auth` file containing 32 random bytes encoded as 64 hex
characters. Copy only `session.pem` and `auth` to the workers over authenticated
channels. Keep these files, caches, profiles and logs outside the repository.
Workers receive real weights and activations. Never give them the private key.

Run commands from `research`. The following Bash example uses environment
variables for paths and addresses. Set the Linux library search path to the
matching motor directory. The coordinator accepts workers in the declared
order, independent of arrival order. For every run, launch the coordinator
first, then launch both workers within 90 seconds.

```bash
export LD_LIBRARY_PATH="$MOTOR"
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=2000
common=(--listen "$HOST" --workers "$W" "$S" --motor "$MOTOR" --session "$SESSION" --models "$MODELS")
python3 -B -u matrix_lab.py "${common[@]}" --history "$WORK/train.json" --trials 17 > "$WORK/train.log"
python3 -B -u matrix_lab.py "${common[@]}" --replay "$WORK/train.json" --history "$WORK/test.json" --trials 31 > "$WORK/test.log"
python3 -B matrix_policy.py "$WORK/test.log" "$WORK/train.json"
python3 -B -u matrix_stream.py "${common[@]}" --replay "$WORK/train.json" --history "$WORK/stream.json"
python3 -B -u matrix_decode.py "${common[@]}" --history "$WORK/decode.json" --profile "$WORK/train.json" --tokens 128
```

Each worker uses `python -B matrix_link.py HOST --motor MOTOR --session SESSION --mib BUDGET`.
Replace the uppercase arguments with local settings. The MiB budget covers
weight arenas. Allow additional space for graphs, activations and other users.
The optional `--cache DIR` stores verified fragments for reuse. Use a private,
dedicated directory. Check headroom and set OS process limits on every machine.
The optional coordinator `--verified` accepts a trusted, freshly generated
sha256sum manifest with absolute paths for repeated runs over immutable files.
Omit it to hash the actual model before loading.

The calibration compares local kernels and end-to-end distributed operations
on synthetic vectors. Replay freezes CPU choices and cuts, changes the input
seed and evaluates preselected candidates. The policy tool requires matched
observations. Its default 60% paired win threshold is exploratory. Retrain
after changing the host order, CPU settings or network. The decoder uses
bounded resident fractions and thermal reserves. Its placement can differ from
the standalone calibration, where a whole projection fits on each worker.
Each scenario has independent KV state. Timing excludes intervening scenarios.
The first access can include page faults. Compare generated IDs and examine the
active and wall times separately. Fixed-length tests mask the two standard end
markers. They measure throughput, not answer quality.

To check the effect of Linux thread count, add
`--probe 7 --wshare .30 --sshare .22` to the decoder invocation. This replays
only the first output position over the same prompt cache after warmup, using
two physical cores, all physical cores and all logical CPUs. The fractions are
the shares of the first and second worker. This short control and the
128-token run have different workloads and placements.

For per-layer selection, add `--adapt` to the decoder instead of `--probe`.
The decoder then runs a fourth stream, A, with its own attention cache. It
times the three control placements for every FFN and for the vocabulary head
during the prompt. It skips the first position and freezes the choices before
the first output. Each extra worker must improve median time and win at
least 60% of the paired observations against the current choice. This is an
experimental threshold. It can select the trio even if the pair was rejected.
During calibration A uses the trio. The session writes placements to the
private `--history` file only after checking the generated IDs. Use a fresh
file for each run. Reuse a plan with `--routes PREVIOUS_HISTORY` in place
of `--adapt`, keeping the same model, workers, CPU settings and shares.
Recalibrate if network conditions, thermal limits or hardware change.

For a short second prompt with four physical cores, append
`--adapt --threads 4 --wshare .315 --sshare .21 --tokens 16 --prompt 'Por que chove?'`.
This tests transfer from prompt to generation. The adaptive run pays for all
controls during calibration. It is a comparison harness, not a serving mode.
The `mean_ops_ms` array reports attention and normalization, full FFN paths,
coordinator FFN compute, the two worker FFN times, coordinator wait after local
compute, partial reduction and the vocabulary path. Compute times overlap.
Wait includes receiving and decoding replies. Do not add those times together.
The timing records include only the pauses observed within a given stream,
although previous streams can affect the temperature at its start.

Add `--audit 4` to investigate the fourth generated token. After scoring
the position, the coordinator repeats each FFN on the same input as that
placement and recomputes the complete vocabulary projection on the final
vector. The audit reports the top two IDs, their score margin, the largest
relative FFN error on identical inputs, and drift from the solo stream.
Compare drift at or before the first disagreement, while token histories
still match. Audit work is outside the timers but affects the thermal state.
For a diagnostic replay, use a separate run. Disagreement makes an adaptive
training run fail after logging the measurements. Never reuse an old history
file as evidence that such a run saved a plan.

Use `--compare-reserve` instead of `--adapt` for a matched comparison
of the solo control, BASE (three hosts with the initial FFN split), RESERVE
(three hosts with the extra blocks always assigned to the workers), and LWS
(three hosts switching at 70 °C). All four keep the cooling pauses enabled.
The head and all attention operations are identical among the three distributed
plans. The `shifts` field counts FFN calls using reserve blocks, not changes
of state. Timing with a fixed boundary does not predict a sustained safe load.

For full 14B draft / 32B verification, run
`python3 -B -u matrix_speculate.py "${common[@]}" --tokens 16` and use
`python -B matrix_speculate.py --host HOST --motor MOTOR --session SESSION --mib BUDGET --threads 4`
on each worker. The first and second workers own 14 and 34 layers respectively.
Account for the extra draft model and KV storage before running this test.
After testing, close temporary network access, remove session material and
discard any unneeded private caches. Run the offline tests from the root with
`python -B -m unittest discover -s tests`.

Start with [the results and methodology](../docs/RESEARCH.md). All data are from a small research setup. A missing raw observation stays missing. Results reported only in the earlier notebooks have not been reconstructed.

## CPU cache and IQ2 experiments

The [lab notes](../docs/SOMAR-MATRIX.pt-BR.md#resultados-do-laboratório-de-cache) distinguish
the raw kernel, GGML graph, full FFN, prompt reuse and single-stream measurements.
These tools are separate from the released executables. Use the environment and
trusted TLS sessions described above. The C code assumes little-endian x86-64,
AVX2, FMA and F16C, and the exact b13801 IQ2_XXS and Q8_K ABI. No runtime ISA
fallback is provided. Use a new private scratch directory for WORK. Results
and exported tensors belong there. Run from research.

```bash
zig cc -O3 -mavx2 -mf16c -mfma -fno-math-errno -target x86_64-linux-gnu -fPIC -shared cache_iq2.c -o "$WORK/iq2.so"
zig cc -O3 -mavx2 -mf16c -mfma -fno-math-errno -target x86_64-windows-gnu -shared cache_iq2.c -o "$WORK/iq2.dll"
export SOMAR_TEST_MOTOR="$MOTOR" SOMAR_TEST_CACHE_LIB="$WORK/iq2.so"
python3 -B ../tests/test_cache.py
python3 -B cache_lab.py --motor "$MOTOR" --models "$MODELS" --export "$WORK"
base=(--motor "$MOTOR" --lib "$WORK/iq2.so")
data=("${base[@]}" --folder "$WORK")
python3 -B cache_lab.py "${base[@]}" --gate "$WORK/gate32.bin" --threads 1 2 4 8 --trials 9
python3 -B cache_graph.py "${data[@]}" --labels 14 32 --threads 4 --batch --seed 10691
python3 -B cache_explore.py "${data[@]}" --trials 9
python3 -B cache_explore.py "${data[@]}" --svd --labels 14 32
python3 -B cache_counters.py "${data[@]}" --trials 3 --threads 1 4
python3 -B cache_ffn.py "${base[@]}" --models "$MODELS" --layers 0 1 16 --trials 13
python3 -B cache_decode.py "${base[@]}" --models "$MODELS" --label 32 --compare
```

Use Zig 0.13 or an equivalent C compiler. On Windows select the DLL and
the same two exported gate files. CPU counters require Linux perf permission
for the current process. Only use `--sudo-perf` if already authorized for
the system perf binary. Counter windows are 480 ms and sample the resident
projection. The SVD and cost predictor use NumPy. No training uses prompts.

For the cost comparison, run both graph commands on each host, changing
the thread list to 1 2 3 4 5 6 on the i5 and naming files by host.

```bash
python3 -B cache_graph.py "${data[@]}" --threads 1 2 3 4 8 --rows 128 256 512 1024 2048 4096 8192 12288 18432 27648 --trials 11 > "$WORK/train-L"
python3 -B cache_graph.py "${data[@]}" --threads 1 2 3 4 8 --rows 192 768 1536 3072 6144 10752 16896 24576 --trials 13 --seed 6901 > "$WORK/test-L"
python3 -B cache_learn.py --train "$WORK/train-L" "$WORK/train-W" --test "$WORK/test-L" "$WORK/test-W" --save "$WORK/cost.npz"
```

The two-host SSH control runs from the i5 using `cache_decode.py --motor MOTOR --ssh ALIAS --remote-dir RESEARCH --remote-motor LINUX_MOTOR --remote-models MODELS --threads 6 --remote-threads 4 --mib 3300 --label 32 --share .38`.
Use absolute Linux paths. Place iq2.so in the remote scratch directory with
the scripts and imports. Add `--pack 64` to convert local gate/up on the
coordinator. The remote scope uses a 10 GiB memory limit and no swap.
Precheck available RAM and allow space for the original file mapping,
packed weights, KV state and graph arenas. A full packed copy can exceed
the physical memory of these machines. The 14B control uses `--share .34`.

For the matched TLS experiment use the same HOST, W, S and session procedure
as above. Start one coordinator command, then run the two Windows workers.
Use `python -B cache_cluster.py --connect HOST --motor MOTOR --session SESSION --mib 3190`
on W, and change the budget to 5350 and add `--lib PATH_TO_IQ2_DLL` on S.
These budgets are specific to the measured cuts. Restart both after each run.

```bash
python3 -B -u cache_cluster.py "${common[@]}" --label 14 --share .34 --server-share .22 --prefix 'Explique em linguagem simples para uma turma de ciencias, usando um exemplo do dia a dia. Como se forma a'
python3 -B -u cache_cluster.py "${common[@]}" --label 32 --share .38 --server-share .25 --pack --lib "$WORK/iq2.so"
python3 -B -u cache_cluster.py "${common[@]}" --label 14 --threads 2 --share .37 --server-share .31 --challenge
python3 -B -u cache_cluster.py "${common[@]}" --label 32 --threads 2 --share .38 --server-share .25 --challenge --pack --lib "$WORK/iq2.so"
```

The two prompt controls alternate LW then LWS, followed by LWS then LW.
The second auxiliary is idle during LW. The local and dual recoding runs
follow both controls and check greedy IDs against LWS. The challenge enumerates
243 assignments independently. It changes one time and checks the cached
continuation against a fresh replay. Reuse stays within one model, KV arena,
placement and test session. The fixed-length decoder suppresses end markers,
so the first line and the full sampled text are both relevant. The 256-token
limit and the two-worker topology are properties of this experiment.

## Interactive Qwen 32B lab on Windows

This separate desktop client runs one conversation on a trusted private network.
Use the same b13801 CPU libraries, the two IQ2 builds above and the original
SOMAR 0.9 executable in the project root. Run the following in `research` on
Windows with Python 3.13 x64, Tk, OpenSSH and Windows PowerShell 5.1.
Replace the placeholders with the local lab profile. Never pass a password.

```powershell
python -B chat_install.py BUILD --ssh SSH_ALIAS --linux L_IP --local W_IP --server S_IP --interface NIC --user ACCOUNT
pythonw -B chat_desktop.py
```

The installer extracts the Windows runtime and writes the private profile to
`.somar/chat` under the project root. Keep this directory out of version control.
Linux needs an existing verified SSH profile with key authentication, a user
systemd manager with memory controls, OpenSSL, the supported CPU temperature
sensor, the native engine at `~/TrioIA/TrioIA-Linux/motor` and the exact
`Qwen2.5-32B-Instruct-IQ2_XXS.gguf` under `~/TrioIA/Modelos`.

Two PCs use an SSH tunnel to loopback. Three PCs require existing WinRM
access to the second Windows host, a local credential prompt, and authorized
Linux UFW access. After confirmation the coordinator allows TCP 49327 only
from the two selected Windows addresses on the specified interface, removes
the rules after the TLS handshake and compares UFW status. Check UFW manually
after a power loss or forced termination. No app service is installed.
Sessions release the model after 15 idle minutes. The 256-token budget includes
all retained turns, role markers and the response reserve. See the
[interactive lab notes](../docs/SOMAR-MATRIX.pt-BR.md#chat-qwen-32b-no-windows)
for memory limits, thermal delays and incorrect model outputs.

## Matrix 1.0.0-rc1 desktop, local Studio and native executor

This per-user Windows x64 build is separate from the original SOMAR 0.9.
It targets the three trusted lab hosts. The Windows profiles can run without
Linux once the server GGUF and the selected local partition have been verified
and cached. First import requires the Linux catalog, key-based SSH and
the pinned model above. The Windows Server helper requires WinRM, an account
authorized to manage its scoped firewall rule and OpenSSL on the client
(PATH or Git for Windows). Only open this port for an authorized session.
The test rule is limited to the i5, the server address, TCP 49328 and the
specific temporary Python executable. The listener closes upon pairing.
The rule must stay until disconnect. Check firewall state after a crash.
Use the existing Linux profiles for SSH or the original three-host handshake.

The installer bundles the Windows runtime and CPU libraries. It excludes
model weights, private profiles, credentials and lab timings. Configure the
machines via **Configurar rede**. **Studio local** binds to loopback only,
with a per-process browser capability. End it using **Encerrar o Studio**.
Workers start on demand. Neither server needs an always-on background agent.
The user profile and caches are outside the installer manifest and survive
an uninstall.

For maintainers, build from the project root in PowerShell with the two IQ2
libraries above, Windows Python 3.13 x64, Zig 0.13 and Inno Setup 6.
Use a private temporary directory for WORK. Stage the release DLLs listed
in `mesh_build.py` from the original verified SOMAR executable, the two IQ2
libraries and the project icon in `.somar/chat`. The commands below also
require the existing Studio lab profile for hardware tests.

```powershell
zig cc -O3 -mavx2 -ffp-contract=off -fno-fast-math -fPIC -shared -target x86_64-windows-gnu research/step.c -o .somar/chat/step.dll
zig cc -O3 -mavx2 -ffp-contract=off -fno-fast-math -fPIC -shared -target x86_64-linux-gnu research/step.c -o .somar/chat/step.so
zig cc -O2 -municode '-Wl,--subsystem,windows' -target x86_64-windows-gnu research/mesh_launcher.c -luser32 -o "$WORK/SOMAR.exe"
python -B research/mesh_asm.py .somar/chat
python -B research/mesh_build.py "$WORK"
```

The [lab record](../docs/SOMAR-MATRIX.pt-BR.md#matrix-100-rc1) covers
the timings and limits. `mesh_bench.py` uses balanced prompt order and
separate per-token timings. The `mesh_client.py` test harness expects
an already authorized lab session watching the private work directory.
Use `mesh_chat.py` through the UI for normal interactive connections.
Do not distribute a build containing the lab profile or an SSH identity.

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
