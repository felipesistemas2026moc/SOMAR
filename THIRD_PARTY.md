# Third-party materials

SOMAR source and documentation are distributed with [LICENSE](LICENSE) and [NOTICE](NOTICE). The following components have their own terms.

| Component | Use and license location |
| --- | --- |
| [llama.cpp and GGML b13801](https://github.com/ggml-org/llama.cpp/tree/b13801) | CPU, Vulkan, RPC and model server. [MIT notice](LICENSE-llama.cpp.txt). The build script records the local native modifications. |
| [Go](https://go.dev/LICENSE) | Runtime linked into the Studio 0.9 executables. See `LICENSE-Go.txt` in both release packages. |
| LLVM OpenMP | Windows runtime. See [license](LICENSE-LLVM-OpenMP.txt). |
| MinGW-w64, winpthreads and GCC runtimes | Windows runtime support. See `LICENSE-winpthread.txt` and `LICENSE-GCC.txt` in the executable archive. |
| Python and optional NumPy, threadpoolctl, PyOpenCL and MCP SDK | Installed separately for source experiments. Matrix 1.3.0-rc1 includes CPython 3.13 and Tcl/Tk for Windows. See the installed runtime/LICENSE.txt and bundled library notices. |
| Model weights and tokenizers | External downloads. The selected publisher's terms apply to each file. |
| [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp/commit/75c49f8) and [FFmpeg](https://ffmpeg.org/) | The video lab expects separately supplied native libraries and an FFmpeg executable. Model files, runtime binaries, private inputs and captured activations are excluded from the source update. |

The Studio 0.9 Windows executable contains a ZIP payload that can be inspected with Python's `zipfile` module without executing the program. The Linux archive also includes the upstream engine license under `motor/LICENSE`. The native build process is described in [CONTRIBUTING](CONTRIBUTING.md).

The banner was generated for SOMAR. The architecture diagram is a vector drawing. The performance chart is generated from the archived measurements by [report.py](research/report.py).
