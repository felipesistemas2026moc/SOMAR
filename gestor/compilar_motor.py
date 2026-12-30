"""Compila os componentes do motor do Trio IA 0.3 no Ubuntu 24.04 x86-64."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile


SHA256 = '2c68ea8fad33737e4bb2a857bad4309f1ec072fd55b8a5137f2ae5bd3dbbcd57'
WINDOWS = ['ggml-base.dll','ggml.dll','ggml-rpc.dll','ggml-rpc-server.exe','llama.dll',
           'llama-common.dll','llama-server-impl.dll','llama-server.exe','mtmd.dll']
LINUX = ['libllama.so.1','libggml-base.so.1','libggml-rpc.so']

def adaptar():
    p=Path('src/llama.cpp')
    s=p.read_text()
    old='size_t llama_max_devices(void) {\n    return 16;'
    new=old.replace('16','128')
    assert old in s or new in s
    p.write_text(s.replace(old,new))
    p=Path('ggml/src/ggml-backend.cpp')
    s=p.read_text()
    p.write_text(s.replace('#define GGML_SCHED_MAX_BACKENDS 16\n','#define GGML_SCHED_MAX_BACKENDS 129\n'))
    old='            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);'
    new=r'''            static const bool trio_measure = getenv("TRIO_MEDIR") != nullptr;
            const int64_t trio_start = trio_measure ? ggml_time_us() : 0;
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            if (trio_measure && ec == GGML_STATUS_SUCCESS) {
                ggml_backend_synchronize(split_backend);
                fprintf(stderr, "TRIO_US %s %lld\n", ggml_backend_dev_name(ggml_backend_get_device(split_backend)), (long long) (ggml_time_us()-trio_start));
            }'''
    s=p.read_text()
    if 'TRIO_US' not in s:
        assert s.count(old)==1
        p.write_text(s.replace(old,new))
    p=Path('ggml/include/ggml-rpc.h')
    s=p.read_text()
    p.write_text(s.replace('GGML_RPC_MAX_SERVERS       16','GGML_RPC_MAX_SERVERS       128'))
    p=Path('CMakeLists.txt')
    s=p.read_text()
    if 'set(CMAKE_SHARED_LIBRARY_PREFIX "")' not in s:
        s=s.replace('option(LLAMA_BUILD_COMMON','if(MINGW)\nset(CMAKE_SHARED_LIBRARY_PREFIX "")\nset(CMAKE_SHARED_MODULE_PREFIX "")\nendif()\noption(LLAMA_BUILD_COMMON')
    p.write_text(s)
    p=Path('ggml/src/ggml-rpc/ggml-rpc.cpp')
    s=p.read_text()
    begin='    rpc_ctx->dispatcher->graph_compute(rpc_ctx->device, cgraph);'
    end='    size_t free, total;\n    ggml_backend_dev_t dev = ggml_backend_get_device(backends[dev_id]);'
    assert s.count(begin)==1 and s.count(end)==1
    s=s.replace(begin,begin+'''
    // The dispatch queue alone does not wait for completion on the remote device.
    static const bool trio_measure = getenv("TRIO_MEDIR") != nullptr;
    if (trio_measure) {
        (void)rpc_ctx->dispatcher->call<RPC_CMD_GET_DEVICE_MEMORY>({ rpc_ctx->device });
    }''')
    p.write_text(s.replace(end, '    ggml_backend_synchronize(backends[dev_id]);\n'+end))
    cpp=Path('.')
    p=cpp/'tools/server/server.cpp'
    s=p.read_text()
    start=s.index('    // start the stream session manager GC right after common init')
    end=s.index('    if (!common_params_parse(argc',start)
    s=s[:start]+s[end:]
    s=s.replace('    SRV_INF("%s", "initializing ...\\n");','    server_stream_session_manager_start();\n    SRV_INF("%s", "initializing ...\\n");',1)
    assert 'server_stream_session_manager_start();' in s
    p.write_text(s)
    (cpp/'common/arg.cpp').write_text((cpp/'common/arg.cpp').read_text().replace('common_print_available_devices();','common_print_available_devices();\n            fflush(stdout);'))

def compilar(raiz,so,destino,jobs):
    args=['-DCMAKE_BUILD_TYPE=Release','-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG',
          '-DCMAKE_C_FLAGS_RELEASE=-O2 -DNDEBUG',
          '-DBUILD_SHARED_LIBS=ON',
          '-DGGML_BACKEND_DL=ON',
          '-DLLAMA_BUILD_COMMON=ON',
          '-DLLAMA_BUILD_TOOLS=ON',
          '-DLLAMA_BUILD_SERVER=ON',
          '-DGGML_NATIVE=OFF',
          '-DGGML_RPC=ON',
          '-DGGML_CPU=OFF',
          '-DGGML_CCACHE=OFF',
          '-DLLAMA_BUILD_NUMBER=13801',
          '-DLLAMA_BUILD_COMMIT=trio03',
          '-DLLAMA_BUILD_IS_DEV=OFF',
          '-DLLAMA_OPENSSL=OFF',
          '-DLLAMA_BUILD_UI=OFF',
          '-DLLAMA_USE_PREBUILT_UI=OFF',
          '-DLLAMA_BUILD_APP=OFF',
          '-DLLAMA_BUILD_TESTS=OFF',
          '-DLLAMA_BUILD_EXAMPLES=OFF',
          '-DLLAMA_ALL_WARNINGS=OFF',
          '-DGGML_ALL_WARNINGS=OFF',
          '-DLLAMA_SUBPROCESS=OFF']
    if so=='windows':
        args+=['-DCMAKE_SYSTEM_NAME=Windows','-DCMAKE_SYSTEM_PROCESSOR=AMD64',
               '-DCMAKE_C_COMPILER=x86_64-w64-mingw32-gcc-posix',
               '-DCMAKE_CXX_COMPILER=x86_64-w64-mingw32-g++-posix',
               '-DCMAKE_RC_COMPILER=x86_64-w64-mingw32-windres',
               '-DCMAKE_EXE_LINKER_FLAGS=-Wl,--stack,16777216','-DGGML_OPENMP=OFF']
    b=raiz/so
    subprocess.run(['cmake','-S','.','-B',b,'-G','Ninja',*args],check=True)
    targets=['llama-server','ggml-rpc-server'] if so=='windows' else ['llama']
    subprocess.run(['ninja','-j',str(jobs),'-C',b,*targets,'ggml-rpc'],check=True)
    destino.mkdir(exist_ok=True,parents=True)
    nomes=(WINDOWS if so=='windows' else LINUX).copy()
    for nome in nomes:
        shutil.copyfile(b/'bin'/nome,destino/nome)
    if so=='windows':
        for nome in ['libwinpthread-1.dll','libgcc_s_seh-1.dll','libstdc++-6.dll']:
            caminho=subprocess.check_output(['x86_64-w64-mingw32-g++-posix','-print-file-name='+nome],text=True).strip()
            shutil.copyfile(caminho,destino/nome)
            nomes.append(nome)
        shutil.copyfile('/usr/share/doc/mingw-w64-common/copyright',destino/'LICENSE-winpthread.txt')
        (destino/'LICENSE-GCC.txt').write_bytes(Path('/usr/share/doc/gcc-13-base/copyright').read_bytes()+
                Path('/usr/share/common-licenses/GPL-3').read_bytes())
    strip='x86_64-w64-mingw32-strip' if so=='windows' else 'strip'
    subprocess.run([strip,'--strip-unneeded',*[destino/nome for nome in nomes]],check=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fonte',type=Path,required=True)
    parser.add_argument('--saida',type=Path,required=True)
    parser.add_argument('--alvo',choices=['linux','windows'],action='append')
    parser.add_argument('--jobs',type=int,default=3)
    args=parser.parse_args()
    destino=args.saida.resolve()
    os.environ['PATH']='/usr/bin:/bin'
    with tempfile.TemporaryDirectory(prefix='trio-fonte-') as tmp:
        raiz=Path(tmp)
        arquivo=args.fonte
        if hashlib.sha256(arquivo.read_bytes()).hexdigest()!=SHA256:
            raise ValueError('A revisão do motor diverge de b13801')
        with tarfile.open(arquivo) as pacote:
            pacote.extractall(raiz,filter='data')
        antigo=Path.cwd()
        try:
            os.chdir(raiz/'llama.cpp-b13801')
            adaptar()
            for so in args.alvo or ['linux','windows']:
                compilar(raiz,so,destino/so,args.jobs)
        finally:
            os.chdir(antigo)
if __name__=='__main__':
    main()
