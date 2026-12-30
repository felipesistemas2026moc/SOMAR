"""Compilação reproduzível dos dois clientes com módulos oficiais verificados."""
import argparse
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
VERSAO = 'b13801'
PACOTES = {
    'win-cpu-x64.zip':'2623467740c065b615f2632c3a93070618eb891d316ddfc3dd1ebd5fb372f2e2',
    'win-vulkan-x64.zip':'302b14a070213d5d51ffa39feb1ca55e1036f3a86ca02278d364af42b5b481a1',
    'ubuntu-x64.tar.gz':'55a4deab44cd11f9543c1f081e48155137dcc11d4a887116a86aa85b0e85b48f',
    'ubuntu-vulkan-x64.tar.gz':'163c73481223e4cb03243e6f400a6804cd2dad6e31dda3dad72433a76a788fe4',
}
LINUX={'ggml-rpc-server','llama-server','libllama-server-impl.so','libggml-rpc.so',
       'libggml.so.1','libggml-base.so.1','libllama.so.1','libllama-common.so.1','libmtmd.so.1','LICENSE'}
WIN={'ggml-rpc-server.exe','llama-server.exe','llama-server-impl.dll','ggml-base.dll','ggml.dll','ggml-rpc.dll',
     'llama-common.dll','llama.dll','mtmd.dll','libomp.dll','LICENSE-LLVM-OpenMP'}

def build(out,cache,platforms,nativo):
    if not nativo:
        raise ValueError('Indique --nativo com os componentes de 0.3 gerados por compilar_motor.py')
    # Módulos de CPU e Vulkan vêm dos pacotes verificados. O agendador e
    # a biblioteca llama são compilados do código-fonte da mesma revisão.
    with tempfile.TemporaryDirectory(prefix="trio-build-") as stage:
        work=Path(stage)
        def obter(tipo):
            nome=f'llama-{VERSAO}-bin-{tipo}'
            if cache:
                arq=cache/nome
            else:
                arq=work/nome
                urllib.request.urlretrieve(f'https://github.com/ggml-org/llama.cpp/releases/download/{VERSAO}/{nome}',arq)
            if hashlib.sha256(arq.read_bytes()).hexdigest()!=PACOTES[tipo]:
                raise ValueError(f'Hash divergente em {nome}')
            return arq
        def compilar(so,nome):
            dest=work/nome
            env=dict(os.environ,GOOS=so,GOARCH='amd64',CGO_ENABLED='0',GOTOOLCHAIN='local')
            subprocess.run(['go','build','-trimpath','-buildvcs=false','-ldflags=-s -w','-o',str(dest),'.'],cwd=ROOT,env=env,check=True)
            return dest
        def entregar(src):
            if not out.is_dir():
                raise ValueError('Diretório de saída ausente')
            dst=out/src.name
            shutil.copyfile(src,dst)
            print(dst.name,dst.stat().st_size,hashlib.sha256(dst.read_bytes()).hexdigest())
        goroot=Path(subprocess.check_output(['go','env','GOROOT'],text=True).strip())
        if 'windows' in platforms:
            exe=compilar('windows','SOMAR.exe')
            with zipfile.ZipFile(exe,'a',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as pack:
                with zipfile.ZipFile(obter('win-cpu-x64.zip')) as cpu,zipfile.ZipFile(obter('win-vulkan-x64.zip')) as gpu:
                    if not WIN.issubset(cpu.namelist()):raise ValueError('Pacote de CPU incompleto')
                    for f in cpu.namelist():
                        if f in WIN or re.fullmatch('ggml-cpu-[a-z0-9]+[.]dll',f):
                            native=nativo/'windows'/f
                            cross=f in WIN and f not in {'libomp.dll','LICENSE-LLVM-OpenMP'}
                            pack.writestr(f,native.read_bytes() if cross else cpu.read(f))
                    pack.writestr('trio-vk.dll',gpu.read('ggml-vulkan.dll'))
                for name in ['libstdc++-6.dll','libgcc_s_seh-1.dll','libwinpthread-1.dll','LICENSE-GCC.txt','LICENSE-winpthread.txt']:
                    pack.write(nativo/'windows'/name,name)
                pack.write(ROOT.parent/'LICENSE-llama.cpp.txt','LICENSE-llama.cpp.txt')
                for notice in ('LICENSE','NOTICE'):pack.write(ROOT.parent/notice,notice)
                pack.write(goroot/'LICENSE','LICENSE-Go.txt')
                for script in ('laboratorio_ffn.py','pipeline_qwen.py','trio_mcp.py','laboratorio_telemetria.py','fluxo.py','somar.py','fluxo_winrm.ps1'):
                    pack.write(ROOT/script,script)
            entregar(exe)
        if 'linux' in platforms:
            app=compilar('linux','SOMAR')
            output=work/'SOMAR-Linux-x64.tar.gz'
            with tarfile.open(output,'w:gz',compresslevel=7) as dst:
                def add(name,data,mode=0o755):
                    info=tarfile.TarInfo('SOMAR-Linux/'+name)
                    info.size,info.mode=len(data),mode
                    dst.addfile(info,io.BytesIO(data))
                add('SOMAR',app.read_bytes())
                for notice in ('LICENSE','NOTICE'):add(notice,(ROOT.parent/notice).read_bytes(),0o644)
                add('LICENSE-Go.txt',(goroot/'LICENSE').read_bytes(),0o644)
                add('LEIA-ME.md',(ROOT/'LEIA-ME.md').read_bytes(),0o644)
                for script in ('laboratorio_ffn.py','pipeline_qwen.py','trio_mcp.py','laboratorio_telemetria.py','fluxo.py','somar.py','fluxo_winrm.ps1'):
                    add(script,(ROOT/script).read_bytes(),0o644)
                with tarfile.open(obter('ubuntu-x64.tar.gz')) as src:
                    required=LINUX.copy()
                    for m in src.getmembers():
                        name=Path(m.name).name
                        if name in LINUX or re.fullmatch('libggml-cpu-[a-z0-9]+[.]so',name):
                            payload=(nativo/'linux'/name).read_bytes() if name in ('libggml-base.so.1','libllama.so.1','libggml-rpc.so') else src.extractfile(m).read()
                            add('motor/'+name,payload,0o644 if name=='LICENSE' else 0o755)
                            required.discard(name)
                    if required:raise ValueError(required)
                with tarfile.open(obter('ubuntu-vulkan-x64.tar.gz')) as gpu:
                    add('motor/trio-vk.so',gpu.extractfile('llama-'+VERSAO+'/libggml-vulkan.so').read())
            entregar(output)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--pacotes',type=Path)
    parser.add_argument('--nativo',type=Path,required=True)
    parser.add_argument('--saida',type=Path,default=ROOT.parent)
    parser.add_argument('--alvo',choices=['linux','windows'],action='append')
    args=parser.parse_args()
    build(args.saida,args.pacotes,args.alvo or ['windows','linux'],args.nativo)
