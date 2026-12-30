using System;
using System.IO;
using System.IO.Compression;
using System.Collections.Concurrent;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;

namespace Trio {
    // O job encerra os processos do motor até se a janela for finalizada à força.
    sealed class Engine : IDisposable {
        [DllImport("kernel32.dll", SetLastError=true)] static extern IntPtr CreateJobObject(IntPtr attrs,string name);
        [DllImport("kernel32.dll", SetLastError=true)] static extern bool SetInformationJobObject(IntPtr h,int type,IntPtr info,int length);
        [DllImport("kernel32.dll", SetLastError=true)] static extern bool AssignProcessToJobObject(IntPtr h,IntPtr process);
        [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
        [DllImport("kernel32.dll")] static extern bool GlobalMemoryStatusEx([In,Out] long[] status);
        internal static int Ram {
            get{long[] mem=new long[8];mem[0]=64;return GlobalMemoryStatusEx(mem)?(int)(mem[2]>>20):0;}
        }
        internal static readonly string Folder=Path.Combine(Path.GetTempPath(),"TrioIA-"+Guid.NewGuid().ToString("N"));
        static readonly object extractGate=new object();
        static bool extracted;
        static void Extract(){
            lock(extractGate) {
                if(extracted)return;
                Directory.CreateDirectory(Folder);
                using(var stream=Assembly.GetExecutingAssembly().GetManifestResourceStream("motor.zip"))
                using(var zip=new ZipArchive(stream,ZipArchiveMode.Read)){
                    foreach(var item in zip.Entries){
                        if(item.Name.Length==0||item.Name!=item.FullName)throw new InvalidDataException();
                        using(var src=item.Open())using(var output=File.Create(Path.Combine(Folder,item.Name)))src.CopyTo(output);
                    }
                }
                extracted=true;
            }
        }
        internal static void Cleanup(){
            lock(extractGate){
                if(!Directory.Exists(Folder))return;
                for(int i=0;i<5;i++)try{Directory.Delete(Folder,true);return;}catch{Thread.Sleep(120);}
            }
        }
        IntPtr job;
        readonly Process process=new Process();
        readonly object gate=new object();
        bool stopped,started;
        internal int PID {get{return process.Id;}}
        internal bool Alive {get{lock(gate)return started&&!stopped&&!process.HasExited;}}
        internal string Error {
            get {
                lock(gate) {
                    if(!started||stopped||!process.HasExited)return "Motor interrompido.";
                    return "Motor encerrado (0x"+process.ExitCode.ToString("X8")+"). "+
                        (process.ExitCode==unchecked((int)0xC0000135)?"Instale o Visual C++ 2015–2022 x64 da Microsoft.":"Verifique RAM livre, rede e compatibilidade do GGUF.");
                }
            }
        }
        internal void Start(string name,string args,int threads,Action<string> log,string key) {
            if(stopped)throw new OperationCanceledException();
            Extract();
            lock(gate){
                if(stopped)throw new OperationCanceledException();
                try{
                    job=CreateJobObject(IntPtr.Zero,null);
                    if(job==IntPtr.Zero)throw new System.ComponentModel.Win32Exception();
                    IntPtr config=Marshal.AllocHGlobal(144);
                    try {
                        Marshal.Copy(new byte[144],0,config,144);
                        Marshal.WriteInt32(config,16,0x2000);
                        if(!SetInformationJobObject(job,9,config,144))throw new System.ComponentModel.Win32Exception();
                    }finally{Marshal.FreeHGlobal(config);}
                    var info=new ProcessStartInfo(Path.Combine(Folder,name+".exe"),args) {
                        WorkingDirectory=Folder,UseShellExecute=false,CreateNoWindow=true,RedirectStandardError=true,
                        RedirectStandardOutput=true,StandardErrorEncoding=Encoding.UTF8,StandardOutputEncoding=Encoding.UTF8
                    };
                    foreach(string k in new System.Collections.ArrayList(info.EnvironmentVariables.Keys))
                        if(k.StartsWith("LLAMA_")||k.StartsWith("GGML_"))info.EnvironmentVariables.Remove(k);
                    info.EnvironmentVariables["OMP_NUM_THREADS"]=threads.ToString();
                    if(key!=null)info.EnvironmentVariables["LLAMA_API_KEY"]=key;
                    process.StartInfo=info;
                    DataReceivedEventHandler handler=(s,e)=>{if(e.Data!=null)log(e.Data);};
                    process.OutputDataReceived+=handler;process.ErrorDataReceived+=handler;
                    started=process.Start();
                    if(!AssignProcessToJobObject(job,process.Handle))throw new System.ComponentModel.Win32Exception();
                    process.BeginErrorReadLine();process.BeginOutputReadLine();
                } catch{Dispose();throw;}
            }
        }
        public void Dispose(){
            lock(gate){
                if(stopped)return;stopped=true;
                if(job!=IntPtr.Zero){CloseHandle(job);job=IntPtr.Zero;}
                if(started)try{if(!process.HasExited)process.Kill();process.WaitForExit(1500);}catch{}
                process.Dispose();
            }
        }
    }

    sealed class Worker : IDisposable {
        readonly Engine rpc=new Engine();
        readonly int threads;
        readonly IPAddress ip;
        readonly string code;
        int port;
        volatile Link control;
        readonly ConcurrentDictionary<Link,bool> active=new ConcurrentDictionary<Link,bool>();
        internal volatile bool Ready, Closed;
        internal long Traffic;
        internal int PID {get{return rpc.PID;}}
        internal string Status="Conectando ao coordenador…";
        internal Worker(string invite,int count,bool test=false) {
            var parts=invite.Trim().Split(new[]{' ','\r','\n','\t'},2,StringSplitOptions.RemoveEmptyEntries);
            if(parts.Length!=2|| !IPAddress.TryParse(parts[0],out ip)||(!Lan.Private(ip)&&!(test&&ip.Equals(IPAddress.Loopback))))
                throw new IOException("Cole o convite inteiro, com o IPv4 privado seguido do código.");
            if(!test&&Array.IndexOf(Lan.Addresses(),ip.ToString())>=0)
                throw new IOException("Este convite aponta para o próprio PC. Use o IP do coordenador em outro computador.");
            code=Lan.Clean(parts[1].Trim());
            if(code.Length!=36)throw new IOException("Código incompleto. Inclua os nove grupos do convite.");
            threads=count;
        }
        internal void Work(){
            try {
                using(var c=Link.Dial(ip,code)){
                    control=c;if(Closed)return;
                    Status="Preparando o motor local…";
                    port=Lan.FreePort();
                    var listening=new ManualResetEventSlim();
                    rpc.Start("ggml-rpc-server","-H 127.0.0.1 -p "+port+" -t "+threads,threads,
                        l=>{if(l.Contains("transport")&&l.Contains("TCP"))listening.Set();},null);
                    for(int i=0;i<150&&!listening.Wait(100);i++)if(!rpc.Alive)throw new IOException(rpc.Error);
                    if(!listening.IsSet)throw new IOException("O motor local não iniciou a tempo.");
                    c.Send(Lan.Protocol+" "+code.Substring(20)+" "+Engine.Ram+" "+threads);
                    string reply=c.Read();
                    if(reply!="OK")throw new IOException(reply=="FULL"?"Sessão cheia ou IP já em uso.":"Convite inválido ou expirado.");
                    c.Tls.ReadTimeout=24000; Ready=true; Status="Conectado a "+ip+". Mantenha esta janela aberta.";
                    Lan.Run(delegate{
                        try{
                            while(!Closed){
                                if(!rpc.Alive){Status=rpc.Error;return;}
                                c.Send("RAM "+Engine.Ram);Thread.Sleep(3000);
                            }
                        }finally{c.Dispose();}
                    });
                    while(!Closed){
                        string s=c.Read();
                        if(s=="ALIVE")continue;
                        if(!s.StartsWith("OPEN ")||s.Length!=37)throw new IOException("Pedido de conexão inválido.");
                        Lan.Run(()=>Forward(s.Substring(5)));
                    }
                }
            } catch(Exception ex) {if(!Closed)Status=ex.Message;}
            finally{Dispose();}
        }
        void Forward(string id) {
            using(var link=Link.Dial(ip,code)){
                active.TryAdd(link,true);
                try {
                    if(Closed||!rpc.Alive)return;
                    using(var local=Lan.Connect(IPAddress.Loopback,port)){
                        link.Send("DATA "+id);
                        Lan.Relay(local,link,n=>Interlocked.Add(ref Traffic,n));
                    }
                }finally{bool v;active.TryRemove(link,out v);}
            }
        }
        public void Dispose(){
            Closed=true;Ready=false;
            var c=control;if(c!=null)c.Dispose();
            foreach(var d in active.Keys)d.Dispose();
            rpc.Dispose();
        }
    }
}
