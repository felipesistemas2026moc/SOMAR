using System;
using System.IO;
using System.Net;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Linq;
using System.Diagnostics;
using System.Collections.Generic;
using System.Web.Script.Serialization;
using Map=System.Collections.Generic.Dictionary<string,object>;

namespace Trio {
    sealed class Plan {
        internal readonly string Path;
        internal readonly int Blocks, Remote, Context, Threads;
        internal readonly int[] Count;
        internal readonly long Size;
        internal readonly bool Warning;
        static long Number(BinaryReader r,long limit){
            ulong x=r.ReadUInt64();if(x>(ulong)limit)throw new InvalidDataException("Metadados GGUF fora do limite.");return (long)x;
        }
        static void Skip(BinaryReader r,int type,long count){
            int[] widths={1,1,2,2,4,4,4,1,0,0,8,8,8};
            long n=0;
            if(type==8){for(long i=0;i<count;i++){n=Number(r,268435456);r.BaseStream.Seek(n,SeekOrigin.Current);}return;}
            if(type==9&&count==1){int item=r.ReadInt32();if(item==9)throw new InvalidDataException("Matriz GGUF inválida.");Skip(r,item,Number(r,4194304));return;}
            if(type<0||type>=widths.Length||type==9)throw new InvalidDataException("Tipo GGUF desconhecido.");
            r.BaseStream.Seek(widths[type]*count,SeekOrigin.Current);
        }
        internal static int Layers(string file){
            if(!file.EndsWith(".gguf",StringComparison.OrdinalIgnoreCase)||Regex.IsMatch(file,@"-\d{5}-of-\d{5}\.gguf$",RegexOptions.IgnoreCase))
                throw new InvalidDataException("Use um GGUF de texto em arquivo único.");
            using(var r=new BinaryReader(File.OpenRead(file))){
                if(r.ReadUInt32()!=0x46554747)throw new InvalidDataException("O arquivo selecionado não é GGUF.");
                int v=r.ReadInt32();if(v!=2&&v!=3)throw new InvalidDataException("Escolha GGUF v2 ou v3.");
                Number(r,10000000);long n=Number(r,200000);
                for(int i=0;i<n;i++){
                    string k=Encoding.UTF8.GetString(r.ReadBytes((int)Number(r,4096)));
                    int type=r.ReadInt32();
                    if(k.EndsWith(".block_count",StringComparison.Ordinal)&&type==4){
                        int b=r.ReadInt32();
                        if(b<3||b>4096)break;
                        return b;
                    }
                    Skip(r,type,1);
                }
                throw new InvalidDataException("Não encontrei a quantidade de blocos do modelo de texto.");
            }
        }
        internal Plan(string file,Peer[] nodes,int threads,int context,bool equal){
            if(nodes.Any(p=>p==null||p.Closed))throw new IOException("Conecte os dois auxiliares antes de carregar.");
            Path=System.IO.Path.GetFullPath(file);Size=new FileInfo(Path).Length;Blocks=Layers(Path);Threads=threads;Context=context;
            int[] free={Engine.Ram,nodes[0].Free,nodes[1].Free};
            double[] usable=free.Select(f=>(double)Math.Max(128,f-Math.Max(1024,f/5))).ToArray();
            double[] ratios=equal?new double[]{1,1,1}:usable;
            // O último estágio recebe também a projeção de saída. Sempre reservar um bloco por PC.
            int total=Blocks+1;
            int cpu=Math.Min(total-3,Math.Max(1,(int)Math.Round(total*ratios[0]/ratios.Sum())));
            Remote=total-cpu;
            int first=Math.Min(Remote-2,Math.Max(1,(int)Math.Round(Remote*ratios[1]/(ratios[1]+ratios[2]))));
            Count=new[]{cpu,first,Remote-first};
            Warning=Enumerable.Range(0,3).Any(i=>Size/1048576.0*Count[i]/total*1.12+256>usable[i] || free[i]<1200);
        }
        internal string Args(Peer[] nodes,int port) {
            // Evita que um arredondamento em ponto flutuante desloque a fronteira por uma camada.
            string split=(Count[1]*2-1)+","+(Count[2]*2+1);
            return "--host 127.0.0.1 --port "+port+" --rpc 127.0.0.1:"+nodes[0].Port+",127.0.0.1:"+nodes[1].Port+
                " -ngl "+Remote+" -ts "+split+" -sm layer -t "+Threads+" -tb "+Threads+" -c "+Context+
                " -np 1 -b 128 -ub 128 --fit off --offline --no-mmproj --no-ui --no-warmup --load-mode mmap -lv 5 --log-colors off -m \""+Path+"\"";
        }
    }

    sealed class Session : IDisposable {
        readonly Engine server=new Engine();
        readonly string key=Lan.Secret()+Lan.Secret();
        readonly int port=Lan.FreePort();
        readonly object gate=new object();
        readonly HashSet<int>[] layers={new HashSet<int>(),new HashSet<int>(),new HashSet<int>()};
        readonly long[] baseline;
        readonly Peer[] nodes;
        internal readonly Plan Plan;
        internal volatile bool Ready,Closed;
        volatile bool loaded;
        volatile string diagnostic="";
        internal int PID{get{return server.PID;}}
        internal long Bytes(int i){return Math.Max(0,Interlocked.Read(ref nodes[i].Traffic)-baseline[i]);}
        internal int[] Counts {get{lock(gate)return layers.Select(a=>a.Count).ToArray();}}
        internal bool Connected {get{return nodes.All(p=>!p.Closed);}}
        internal bool Alive {get{return !Closed&&Connected&&server.Alive;}}
        internal string Failure {get{return !Connected?"Um auxiliar saiu. Reconecte e carregue o modelo novamente.":server.Error+" "+diagnostic;}}
        internal Session(Plan plan,Peer[] peers) {
            Plan=plan;nodes=peers;baseline=nodes.Select(p=>Interlocked.Read(ref p.Traffic)).ToArray();
        }
        void Log(string line) {
            if(line.Contains("assigned to device")){
                var match=Regex.Match(line,@"layer\s+(\d+) assigned to device (CPU|RPC0|RPC1)\b");
                if(match.Success){
                    int i=Array.IndexOf(new[]{"CPU","RPC0","RPC1"},match.Groups[2].Value);
                    lock(gate)layers[i].Add(Int32.Parse(match.Groups[1].Value));
                }
            }
            if(line.Contains("server_run_i: model loaded"))loaded=true;
            if(!loaded&&line.Length<230&&(line.Contains("failed")||line.Contains("error")||line.Contains("cannot")))diagnostic=line;
        }
        internal void Load() {
            server.Start("llama-server",Plan.Args(nodes,port),Plan.Threads,Log,key);
            var timer=Stopwatch.StartNew();
            while(!loaded){
                if(Closed)throw new OperationCanceledException();
                if(!Alive)throw new IOException(Failure);
                if(timer.Elapsed.TotalMinutes>60)throw new TimeoutException("Carregamento excedeu uma hora.");
                Thread.Sleep(200);
            }
            for(int i=0;;i++){
                if(!Alive)throw new IOException(Failure);
                try {using(var response=Request("/health",null).GetResponse())break;}
                catch(WebException){if(i>=30)throw;Thread.Sleep(200);}
            }
            if(!Counts.SequenceEqual(Plan.Count)||Bytes(0)<1024||Bytes(1)<1024)
                throw new IOException("Não foi possível confirmar a divisão nos três PCs. Camadas detectadas: "+String.Join(" / ",Counts)+".");
            Ready=true;
        }
        HttpWebRequest Request(string url,string body){
            var r=(HttpWebRequest)WebRequest.Create("http://127.0.0.1:"+port+url);
            r.Proxy=null;r.AllowAutoRedirect=false;r.KeepAlive=false;r.Timeout=body==null?3000:600000;r.ReadWriteTimeout=r.Timeout;
            r.Headers["Authorization"]="Bearer "+key;
            if(body!=null){
                r.Method="POST";r.ContentType="application/json";
                var payload=Encoding.UTF8.GetBytes(body);r.ContentLength=payload.Length;
                using(var stream=r.GetRequestStream())stream.Write(payload,0,payload.Length);
            }
            return r;
        }
        internal string Ask(string question, int limit, Action<string> delta, CancellationToken token) {
            if(!Ready||!Alive)throw new IOException(Failure);
            var json=new JavaScriptSerializer();
            var r=Request("/v1/chat/completions",json.Serialize(new {
                messages=new[]{new {role="user",content=question}}, max_tokens=limit, temperature=0.1, stream=true,
                stream_options=new {include_usage=true}
            }));
            var timer=Stopwatch.StartNew();
            string info="";bool done=false,cut=false;
            try{
                using(token.Register(()=>r.Abort()))
                using(var response=r.GetResponse())
                using(var reader=new StreamReader(response.GetResponseStream(),Encoding.UTF8)) {
                    string line;
                    while((line=reader.ReadLine())!=null) {
                        token.ThrowIfCancellationRequested();
                        if(!line.StartsWith("data: "))continue;
                        if(line.Substring(6).Trim()=="[DONE]"){done=true;break;}
                        var item=json.Deserialize<Map>(line.Substring(6));
                        object value;
                        if(item.TryGetValue("error",out value))throw new IOException("O motor recusou a solicitação. Reduza o texto.");
                        if(item.TryGetValue("choices",out value)){
                            foreach(Map choice in (System.Collections.IEnumerable)value){
                                object v;
                                if(choice.TryGetValue("finish_reason",out v)&&v as string=="length")cut=true;
                                if(!choice.TryGetValue("delta",out v)||v==null)continue;
                                var part=(Map)v;
                                if(part.TryGetValue("content",out v)&&v is string)delta((string)v);
                            }
                        }
                        if(item.TryGetValue("timings",out value)&&value is Map) {
                            var timing=(Map)value;
                            if(timing.ContainsKey("predicted_n")&&timing.ContainsKey("predicted_per_second"))
                                info=String.Format("{0} tokens  ·  {1:F1} tokens/s",timing["predicted_n"],Convert.ToDouble(timing["predicted_per_second"]));
                        }
                    }
                }
            }catch(WebException e) {
                if(e.Response!=null)e.Response.Dispose();
                if(!Alive)throw new IOException(Failure);
                throw new IOException("Falha na geração. Confira o contexto e tente uma pergunta mais curta. "+e.Message);
            }
            if(!done)throw new IOException("A transmissão terminou antes da resposta completa.");
            return (info.Length==0?"Concluído":info)+"  ·  "+timer.Elapsed.TotalSeconds.ToString("F1")+" s"+(cut?"  ·  limite de tokens":"");
        }
        public void Dispose(){Closed=true;Ready=false;server.Dispose();}
    }
}
