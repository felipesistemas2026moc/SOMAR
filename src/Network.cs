using System;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Net.Security;
using System.Net.NetworkInformation;
using System.Security.Authentication;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Collections.Concurrent;

namespace Trio {
    // Só o coordenador escuta na LAN. Nunca publica RPC ou HTTP diretamente.
    static class Lan {
        internal const int Port = 49327;
        internal const string Protocol = "TRIO1-B13801";
        const string Alphabet = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";
        internal static void Run(ThreadStart work) {
            new Thread(new ThreadStart(delegate {try {work();} catch(Exception ex){System.Diagnostics.Trace.WriteLine(ex.Message);}})){IsBackground=true}.Start();
        }
        internal static int FreePort() {
            var listener=new TcpListener(IPAddress.Loopback,0);
            try {listener.Start();return ((IPEndPoint)listener.LocalEndpoint).Port;}
            finally {listener.Stop();}
        }
        internal static bool Private(IPAddress ip) {
            if(ip==null || ip.AddressFamily!=AddressFamily.InterNetwork) return false;
            var b=ip.GetAddressBytes();
            return b[0]==10 || (b[0]==172 && b[1]>=16 && b[1]<=31) || (b[0]==192 && b[1]==168);
        }
        internal static string[] Addresses() {
            return NetworkInterface.GetAllNetworkInterfaces().Where(n=>n.OperationalStatus==OperationalStatus.Up)
                .SelectMany(n=>n.GetIPProperties().UnicastAddresses).Where(u=>Private(u.Address))
                .Select(u=>u.Address.ToString()).Distinct().ToArray();
        }
        internal static byte[] Random(int n) {
            byte[] bytes=new byte[n]; using(var rng=RandomNumberGenerator.Create())rng.GetBytes(bytes);return bytes;
        }
        static string Encode(byte[] bytes,int length) {
            var s=new StringBuilder(); int acc=0,bits=0;
            foreach(byte b in bytes) {
                acc=(acc<<8)|b;bits+=8;
                while(bits>=5){bits-=5;s.Append(Alphabet[(acc>>bits)&31]);if(s.Length==length)return s.ToString();}
            }
            return s.ToString();
        }
        internal static string Pin(X509Certificate cert) {
            using(var h=SHA256.Create())return Encode(h.ComputeHash(cert.GetRawCertData()),20);
        }
        internal static string Secret(){return Encode(Random(10),16);}
        internal static string Clean(string s){return s.ToUpperInvariant().Replace(" ","").Replace("-","").Replace("\r","").Replace("\n","").Replace("\t","").Replace('O','0').Replace('I','1').Replace('L','1');}
        internal static string Format(string s){return String.Join("-",Enumerable.Range(0,s.Length/4).Select(i=>s.Substring(i*4,4)));}
        internal static bool Equal(string a,string b) {
            if(a==null||b==null||a.Length!=b.Length)return false;
            int diff=0;for(int i=0;i<a.Length;i++) diff |= a[i]^b[i];return diff==0;
        }
        internal static X509Certificate2 Certificate() {
            using(var rsa=new RSACng(2048)) {
                var req=new CertificateRequest("CN=TrioIA",rsa,HashAlgorithmName.SHA256,RSASignaturePadding.Pkcs1);
                req.CertificateExtensions.Add(new X509KeyUsageExtension(X509KeyUsageFlags.DigitalSignature|X509KeyUsageFlags.KeyEncipherment,true));
                using(var cert=req.CreateSelfSigned(DateTimeOffset.UtcNow.AddMinutes(-10),DateTimeOffset.UtcNow.AddDays(2))) {
                    string password=Secret();
                    return new X509Certificate2(cert.Export(X509ContentType.Pfx,password),password,X509KeyStorageFlags.UserKeySet);
                }
            }
        }
        internal static TcpClient Connect(IPAddress ip,int port) {
            var c=new TcpClient(AddressFamily.InterNetwork){NoDelay=true};
            try {
                var ar=c.BeginConnect(ip,port,null,null);
                using(var wait=ar.AsyncWaitHandle) {
                    if(!wait.WaitOne(6000))throw new IOException("Sem resposta. Confira o IP e a liberação da porta TCP 49327 no coordenador.");
                    c.EndConnect(ar);
                }
                return c;
            } catch {c.Close();throw;}
        }
        internal static void Relay(TcpClient local,Link wire,Action<int> count) {
            local.NoDelay=true; var stream=local.GetStream();
            wire.Tls.ReadTimeout=wire.Tls.WriteTimeout=Timeout.Infinite;
            Action<Stream,Stream> copy=(a,b)=>{
                try {
                    byte[] buffer=new byte[65536];int n;
                    while((n=a.Read(buffer,0,buffer.Length))>0){b.Write(buffer,0,n);count(n);}
                } finally {local.Close();wire.Dispose();}
            };
            Run(()=>copy(stream,wire.Tls)); copy(wire.Tls,stream);
        }
    }

    sealed class Link : IDisposable {
        internal readonly TcpClient Client;
        internal readonly SslStream Tls;
        internal readonly IPAddress IP;
        readonly object gate=new object();
        int closed;
        internal Link(TcpClient client,string pin) {
            Client=client;client.NoDelay=true;IP=((IPEndPoint)client.Client.RemoteEndPoint).Address;
            Tls=pin==null?new SslStream(client.GetStream(),false):new SslStream(client.GetStream(),false,
                (sender,cert,chain,errors)=>cert!=null && Lan.Equal(Lan.Pin(cert),pin));
            Tls.ReadTimeout=Tls.WriteTimeout=10000;
        }
        internal static Link Dial(IPAddress address,string code) {
            var link=new Link(Lan.Connect(address,Lan.Port),code.Substring(0,20));
            try {link.Tls.AuthenticateAsClient("TrioIA",null,SslProtocols.Tls12,false);return link;}
            catch{link.Dispose();throw new IOException("Falha na validação TLS. Copie o convite atual do coordenador.");}
        }
        internal void Send(string text) {
            byte[] data=Encoding.ASCII.GetBytes(text+"\n");
            lock(gate){Tls.Write(data,0,data.Length);}
        }
        internal string Read() {
            var line=new StringBuilder();
            for(int i=0;i<256;i++) {
                int c=Tls.ReadByte();
                if(c<0)throw new EndOfStreamException("Conexão encerrada. Confira a sessão e o convite.");
                if(c==10)return line.ToString();
                if(c<32||c>126) break;
                line.Append((char)c);
            }
            throw new InvalidDataException("Mensagem inválida.");
        }
        public void Dispose(){if(Interlocked.Exchange(ref closed,1)==0){Client.Close();Tls.Dispose();}}
    }

    sealed class Peer : IDisposable {
        internal readonly Link Control;
        internal readonly int Threads;
        internal volatile int Free;
        internal long Traffic;
        internal readonly int Port;
        readonly TcpListener proxy;
        readonly ConcurrentDictionary<string,TaskCompletionSource<Link>> pending=new ConcurrentDictionary<string,TaskCompletionSource<Link>>();
        readonly ConcurrentDictionary<Link,bool> active=new ConcurrentDictionary<Link,bool>();
        internal volatile bool Closed;
        internal Peer(Link c,int free,int threads) {
            Control=c;Free=free;Threads=threads;
            proxy=new TcpListener(IPAddress.Loopback,0);proxy.Start(4);Port=((IPEndPoint)proxy.LocalEndpoint).Port;
        }
        internal bool Take(string id, Link data) {
            TaskCompletionSource<Link> wait;
            if(!data.IP.Equals(Control.IP)||!pending.TryGetValue(id,out wait))return false;
            return wait.TrySetResult(data);
        }
        internal void Serve() {
            Control.Send("OK"); Control.Tls.ReadTimeout=25000;
            Lan.Run(delegate {
                try {while(!Closed){var local=proxy.AcceptTcpClient();Lan.Run(()=>Forward(local));}}
                finally {Dispose();}
            });
            while(!Closed) {
                var msg=Control.Read().Split(' ');
                if(msg.Length!=2 || msg[0]!="RAM")break;
                Free=Math.Max(0,Math.Min(4194304,Int32.Parse(msg[1])));
                Control.Send("ALIVE");
            }
        }
        void Forward(TcpClient local) {
            using(local) {
                string key=Lan.Secret()+Lan.Secret();
                var wait=new TaskCompletionSource<Link>();
                if(Closed||!pending.TryAdd(key,wait))return;
                try {
                    Control.Send("OPEN "+key);
                    if(!wait.Task.Wait(15000)){if(wait.TrySetCanceled())return;}
                    using(var data=wait.Task.Result) {
                        active.TryAdd(data,true);
                        try {if(!Closed)Lan.Relay(local,data,n=>Interlocked.Add(ref Traffic,n));}
                        finally {bool v;active.TryRemove(data,out v);}
                    }
                } finally {
                    TaskCompletionSource<Link> removed;
                    pending.TryRemove(key,out removed);
                    wait.TrySetCanceled();
                    if(wait.Task.Status==System.Threading.Tasks.TaskStatus.RanToCompletion)wait.Task.Result.Dispose();
                }
            }
        }
        public void Dispose() {
            Closed=true;
            proxy.Stop();Control.Dispose();
            foreach(var w in pending.Values)w.TrySetCanceled();
            foreach(var d in active.Keys)d.Dispose();
        }
    }

    sealed class Hub : IDisposable {
        readonly TcpListener listener;
        readonly X509Certificate2 cert;
        readonly string secret=Lan.Secret();
        readonly object gate=new object();
        readonly Peer[] peers=new Peer[2];
        readonly bool test;
        int negotiating;
        volatile bool closed;
        internal readonly string Invite;
        internal Peer[] Snapshot {get{lock(gate)return (Peer[])peers.Clone();}}
        internal Hub(IPAddress ip) {
            test=ip.Equals(IPAddress.Loopback);
            if(!Lan.Private(ip)&&!test)throw new IOException("Selecione o IP privado da rede de teste.");
            cert=Lan.Certificate();
            Invite=ip+" "+Lan.Format(Lan.Pin(cert)+secret);
            listener=new TcpListener(ip,Lan.Port);
            try {listener.Start(6);}catch{cert.Dispose();throw;}
            Lan.Run(delegate {
                while(!closed){
                    var client=listener.AcceptTcpClient();
                    var remote=((IPEndPoint)client.Client.RemoteEndPoint).Address;
                    if(!test && (!Lan.Private(remote)||remote.Equals(ip))) {client.Close();continue;}
                    if(Interlocked.Increment(ref negotiating)>8){Interlocked.Decrement(ref negotiating);client.Close();continue;}
                    Lan.Run(()=>Accept(client));
                }
            });
        }
        void Accept(TcpClient client) {
            Link link=null;Peer peer=null;bool owned=true, handshake=true;
            try {
                link=new Link(client,null);
                link.Tls.AuthenticateAsServer(cert,false,SslProtocols.Tls12,false);
                var msg=link.Read().Split(' ');
                if(msg.Length==2 && msg[0]=="DATA") {
                    foreach(var p in Snapshot)
                        if(p!=null && p.Take(msg[1],link)){owned=false;return;}
                    return;
                }
                if(msg.Length!=4 || msg[0]!=Lan.Protocol || !Lan.Equal(msg[1],secret)){link.Send("DENIED");return;}
                int ram=Int32.Parse(msg[2]),threads=Int32.Parse(msg[3]);
                if(ram<1||ram>4194304||threads<1||threads>1024)return;
                lock(gate) {
                    int i=Array.IndexOf(peers,null);
                    if(closed||i<0||(!test&&peers.Any(x=>x!=null&&x.Control.IP.Equals(link.IP)))){
                        link.Send("FULL");return;
                    }
                    peer=new Peer(link,ram,threads);peers[i]=peer;
                }
                Interlocked.Decrement(ref negotiating);handshake=false;
                peer.Serve();
            } finally {
                if(handshake)Interlocked.Decrement(ref negotiating);
                if(peer!=null) {
                    lock(gate){int i=Array.IndexOf(peers,peer);if(i>=0)peers[i]=null;}
                    peer.Dispose();
                }
                if(owned){if(link!=null)link.Dispose();else client.Close();}
            }
        }
        public void Dispose(){closed=true;listener.Stop();foreach(var p in Snapshot)if(p!=null)p.Dispose();cert.Dispose();}
    }
}
