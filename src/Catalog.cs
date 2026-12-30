using System;
using System.IO;
using System.Net;
using System.Threading;
using System.Security.Cryptography;

namespace Trio {
    sealed class Model {
        internal readonly string Name,FileName,Url,Hash;
        internal readonly long Size;
        Model(string size,string revision,long bytes,string hash) {
            bool small=size=="0.5"||size=="1.5";
            string model="Qwen2.5-"+size+"B-Instruct";
            Name=model+"  ·  "+(bytes<1000000000?"491 MB":(bytes/1e9).ToString("F2")+" GB");
            Size=bytes;Hash=hash;
            FileName=model+"-Q4_K_M.gguf";if(small)FileName=FileName.ToLowerInvariant();
            Url="https://huggingface.co/"+(small?"Qwen/":"bartowski/")+model+"-GGUF/resolve/"+revision+"/"+FileName+"?download=true";
        }
        public override string ToString(){return Name;}
        internal static readonly Model[] List={
            new Model("0.5","9217f5db79a29953eb74d5343926648285ec7e67",491400032,"74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"),
            new Model("1.5","91cad51170dc346986eccefdc2dd33a9da36ead9",1117320736,"6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
            new Model("7","8911e8a47f92bac19d6f5c64a2e2095bd2f7d031",4683074240,"65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423"),
            new Model("14","05244aa5d871c661c80082a15d3bce44714d068d",8988110976,"e47ad95dad6ff848b431053b375adb5d39321290ea2c638682577dafca87c008"),
            new Model("32","2116cbb385b8ce3a4d28cf3bf1cd2039a55821a6",19851336576,"2e5f6daea180dbc59f65a40641e94d3973b5dbaa32b3c0acf54647fa874e519e")
        };
        internal void Download(string path,Action<long> report,CancellationToken token) {
            if(File.Exists(path))throw new IOException("O arquivo já existe. Use Abrir GGUF ou escolha outro nome.");
            string partial=path+"."+Hash.Substring(0,12)+".parcial";
            if(File.Exists(partial)&&(File.GetAttributes(partial)&FileAttributes.ReparsePoint)!=0)throw new IOException("Destino parcial inválido.");
            string root=Path.GetPathRoot(path);
            if(!root.StartsWith(@"\\")){
                var drive=new DriveInfo(root);
                if(drive.DriveFormat=="FAT32"&&Size>UInt32.MaxValue)throw new IOException("Escolha um disco NTFS ou exFAT para arquivos acima de 4 GB.");
                long previous=File.Exists(partial)?new FileInfo(partial).Length:0;
                if(drive.AvailableFreeSpace<Size-previous+134217728)throw new IOException("Espaço insuficiente nesse disco. Escolha outro destino.");
            }
            using(var output=new FileStream(partial,FileMode.OpenOrCreate,FileAccess.ReadWrite,FileShare.None,131072)){
                if(output.Length>Size)throw new IOException("Arquivo parcial maior que o esperado.");
                output.Position=output.Length;
                var clock=System.Diagnostics.Stopwatch.StartNew();
                byte[] bytes=new byte[262144];
                while(output.Position<Size){
                    token.ThrowIfCancellationRequested();
                    long start=output.Position;
                    var r=WebRequest.CreateHttp(Url);
                    r.UserAgent="TrioIA/0.1";r.Timeout=60000;r.ReadWriteTimeout=90000;
                    r.AddRange(start,Math.Min(Size-1,start+134217727));
                    using(token.Register(()=>r.Abort()))
                    using(var response=(HttpWebResponse)r.GetResponse()){
                        if(response.ResponseUri.Scheme!="https")throw new IOException("O download exige HTTPS.");
                        string range=response.Headers["Content-Range"]??"";
                        if(response.StatusCode==HttpStatusCode.PartialContent) {
                            if(!range.StartsWith("bytes "+start+"-")||!range.EndsWith("/"+Size))throw new IOException("A origem não confirmou a posição do download.");
                        }else if(start!=0||response.StatusCode!=HttpStatusCode.OK)throw new IOException("Servidor sem suporte para retomar este download.");
                        using(var input=response.GetResponseStream()){
                            int n;
                            while((n=input.Read(bytes,0,bytes.Length))>0) {
                                token.ThrowIfCancellationRequested();
                                if(output.Position+n>Size)throw new IOException("Download maior do que o esperado.");
                                output.Write(bytes,0,n);
                                if(clock.ElapsedMilliseconds>250){report(output.Position);clock.Restart();}
                            }
                        }
                    }
                    if(output.Position==start)throw new IOException("Download interrompido. Repita com o mesmo destino.");
                }
                report(Size);output.Position=0;
                using(var sha=SHA256.Create()) {
                    int n;while((n=output.Read(bytes,0,bytes.Length))!=0){token.ThrowIfCancellationRequested();sha.TransformBlock(bytes,0,n,bytes,0);}
                    sha.TransformFinalBlock(new byte[0],0,0);
                    if(!String.Equals(Hash,BitConverter.ToString(sha.Hash).Replace("-",""),StringComparison.OrdinalIgnoreCase))
                        throw new IOException("SHA-256 divergente. Descarte o .parcial antes de tentar de novo.");
                }
            }
            token.ThrowIfCancellationRequested();
            File.Move(partial,path);
        }
    }
}
