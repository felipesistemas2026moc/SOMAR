using System;
using System.Diagnostics;
using System.Threading;
using System.Linq;
using System.Net;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;

namespace Trio {
    class Check {
        static void Assert(bool b,string name){if(!b)throw new Exception(name);Console.WriteLine("OK  "+name);}
        static void Wait(Func<bool> condition,int seconds,string name){
            var t=Stopwatch.StartNew();while(!condition()&&t.Elapsed.TotalSeconds<seconds)Thread.Sleep(100);
            Assert(condition(),name);
        }
        static void Snapshot(App app,int width,int height,string name) {
            var surface=(FrameworkElement)app.Win.Content;
            surface.Measure(new Size(width,height));surface.Arrange(new Rect(0,0,width,height));surface.UpdateLayout();
            var image=new RenderTargetBitmap(width,height,96,96,PixelFormats.Pbgra32);
            image.Render(surface);
            var dir=Environment.GetEnvironmentVariable("TRIO_TEST_RENDER");
            if(!String.IsNullOrEmpty(dir)){
                var encoder=new PngBitmapEncoder();
                encoder.Frames.Add(BitmapFrame.Create(image));
                using(var file=System.IO.File.Create(System.IO.Path.Combine(dir,name+".png")))encoder.Save(file);
            }
        }
        static void Pump(Func<bool> ready,string title){
            var t=Stopwatch.StartNew();
            while(!ready()&&t.Elapsed.TotalSeconds<90){
                Dispatcher.CurrentDispatcher.Invoke(DispatcherPriority.Background,new Action(()=>{}));
                Thread.Sleep(30);
            }
            Assert(ready(),title);
        }
        static void Ui(Hub hub,string model){
            using(var app=new App()){
                var aux=app.Get<RadioButton>("AuxRole");
                Snapshot(app,1080,755,"main");
                aux.IsChecked=true;
                Assert(app.Get<Grid>("AuxPanel").IsVisible||app.Get<Grid>("AuxPanel").Visibility==Visibility.Visible,"alternar função");
                Snapshot(app,1024,650,"auxiliar");
                app.Get<RadioButton>("MainRole").IsChecked=true;
                app.hub=hub;
                app.Get<TextBox>("Invite").Text=hub.Invite;
                app.Get<TextBlock>("Hint").Text="Compartilhe o convite somente com os dois auxiliares de confiança. O código expira ao encerrar a sessão.";
                app.SelectModel(model);
                try{
                    Assert(app.Get<Button>("Load").IsEnabled,"carregar habilitado");
                    app.Load();
                    Pump(()=>app.Get<Button>("Send").IsEnabled||app.Get<Button>("Load").Content.ToString().StartsWith("Carregar"),"carregamento pela interface");
                    Assert(app.Get<Button>("Send").IsEnabled,"enviar habilitado "+app.Get<TextBlock>("Progress").Text);
                    app.Send();
                    Pump(()=>app.Get<Button>("Send").Content.ToString()=="Enviar","resposta pela interface");
                    Assert(app.Get<TextBlock>("Stats").Text.Contains("tokens/s")&&app.Get<TextBlock>("Stats").Text.Contains("Auxiliar 2"),"estatísticas pela interface");
                    app.Refresh();
                    Snapshot(app,1080,755,"ativo");
                    Snapshot(app,960,590,"compacto");
                    app.Send();app.Send();
                    Pump(()=>app.Get<Button>("Send").Content.ToString()=="Enviar","encerrar geração");
                    app.Load();
                    Assert(!app.Get<Button>("Send").IsEnabled,"descarregar");
                }finally{app.hub=null;}
            }
        }
        [STAThread]
        public static int Main(string[] args){
            try {
                if(Environment.GetEnvironmentVariable("TRIO_TEST_DOWNLOAD")=="1"){
                    ServicePointManager.SecurityProtocol=SecurityProtocolType.Tls12;
                    var m=Model.List[0];
                    var path=System.IO.Path.Combine(System.IO.Path.GetDirectoryName(typeof(Check).Assembly.Location),"prova.gguf");
                    var temp=path+"."+m.Hash.Substring(0,12)+".parcial";
                    System.IO.File.Copy(args[0],temp);
                    using(var file=System.IO.File.OpenWrite(temp))file.SetLength(m.Size-1048576);
                    m.Download(path,n=>Console.WriteLine(n),CancellationToken.None);
                    Assert(new System.IO.FileInfo(path).Length==m.Size,"retomada HTTPS e SHA-256 do modelo");
                }
                if(Environment.GetEnvironmentVariable("TRIO_TEST_FULL")=="1"){
                    ServicePointManager.SecurityProtocol=SecurityProtocolType.Tls12;
                    var m=Model.List[1];
                    int last=-1;
                    m.Download(args[0],n=>{int done=(int)(n*10/m.Size);if(done!=last){Console.WriteLine("HTTPS "+n);last=done;}},CancellationToken.None);
                    Assert(new System.IO.FileInfo(args[0]).Length==m.Size,"download e hash 1,5B");
                }
                var wpf=new Application();
                SynchronizationContext.SetSynchronizationContext(new DispatcherSynchronizationContext(Dispatcher.CurrentDispatcher));
                Assert(Engine.Ram>0,"RAM "+Engine.Ram+" MiB");
                Assert(!Lan.Private(IPAddress.Any)&&!Lan.Private(IPAddress.Parse("100.1.2.3"))&&Lan.Private(IPAddress.Parse("172.16.0.2")),"filtro de rede");
                bool refused=false;
                try{using(var invalid=new Worker("8.8.8.8 ABC",1)){} }catch(System.IO.IOException){refused=true;}
                Assert(refused,"recusa de convite com IP público");
                var testFolder=System.IO.Path.GetDirectoryName(typeof(Check).Assembly.Location);
                string invalidPath=System.IO.Path.Combine(testFolder,"invalido.gguf");
                System.IO.File.WriteAllText(invalidPath,"XXXX");
                bool blocked=false;
                try{Plan.Layers(invalidPath);}catch(System.IO.InvalidDataException){blocked=true;}
                Assert(blocked,"GGUF inválido recusado");
                var headers=Environment.GetEnvironmentVariable("TRIO_TEST_HEADERS");
                if(!String.IsNullOrEmpty(headers)){
                    int[] sizes={7,14,32}, expected={28,48,64};
                    for(int n=0;n<3;n++)
                        Assert(Plan.Layers(System.IO.Path.Combine(headers,"header"+sizes[n]+".gguf"))==expected[n],"metadados reais "+sizes[n]+"B");
                }
                using(var hub=new Hub(IPAddress.Loopback)){
                    string code=hub.Invite;
                    using(var invalid=new Worker(code.Substring(0,10)+(code[10]=='X'?"Y":"X")+code.Substring(11),1,true)){
                        invalid.Work();Assert(invalid.Closed&&invalid.Status.Contains("TLS"),"impressão TLS divergente");
                    }
                    using(var invalid=new Worker(code.Substring(0,code.Length-1)+(code.EndsWith("X")?"Y":"X"),1,true)){
                        invalid.Work();Console.WriteLine(invalid.Status);Assert(invalid.Closed&&invalid.Status.Contains("inválido"),"segredo divergente");
                    }
                    using(var a=new Worker(code,2,true))
                    using(var b=new Worker(code,2,true)){
                        Lan.Run(a.Work);Lan.Run(b.Work);
                        Wait(()=>(a.Ready&&b.Ready)||a.Closed||b.Closed,25,"resposta dos auxiliares");
                        Console.WriteLine(a.Status+" "+b.Status);
                        Assert(a.Ready&&b.Ready,"dois auxiliares autenticados");
                        var peers=hub.Snapshot;
                        Console.WriteLine("PIDs "+a.PID+" "+b.PID+" portas "+peers[0].Port+" "+peers[1].Port);
                        using(var c=new Worker(code,1,true)){c.Work();Assert(c.Status.Contains("cheia"),"limite de dois auxiliares");}
                        if(args.Length>0&&!String.IsNullOrWhiteSpace(args[0])){
                            var plan=new Plan(args[0],peers,2,2048,true);
                            Console.WriteLine("Plano "+String.Join(",",plan.Count));
                            using(var run=new Session(plan,peers)){
                                run.Load();
                                Assert(run.Counts.SequenceEqual(plan.Count),"camadas "+String.Join("/",run.Counts));
                                Console.WriteLine("Coordenador PID "+run.PID+" bytes "+run.Bytes(0)+" "+run.Bytes(1));
                                long t0=run.Bytes(0),t1=run.Bytes(1);
                                string text="";
                                var stats=run.Ask("Qual é a capital do Brasil? Responda em português.",40,s=>{text+=s;Console.Write(s);},CancellationToken.None);
                                Console.WriteLine("\n"+stats);
                                Assert(text.Trim().Length>0,"geração real");
                                Assert(run.Bytes(0)>t0&&run.Bytes(1)>t1,"tráfego de inferência nos dois túneis "+(run.Bytes(0)-t0)+" / "+(run.Bytes(1)-t1));
                                Assert(stats.Contains("tokens/s"),"medição de velocidade");
                                string second="";
                                run.Ask("Responda com um número. Quanto é 2 + 2?",20,s=>second+=s,CancellationToken.None);
                                Assert(second.Length>0,"segunda consulta");
                            }
                            Ui(hub,args[0]);
                            using(var reload=new Session(new Plan(args[0],peers,2,1024,false),peers)){
                                reload.Load();Assert(reload.Ready,"recarga com distribuição automática");
                                a.Dispose();
                                Wait(()=>!reload.Connected,8,"perda de nó com modelo carregado");
                            }
                        }
                        a.Dispose();
                        Wait(()=>hub.Snapshot.Count(p=>p!=null)==1,10,"desconexão detectada");
                        using(var replacement=new Worker(code,2,true)){
                            Lan.Run(replacement.Work);
                            Wait(()=>replacement.Ready&&hub.Snapshot.All(p=>p!=null),15,"reconexão de auxiliar");
                            if(args.Length>0&&!String.IsNullOrWhiteSpace(args[0])){
                                var refreshed=hub.Snapshot;
                                using(var last=new Session(new Plan(args[0],refreshed,2,1024,true),refreshed)){
                                    last.Load();string reply="";
                                    last.Ask("Diga oi.",12,s=>reply+=s,CancellationToken.None);
                                    Assert(reply.Length>0&&last.Connected,"inferência após reconexão");
                                }
                            }
                        }
                    }
                }
                return 0;
            }catch(Exception e){Console.WriteLine(e);return 1;}
            finally{Engine.Cleanup();}
        }
    }
}
