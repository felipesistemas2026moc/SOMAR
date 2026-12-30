using System;
using System.IO;
using System.Net;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Threading;
using Microsoft.Win32;

[assembly: AssemblyTitle("Trio IA")]
[assembly: AssemblyProduct("Trio IA")]
[assembly: AssemblyVersion("0.1.0.0")]
namespace Trio {
    sealed class Card {
        internal readonly Border Element;
        readonly TextBlock title=new TextBlock{FontWeight=FontWeights.SemiBold,FontSize=15};
        readonly TextBlock memory=new TextBlock{FontSize=13,Margin=new Thickness(0,5,0,0)};
        readonly TextBlock work=new TextBlock{FontSize=13,Margin=new Thickness(0,3,0,0)};
        readonly System.Windows.Shapes.Ellipse led=new System.Windows.Shapes.Ellipse{Width=10,Height=10,Margin=new Thickness(0,0,8,0)};
        internal Card(Window window,int pos) {
            Element=new Border{Style=(Style)window.FindResource("Panel"),Padding=new Thickness(16,12,16,13),Margin=new Thickness(pos==0?0:5,0,pos==2?0:5,0)};
            var body=new StackPanel();
            var row=new StackPanel{Orientation=Orientation.Horizontal};
            row.Children.Add(led);row.Children.Add(title);body.Children.Add(row);
            body.Children.Add(memory);body.Children.Add(work);Element.Child=body;
        }
        static readonly Brush active=new SolidColorBrush(Color.FromRgb(9,123,106)),gray=new SolidColorBrush(Color.FromRgb(83,105,126)),idle=new SolidColorBrush(Color.FromRgb(177,193,207));
        internal void Show(string name,int free,int threads,string state,bool ready) {
            title.Text=name;led.Fill=free>=0?active:idle;
            memory.Text=free<0?"Sem conexão":String.Format("{0:F1} GiB livres   ·   {1} threads de CPU",free/1024.0,threads);
            memory.Foreground=gray;work.Foreground=ready?active:gray;
            work.Text=state;
        }
    }

    sealed class App : IDisposable {
        internal readonly Window Win;
        readonly Card[] cards=new Card[3];
        readonly DispatcherTimer timer=new DispatcherTimer{Interval=TimeSpan.FromMilliseconds(600)};
        internal Hub hub;
        Worker worker;
        Session session;
        CancellationTokenSource download,ask;
        internal string model;
        bool starting,closing;
        internal T Get<T>(string name) where T:FrameworkElement {return (T)Win.FindName(name);}
        Button Btn(string n){return Get<Button>(n);}
        TextBlock Txt(string n){return Get<TextBlock>(n);}
        TextBox Box(string n){return Get<TextBox>(n);}
        ComboBox Combo(string n){return Get<ComboBox>(n);}
        int Threads {get{return (int)Combo("Threads").SelectedItem;}}
        ProgressBar Bar {get{return Get<ProgressBar>("Bar");}}
        void Progress(string message){Txt("Progress").Text=message;Txt("Progress").ToolTip=message;}
        void Alert(string message){MessageBox.Show(Win,message,"Trio IA",MessageBoxButton.OK,MessageBoxImage.Information);}
        void Copy(string name){try{Clipboard.SetText(Box(name).Text);}catch{Alert("Selecione o texto e copie com Ctrl+C.");}}
        internal App() {
            using(var stream=Assembly.GetExecutingAssembly().GetManifestResourceStream("Main.xaml"))Win=(Window)XamlReader.Load(stream);
            var area=SystemParameters.WorkArea;
            Win.Width=Math.Min(Win.Width,area.Width);
            Win.Height=Math.Min(Win.Height,area.Height);
            Win.MinWidth=Math.Min(area.Width,890);Win.MinHeight=Math.Min(area.Height,565);
            Get<ScrollViewer>("Viewport").SizeChanged+=(s,e)=>{
                double scale=Math.Min(1,Math.Min((e.NewSize.Width-20)/968,Math.Max(.86,(e.NewSize.Height-8)/748)));
                if(scale<=0)return;
                Get<Grid>("Page").LayoutTransform=new ScaleTransform(scale,scale);
                Box("Answer").MaxHeight=Math.Max(132,e.NewSize.Height/scale-596);
            };
            for(int i=0;i<3;i++){
                cards[i]=new Card(Win,i);
                Get<System.Windows.Controls.Primitives.UniformGrid>("Machines").Children.Add(cards[i].Element);
            }
            string[] addresses=Lan.Addresses();
            Combo("Ip").ItemsSource=addresses;
            Combo("Ip").SelectedIndex=0;
            Combo("Threads").ItemsSource=Enumerable.Range(1,Environment.ProcessorCount);
            Combo("Threads").SelectedItem=Math.Max(1,Environment.ProcessorCount/2);
            Combo("Presets").ItemsSource=Model.List;Combo("Presets").SelectedIndex=0;
            Combo("Context").ItemsSource=new[]{512,1024,2048,4096,8192};Combo("Context").SelectedIndex=2;
            Btn("Copy").Click+=(s,e)=>Copy("Invite");
            Btn("CopyAnswer").Click+=(s,e)=>Copy("Answer");
            Btn("Help").Click+=(s,e)=>Help();
            Btn("StartHub").Click+=(s,e)=>StartHub();
            Btn("Join").Click+=(s,e)=>Join();
            Btn("Browse").Click+=(s,e)=>Browse();
            Btn("Download").Click+=(s,e)=>Download();
            Btn("Load").Click+=(s,e)=>Load();
            Btn("Send").Click+=(s,e)=>Send();
            Box("Prompt").KeyDown+=(s,e)=>{if(e.Key==Key.Enter&&Keyboard.Modifiers==ModifierKeys.Control&&Btn("Send").IsEnabled){e.Handled=true;Send();}};
            Get<RadioButton>("MainRole").Checked+=(s,e)=>Role();
            Get<RadioButton>("AuxRole").Checked+=(s,e)=>Role();
            Win.Closed+=(s,e)=>Dispose();
            timer.Tick+=(s,e)=>Refresh();timer.Start();Refresh();
        }
        void Role(){
            bool main=Get<RadioButton>("MainRole").IsChecked==true;
            Get<Grid>("MainPanel").Visibility=main?Visibility.Visible:Visibility.Collapsed;
            Get<Grid>("AuxPanel").Visibility=main?Visibility.Collapsed:Visibility.Visible;
            Refresh();
        }
        void Help(){
            Alert("1. No PC com espaço para o modelo, selecione o IP da rede de teste e clique em Criar sessão. Copie o convite de forma privada.\n\n"+
                "2. Nos outros dois PCs, abra Trio IA, marque Auxiliar, cole o convite e conecte. Deixe as janelas abertas. Se a rede bloquear a conexão, confira a entrada TCP 49327 apenas no coordenador, limitada aos IPs dos dois auxiliares.\n\n"+
                "3. No coordenador, baixe um modelo ou abra um GGUF confiável em arquivo único. Comece pelo de 491 MB. Carregue nos três PCs. Confira as camadas e envie uma pergunta.\n\n"+
                "Use uma LAN isolada e computadores confiáveis. RPC experimental. Quem tem o convite pode entrar na sessão. Não envie dados sensíveis. Não exponha a porta à internet. Feche para sair.\n\n"+
                "Motor llama.cpp b13801 (MIT). Licenças incluídas no executável. O motor pode exigir o Visual C++ Redistributable x64 da Microsoft.");
        }
        static string Volume(long bytes){return bytes<1048576?String.Format("{0:F0} KiB",bytes/1024.0):bytes<1073741824?String.Format("{0:F1} MiB",bytes/1048576.0):String.Format("{0:F2} GiB",bytes/1073741824.0);}
        internal void Refresh(){
            if(closing)return;
            if(worker!=null&&worker.Closed){
                Txt("WorkerState").Text=worker.Status;
                Txt("WorkerData").Text="Confira o convite e a entrada TCP 49327 do coordenador antes de reconectar.";worker=null;
            }
            if(worker!=null) {
                Txt("WorkerState").Text=worker.Status;Txt("WorkerData").Text=worker.Ready?"Dados transferidos  ·  "+Volume(Interlocked.Read(ref worker.Traffic))+"   •   TLS 1.2":"Autenticando a sessão…";
            }
            if(session!=null&&(!session.Connected||(session.Ready&&!session.Alive))){
                string why=session.Failure;
                StopModel();Progress(why);
            }
            bool current=hub!=null,busy=starting||worker!=null||current||download!=null;
            bool locked=session!=null||download!=null;
            Get<RadioButton>("MainRole").IsEnabled=Get<RadioButton>("AuxRole").IsEnabled=!busy;
            Combo("Threads").IsEnabled=worker==null&&session==null;
            Btn("Join").Content=worker==null?"Conectar ao coordenador":"Desconectar";
            Box("JoinCode").IsEnabled=worker==null;
            int free=Engine.Ram;
            Txt("LocalInfo").Text=Environment.MachineName+"   /   "+(free/1024.0).ToString("F1")+" GiB de RAM livre";
            Combo("Ip").IsEnabled=!current&&!starting;
            Btn("StartHub").Content=current?"Encerrar sessão":(starting?"Criando…":"Criar sessão");
            Btn("StartHub").IsEnabled=!starting&&Combo("Ip").SelectedIndex>=0;
            Btn("Copy").IsEnabled=current;
            if(!current&&!starting){
                Box("Invite").Text="O convite aparecerá aqui";
                Txt("Hint").Text=Combo("Ip").SelectedIndex<0?"Nenhum IPv4 privado encontrado. Conecte o PC à rede de teste e reabra o programa.":"Escolha o IP desta rede. Nos outros PCs, abra o mesmo programa e selecione Auxiliar.";
            }
            var peers=current?hub.Snapshot:new Peer[2];
            int count=peers.Count(p=>p!=null&&!p.Closed);
            Txt("Total").Text=current?(1+count)+" de 3 PCs   ·   "+((free+peers.Sum(p=>p==null?0:p.Free))/1024.0).ToString("F1")+" GiB livres":"Sessão inativa";
            int[] counts=session==null?new int[3]:session.Counts;
            for(int i=0;i<3;i++) {
                var peer=i==0?null:peers[i-1];
                string name=i==0?"Coordenador   ·   este PC":"Auxiliar "+i+(peer==null?"":"   ·   "+peer.Control.IP);
                string state=i==0?(current?"Sessão aberta":"CPU local"):peer==null?"Aguardando auxiliar":"Conectado por TLS";
                if(session!=null)state=(counts[i]==0?"Preparando…":counts[i]+" etapas")+(i==0?"  ·  CPU":"  ·  "+Volume(session.Bytes(i-1))+" via TLS");
                cards[i].Show(name,i==0?free:peer==null?-1:peer.Free,i==0?Threads:peer==null?0:peer.Threads,state,counts[i]>0);
            }
            Btn("Browse").IsEnabled=Combo("Presets").IsEnabled=Combo("Split").IsEnabled=Combo("Context").IsEnabled=!locked;
            Btn("Download").IsEnabled=session==null;
            Btn("Download").Content=download==null?"Baixar":"Pausar";
            Btn("Load").IsEnabled=session!=null||(model!=null&&count==2&&download==null);
            Btn("Load").Content=session==null?"Carregar nos três PCs":session.Ready?"Descarregar modelo":"Cancelar carregamento";
            Btn("Send").IsEnabled=session!=null&&session.Ready;
            Btn("Send").Content=ask==null?"Enviar":"Parar";
            Btn("CopyAnswer").IsEnabled=Box("Answer").Text.Length>0&&session!=null&&session.Ready;
            if(session!=null&&!session.Ready)Progress("Transferidos "+Volume(session.Bytes(0)+session.Bytes(1))+" aos auxiliares. Aguarde a confirmação das camadas.");
        }
        async void StartHub() {
            if(hub!=null) {
                StopModel();hub.Dispose();hub=null;Refresh();return;
            }
            try {
                var address=IPAddress.Parse((string)Combo("Ip").SelectedItem);
                if(!Lan.Private(address))throw new IOException("Selecione o endereço privado da rede.");
                starting=true;Refresh();
                var created=await Task.Run(()=>new Hub(address));
                if(closing){created.Dispose();return;}
                hub=created;
                Box("Invite").Text=hub.Invite;
                Txt("Hint").Text="Compartilhe o convite somente com os dois auxiliares de confiança. O código expira ao encerrar a sessão.";
            }catch(Exception e){Alert("Falha ao abrir a sessão. "+e.Message);}
            finally{starting=false;Refresh();}
        }
        void Join(){
            if(worker!=null){
                worker.Dispose();worker=null;
                Txt("WorkerState").Text="Desconectado";
                Txt("WorkerData").Text="O motor local foi encerrado.";
            }else try {
                worker=new Worker(Box("JoinCode").Text,Threads);
                Lan.Run(worker.Work);
            }catch(Exception e){Alert(e.Message);}
            Refresh();
        }
        internal void SelectModel(string path){
            int blocks=Plan.Layers(path);
            model=path;
            Txt("File").Text=Path.GetFileName(path);
            Txt("File").ToolTip=path;
            Bar.Value=0;
            Progress(Volume(new FileInfo(path).Length)+"  ·  "+blocks+" blocos + saída. Conecte os três PCs e carregue o modelo.");
            Refresh();
        }
        void Browse(){
            var open=new OpenFileDialog{Title="Escolha um modelo de texto de origem confiável",Filter="Modelo GGUF (*.gguf)|*.gguf"};
            if(open.ShowDialog(Win)==true)try{SelectModel(open.FileName);}catch(Exception e){Alert(e.Message);}
        }
        async void Download(){
            if(download!=null){download.Cancel();return;}
            var item=(Model)Combo("Presets").SelectedItem;
            var save=new SaveFileDialog{FileName=item.FileName,Filter="Modelo GGUF (*.gguf)|*.gguf",Title="Escolha um disco com espaço livre • "+item.Name,OverwritePrompt=false};
            if(save.ShowDialog(Win)!=true)return;
            string path=save.FileName;
            if(File.Exists(path)){Alert("Esse arquivo já existe. Use Abrir GGUF ou escolha outro nome.");return;}
            var cts=new CancellationTokenSource();download=cts;
            Progress("Conectando ao Hugging Face…");Bar.Value=0;Refresh();
            try {
                await Task.Run(()=>item.Download(path,n=>Win.Dispatcher.BeginInvoke(new Action(delegate{
                    if(download!=cts||closing)return;
                    Bar.Value=100.0*n/item.Size;
                    Progress(n==item.Size?"Verificando SHA-256…":String.Format("Baixando  ·  {0:F1}%  ·  {1} de {2}",Bar.Value,Volume(n),Volume(item.Size)));
                })),cts.Token));
                if(!closing)SelectModel(path);
            }catch(Exception e){if(!closing)Progress(cts.IsCancellationRequested?"Download pausado. Escolha o mesmo destino para retomar.":e.Message);}
            finally{download=null;cts.Dispose();Refresh();}
        }
        internal async void Load(){
            if(session!=null){StopModel();Refresh();return;}
            Session current=null;
            try {
                var peers=hub.Snapshot;
                var plan=new Plan(model,peers,Threads,(int)Combo("Context").SelectedItem,Combo("Split").SelectedIndex==1);
                if(plan.Warning&&MessageBox.Show(Win,"A estimativa excede a folga de RAM em pelo menos um PC. Pode haver lentidão ou falta de memória. Tente um modelo menor ou reduza o contexto.\n\nDeseja tentar mesmo assim?",
                    "Pouca RAM disponível",MessageBoxButton.YesNo,MessageBoxImage.Warning,MessageBoxResult.No)!=MessageBoxResult.Yes)return;
                current=new Session(plan,peers);session=current;
                Bar.IsIndeterminate=true;Bar.Value=0;
                Box("Answer").Text="Carregando o modelo…";
                Txt("Stats").Text="A divisão inclui a projeção de saída do modelo.";
                Refresh();await Task.Run(()=>current.Load());
                if(current!=session)return;
                Bar.IsIndeterminate=false;Bar.Value=100;
                Box("Answer").Text="Modelo pronto. Envie uma pergunta para testar os três PCs.";
                Progress("Divisão confirmada  ·  "+String.Join(" / ",current.Counts)+" etapas, incluindo a saída.");
                Refresh();
            }catch(Exception e) {if(current==session&&!closing){StopModel();Progress(e.Message);Refresh();}}
        }
        void StopModel(){
            if(session==null)return;
            if(ask!=null){ask.Cancel();ask=null;}
            var old=session;session=null;old.Dispose();
            Bar.IsIndeterminate=false;Bar.Value=0;
            Progress("Modelo descarregado. Você pode escolher outro GGUF.");
            Box("Answer").Text="Aguardando o carregamento do modelo.";
            Txt("Stats").Text="Cada pergunta inicia uma consulta independente.";
        }
        internal async void Send(){
            if(ask!=null){ask.Cancel();return;}
            string question=Box("Prompt").Text.Trim();
            if(question.Length==0||session==null||!session.Ready)return;
            var current=session;var token=new CancellationTokenSource();ask=token;
            long a=current.Bytes(0),b=current.Bytes(1);
            Box("Answer").Clear();Txt("Stats").Text="Gerando resposta…";
            Refresh();
            try{
                string result=await Task.Run(()=>current.Ask(question,256,piece=>Win.Dispatcher.Invoke(new Action(delegate{
                    if(ask==token&&!closing){Box("Answer").AppendText(piece);Box("Answer").ScrollToEnd();}
                })),token.Token));
                if(ask==token){
                    long first=current.Bytes(0)-a,second=current.Bytes(1)-b;
                    Txt("Stats").Text=result+"\nTráfego desta consulta   ·   Auxiliar 1  "+Volume(first)+"   ·   Auxiliar 2  "+Volume(second);
                    if(first==0||second==0)Txt("Stats").Text+="  •  Confira a participação.";
                }
            }catch(Exception ex){if(ask==token&&!closing)Txt("Stats").Text=token.IsCancellationRequested?"Geração interrompida.":ex.Message;}
            finally{if(ask==token)ask=null;token.Dispose();Refresh();}
        }
        public void Dispose(){
            if(closing)return;
            closing=true;timer.Stop();
            if(download!=null)download.Cancel();
            StopModel();
            if(hub!=null)hub.Dispose();if(worker!=null)worker.Dispose();
        }
        [STAThread]
        public static void Main(){
            try{
                ServicePointManager.SecurityProtocol=SecurityProtocolType.Tls12;
                var wpf=new Application();
                using(var app=new App())wpf.Run(app.Win);
            }catch(Exception ex){MessageBox.Show(ex.GetBaseException().Message,"Trio IA",MessageBoxButton.OK,MessageBoxImage.Error);}
            finally{Engine.Cleanup();}
        }
    }
}
