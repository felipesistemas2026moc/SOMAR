# SOMAR 0.9 para Windows e Linux x86-64

Este computador pode coordenar ou auxiliar uma sessão com outros PCs Linux e Windows. Use a versão 0.9 em todos. Para testar sozinho, abra **Modelo** diretamente.

## Novidades da versão 0.9

No Windows abra `SOMAR.exe`. No Linux extraia o pacote, confira `libgomp1` e rode `./SOMAR`. O painel é local. Não compartilhe o endereço completo, os perfis nem os convites. A pasta de modelos e as opções TRIO_* foram mantidas. Não misture versões do motor por estágios.

- **Solo** seleciona a CPU deste PC. **Hybrid** combina a CPU e as GPUs Vulkan detectadas aqui. **Cluster** seleciona as CPUs dos participantes conectados. Personalize a seleção por dispositivo. **Adaptive** prepara o laboratório para comparar dispositivos e fases. Revise o modelo, a memória e o limite de ensaios e clique em Iniciar otimização. Aplicar o vencedor é opcional.
- **Engine** aceita até 32 vetores por bloco. Com `"adaptar":true`, divide o resto em larguras menores. O controle mantém blocos inteiros de até oito e sobras unitárias. `"grupos":"projecoes"` mede gate, up e down por dimensão e tipo GGUF de cada estágio. O padrão reusa medições entre camadas compatíveis. Acrescente `"por_camada":true` ao estágio para medir cada camada separadamente ou `"camadas":{"0":{"down":[16,16]}}` para fixar a projeção indicada na camada zero com bloco 32. Uma configuração manual não se estende às sobras. A primeira montagem de uma largura adicional pode entrar no tempo medido.
- Use `"verificar":true` no plano para comparar com uma segunda execução de controle e devolver o controle se os tokens mudarem. É o padrão dos planos criados pelo painel e do 32B adaptativo. O modo `--comparar` registra divergências e perdas superiores a 5% em pelo menos duas rodadas e na maioria delas, para evitar a estratégia em consultas posteriores. Uma nova comparação pode reabilitá-la. O custo de verificação é separado da taxa.
- **Core** aceita `"Politica":"sustentavel"` em planos de fila. Ordena réplicas pelo custo móvel por token e repõe trabalho quando uma vaga é liberada. Com sensor, reduz a concorrência próximo ao limite ou após uma pausa e recupera uma vaga após três amostras frias. Sem sensor, a proteção térmica do SOMAR fica indisponível. `SOMAR_TERMICO=76,58` define os limiares no auxiliar Linux. Não altera o sistema ou o firmware.
- O histórico é local em `~/.somar`, ou no diretório definido em `SOMAR_HOME`. Contém chaves derivadas das configurações e métricas. Desative em cada participante com `SOMAR_HISTORY=0`. Nos planos de estágios, `"historico":false` desliga o histórico de todos os trechos. As projeções valem 14 dias. As decisões de evitar planos, as vagas e as perdas do laboratório valem 7 dias. Para reiniciar o aprendizado, com o programa fechado, mova a pasta de histórico para outro local.

## Fluxo de inferência 0.9

Em **Laboratório → Motor por estágios** ou `SOMAR fluxo`, o SOMAR executa um grafo de inferência próprio com os módulos de CPU GGML b13801. As camadas de atenção, o cache KV e a geração gulosa participam do teste. Cada estágio pode usar grupos diferentes nas três projeções da FFN. A partição ocorre depois da atenção. As saídas são reunidas na ordem original antes da soma residual. Durante a geração, é possível agrupar o próximo token de perguntas independentes. Um token que depende da resposta anterior ainda precisa esperar.

O fluxo é opcional. A aba **Consultas** continua usando llama-server e o RPC da versão anterior. O novo motor requer Python 3.11 ou posterior em cada participante, sem exigir NumPy. Há suporte aos GGUF exatos do catálogo Qwen2.5 Instruct 0,5B Q4_K_M, 14B Q4_K_M e 32B IQ2_XXS. Outros arquivos são recusados antes de montar o grafo. O caminho normal continua disponível para outras arquiteturas e GPUs.

1. Escolha o GGUF em **Modelo**, descarregue qualquer modelo em uso e abra o novo painel em **Laboratório**.
2. Selecione a arquitetura e crie um plano local ou abra o exemplo de três PCs. Edite o JSON antes de executar. O exemplo não configura a rede nem instala componentes.
3. Use **Comparar estratégias** para repetir as mesmas perguntas sintéticas, alternar a ordem e verificar todos os IDs de saída contra o controle em série com FFN inteira. Em seguida, escreva uma pergunta por linha e use **Responder por estágios**. Cada chamada carrega e libera os trechos. A carga inicial e a calibração são mostradas separadamente.
4. No terminal, salve o JSON como `plano.json`. Rode `./SOMAR fluxo --plano plano.json --comparar --repeticoes 3` ou `./SOMAR fluxo --plano plano.json --consultar`. No Windows, use `.\SOMAR.exe`. Em consultas, `--serie` desliga a sobreposição e `--inteiro` desliga a divisão das projeções FFN.

Exemplo com auxiliar Linux via SSH, auxiliar Windows via WinRM e saída local no Windows. Substitua os nomes e caminhos pelos do ambiente. Cada participante precisa de uma cópia do mesmo GGUF e do SOMAR 0.9. O primeiro trecho recebe tokens, os intermediários recebem ativações FP32 e o último emite tokens. O coordenador encaminha as ativações e mantém a ordem das respostas.

```json
{
  "arquitetura": "05", "consultas": 16, "bloco": 32, "adaptar": true, "verificar": true, "tokens": 8, "amostras": 9,
  "estagios": [
    {"ssh":"auxiliar-linux", "programa":"/home/usuario/SOMAR-Linux/SOMAR", "modelo":"/home/usuario/TrioIA/Modelos/qwen2.5-0.5b-instruct-q4_k_m.gguf", "fim":6, "threads":2, "grupos":"projecoes"},
    {"winrm":"servidor-exemplo", "programa":"C:\\TrioIA\\SOMAR.exe", "modelo":"C:\\TrioIA\\Modelos\\qwen2.5-0.5b-instruct-q4_k_m.gguf", "fim":16, "threads":3, "grupos":"projecoes"},
    {"modelo":"C:\\TrioIA\\Modelos\\qwen2.5-0.5b-instruct-q4_k_m.gguf", "fim":24, "threads":6, "grupos":"projecoes"}
  ]
}
```

- **Cortes.** `fim` é exclusivo. O primeiro estágio começa em zero. Use fins crescentes até 24, 48 ou 64 para os códigos `05`, `14` ou `32`. Cada trecho carrega seus pesos. O primeiro inclui a tabela de entrada e o último inclui a saída. O plano aceita vários processos locais, que não equivalem a computadores físicos adicionais. `cpus` é uma lista opcional de IDs lógicos do sistema operacional, por exemplo `[0,1]`. No Windows o recurso usa o primeiro grupo de processadores.
- **Grupos até 8 vetores.** `auto` calibra a primeira FFN do trecho com vetores sintéticos. Compara a partição de menor custo estimado com o lote inteiro em novas amostras e verifica o erro numérico. Também aceita `inteiro` ou uma lista como `[4,4]` que some o tamanho de `bloco`. Um ganho isolado pode desaparecer no modelo completo. Se os tokens divergirem ou o ganho não se repetir, prefira o controle. O painel não treina os pesos do modelo nem altera permanentemente a configuração.
- **Escala experimental.** De 1 a 32 vetores por bloco e de 1 a 32 perguntas por rodada. O fluxo usa 64 posições KV F32 privadas por pergunta, incluindo entrada formatada e contexto de saída. Comece com poucas vagas em modelos grandes. Vagas adicionais consomem RAM. Os grupos de entrada e os lotes independentes podem ocupar etapas simultaneamente. Uma só pergunta não permite antecipar tokens dependentes.
- **Acesso.** A conexão SSH requer alias, chave de host já verificada e caminhos absolutos sem espaços. O WinRM é opcional, com coordenador Windows, PowerShell Remoting previamente autorizado e o SOMAR disponível no destino. Por padrão usa a sessão atual. O campo opcional `usuario` pede credenciais na janela nativa do Windows. Não coloque senhas no JSON. O SOMAR não altera firewall, políticas nem lista de confiança. Use somente participantes e planos confiáveis.
- **Temperatura.** Os agentes Linux iniciados pelo executável usam o monitor térmico da 0.7. Os tempos incluem eventuais pausas. O terminal registra o pico e as pausas ao final. A execução direta do script Python não substitui o monitor do executável. O monitor não mede a temperatura do Windows.

## Novidades da 0.7

- **Laboratório.** Para uma pergunta por vez, selecione o objetivo de menor tempo estimado e informe entrada e saída em tokens. A projeção multiplica a espera mediana até a primeira emissão pela razão entre entrada prevista e medida, depois soma o tempo dos demais tokens à taxa medida. É uma aproximação sem cache, fila ou carga inicial. Confira o resultado com sua tarefa real.
- **Confirmação.** O painel reserva duas execuções para repetir o candidato e a referência em ordem invertida se houver troca. Mantém a referência se a vantagem desaparecer. Escolha limite zero ou pelo menos quatro. O laboratório só escolhe automaticamente candidatos com a precisão de cache inicial. A taxa sozinha não avalia a qualidade do texto.
- **Modelo.** Comece em F16. A opção K F16 com V Q8 economiza parte da memória de contexto e requer Flash Attention. A leitura integral usa `--load-mode none`, pode elevar o uso de RAM e não impede paginação. O painel compara também microlotes de entrada e threads próximas à quantidade de núcleos selecionados.
- **Fila.** A abertura e a conferência das réplicas ocorrem em paralelo. O padrão `"Politica":"dinamica"` segue a ordem de entrada. Use `"Politica":"longas"` para priorizar o maior teto de saída e desempatar pelo tamanho da pergunta em bytes. Com `"Politica":"adaptativa"`, o SOMAR mede uma onda concorrente de oito tokens sintéticos por vaga antes das consultas. Envia as tarefas mais longas às réplicas com latência mediana até 15% acima da mínima. As demais puxam as mais curtas. A calibração é adicional e aparece separada. A fila continua dinâmica, sem reservar cotas fixas. O campo opcional `"Limites":[4,8,16]` no plano dá um teto a cada uma de três consultas, respeitando Tokens. O teste usa os comprimentos exatos. A saída preserva a ordem inicial. Mediana e p95 incluem a espera no lote. Por PC, são opcionais SemEspera, Residente e PrefixoMiB.
- **Linux.** Com sensor k10temp Tctl ou coretemp Package id, o SOMAR amostra a cada 250 ms e suspende somente os próprios servidores de inferência e RPC ao alcançar 82 °C. Retoma em 66 °C ou menos. Após 90 s suspenso ou perda de leitura durante a pausa, encerra aquele motor. Variável opcional `TRIO_TERMICO=82,66` no processo local de cada PC. Zero desativa. O painel e a fila mostram pico e pausas acumulados da sessão com motor monitorado. A última leitura pode ser de um motor já encerrado. Sem sensor compatível ou no Windows, não há pausa automática. Não cobre os protótipos Python ou as sondas de memória. É uma precaução experimental, sujeita a atrasos e interrupções de rede.
- **Protótipos.** `SOMAR ffn --local --modelo CAMINHO --threads 2 --otimizar-lotes 8 --amostras 15` calibra tamanhos de 1 a 8, escolhe uma partição pelo custo total e a compara com o lote inteiro em ordem alternada. Um único bloco FFN denso Qwen2.5, entradas sintéticas, erro relativo máximo padrão de 0,01 perante vetores individuais. Não modifica o modelo de conversa. `SOMAR telemetria --help` abre o preditor offline, que requer Python e NumPy. No Linux, use `./SOMAR`.
- **Histórico opcional.** No fim do laboratório use **Exportar medições de CPU em JSONL**. O arquivo inclui tempos por repetição, threads, IDs lógicos e instante. Somente CPU local, uma consulta, sem pausa térmica e com a mesma precisão, carga e lotes iniciais. Guarde em uma pasta privada por CPU, GGUF, versão e carga. Para treinar, repita ao menos quatro configurações em duas rodadas. O preditor pressupõe que o segundo irmão SMT do núcleo i seja i + número de núcleos físicos. A última rodada fica para validação. Exemplo no Linux com quatro núcleos físicos, substituindo os nomes dos arquivos.

```bash
./SOMAR telemetria --pasta ~/TrioIA/Laboratorio/meu-lote --lote meu-lote --host L --fisicos 4 --metrica tt rodada1.jsonl rodada2.jsonl
./SOMAR telemetria --pasta ~/TrioIA/Laboratorio/meu-lote --lote meu-lote --host L --fisicos 4 --metrica g
./SOMAR telemetria --pasta ~/TrioIA/Laboratorio/meu-lote --lote meu-lote --host L --fisicos 4 --estimar 256 32
```

No Windows use `SOMAR.exe`, `--host W`, sua contagem física e caminhos locais. O preditor offline não troca o plano automaticamente.

## Como escolher a estratégia em 0.7

- Para modelos que precisam somar RAM, mantenha o coordenador e os auxiliares do painel. A saída local costuma reduzir o tráfego, mas compare as duas posições. Em **Modelo → CPU por fase e cache de consultas**, experimente separar as threads de entrada das de geração. O controle de entrada atua no llama-server do coordenador. O servidor RPC mantém um único número de threads por processo.
- Para muitas perguntas independentes, se o mesmo modelo couber inteiro em cada computador, experimente **fila** no terminal. Cada PC conserva uma cópia e o próximo trabalho vai para uma vaga livre. Para duas consultas em uma única cópia do 0,5B, consulte o protótipo de dois estágios no README do projeto.
- Em **Laboratório**, compare a taxa do lote, a velocidade de geração por consulta, a espera mediana pelo primeiro texto, o percentil 95 dessa espera ou a taxa por GiB estimado ou thread de CPU. A taxa do lote inclui entrada e geração. A espera começa no envio ao motor. Com menos de 20 amostras, o p95 pelo posto superior é o máximo observado. Para a taxa por thread, o denominador soma os limites dos dispositivos com etapas em CPU e considera a maior contagem entre entrada e geração na CPU do coordenador. Um plano só com GPUs fica sem nota nesse objetivo. Threads e RAM estimada são indicadores de uso de recursos. O programa não mede watts.
- Para comparar o tamanho dos lotes, escolha o máximo de consultas simultâneas em **Modelo**. No laboratório, habilite o teste de quantidades intermediárias. Ele repete as mesmas perguntas em fila e em potências de dois abaixo do limite, além do plano inicial. Use um limite de testes que dê espaço a essas configurações.
- A sonda opcional mede leitura e escrita em 64 MiB, mais o custo de percorrer um ciclo aleatório com acessos dependentes em cinco tamanhos de 16 KiB a 64 MiB. As latências incluem caches, tradução de endereços, escalonamento e custo do laço. Os resultados são indicadores do gerenciador. Para escolher um plano use também inferência real.
- A busca bayesiana começa com zero propostas. Se ativada, a regressão linear estima o logaritmo da nota relativa e explora configurações incertas. A rede neural opcional tem uma camada oculta com oito neurônios. Ela aprende na RAM com as medições da rodada. Após cinco amostras, cada previsão é avaliada antes de aprender o resultado. Com pelo menos três erros observados e erro médio inferior ao da regressão, a rede ajuda a ordenar as próximas propostas. Apenas medições completas podem vencer. Os pesos da rede de controle são descartados ao fim da busca. Não há treinamento do modelo de linguagem.
- Para uma consulta, experimente a redução da soma dos tempos na divisão adaptativa. Ela mantém pelo menos uma etapa por dispositivo e os orçamentos de RAM. A estimativa não considera o custo de recarregar o modelo. O laboratório compara também o mesmo corte sem as barreiras de medição. A leitura das métricas de entrada e geração vem dos eventos finais do servidor.
- O cache extra de prefixos usa MiB por instância. Um valor positivo entra no orçamento. Zero conserva a política anterior. O cache de respostas é opcional e armazena até 32 respostas completas de até 256 KiB por instância. Exige semente explícita e temperatura zero. Inclui texto, sistema e parâmetros na chave. Uma resposta reaproveitada soma zero tokens gerados. Descarregar elimina o cache da instância. O laboratório desativa o reuso de respostas e prefixos.
- A compressão adaptativa usa a velocidade útil informada em Mb/s. Cada direção estima se a economia no transporte compensa o tempo para comprimir. Quando o custo é maior, passa sete blocos semelhantes sem recomprimir e então reavalia. Não há perda de bits. Zero mantém a política anterior.
- No auxiliar, conservar o cache RPC entre sessões exige marcar a opção própria. Os tensores grandes permanecem no diretório de cache do usuário em `TrioIA/b13801/rpc`, mesmo após desconectar. Use só entre participantes de confiança. Não há expiração automática. Monitore o espaço e só descarte o cache com o auxiliar encerrado. Com a opção de permanência desmarcada, o cache temporário continua sendo removido ao sair normalmente.

## Fila de réplicas em CPUs

Use `SOMAR.exe fila plano.json` no Windows ou `./SOMAR fila plano.json` no Linux. Crie o plano com os caminhos reais de cada máquina. O primeiro exemplo usa o cliente local e um Linux com alias SSH já configurado. Os dados abaixo são fictícios.

```json
{
  "PCs": [
    {"Arquivo": "C:\\Modelos\\qwen.gguf", "Slots": 4, "Threads": 6, "Contexto": 512},
    {"SSH": "pc-lab", "Programa": "/opt/somar/SOMAR", "Arquivo": "/dados/qwen.gguf", "Slots": 4, "Threads": 4, "Contexto": 512}
  ],
  "Geracao": {"Tokens": 48, "Temperatura": 0, "TopP": 1, "Seed": 42},
  "Perguntas": ["Qual é a capital do Brasil?", "Qual é a capital da França?"]
}
```

Omitir `SSH` executa localmente. Use no máximo uma entrada local e um alias por computador. Todos os participantes precisam de um GGUF único e idêntico que caiba no orçamento individual. A fila confere SHA-256 antes de distribuir texto. A inicialização mede essa leitura e a carga separadamente. O caminho remoto do programa precisa ser absoluto e sem espaços. O caminho do GGUF vai pelo canal JSON e pode conter espaços. A conexão requer chave e identidade do host já validadas no OpenSSH. Somente o coordenador precisa do cliente SSH. O auxiliar precisa do servidor SSH e da distribuição do SOMAR IA. Não são criados serviços permanentes.

Os campos opcionais de cada CPU são `ThreadsEntrada`, `FixarCPU`, `SMT` e `Cores` (índices físicos a partir de zero). A fila abre tantos trabalhos simultâneos por máquina quanto indicado em `Slots`, distribui a primeira leva em rodízio e reutiliza as vagas que terminam antes. Os resultados são apresentados na ordem das perguntas. Uma falha encerra o lote com erro. Use participantes confiáveis, pois eles recebem o texto.

Para medir, substitua os campos `Geracao` e `Perguntas` por `"Teste": {"Consultas": 16, "Tokens": 32, "Repeticoes": 5}`. Use o mesmo lote com cada PC isolado e com todos juntos. O ensaio faz aquecimento, usa perguntas sintéticas, semente 42, temperatura zero e quantidade fixa de tokens, e exclui a carga do cronômetro.

## Protótipos opcionais e MCP

O painel e a fila funcionam sem Python. Para os ensaios abaixo, use Python 3.11 ou posterior de 64 bits acessível por `python` no Windows e `python3` no Linux. Os scripts acompanham a distribuição e dependem do motor b13801. O comando seleciona o módulo local de CPU detectado. Para o outro computador, use `--modulo-linux` com o nome que o laboratório mostrar. O padrão remoto é `haswell`, usado nos dois PCs do experimento. Não force um módulo incompatível com a CPU.

### Duas perguntas em estágios

Cada PC precisa do mesmo arquivo Qwen2.5 Instruct 0,5B Q4_K_M do catálogo, verificado por SHA-256. Os dois leem o arquivo para a verificação. Cada um carrega apenas os tensores de seu trecho para a inferência. O protótipo executa as 24 camadas, com dois contextos independentes de 64 posições no total por pergunta, incluindo molde e geração. A seleção de tokens é gulosa e o cache KV é F32. O uso se limita a esse GGUF. O modo do painel permanece separado.

Exemplo em PowerShell com servidor Linux acessível pelo alias SSH fictício `pc-lab`. Substitua os caminhos e use apenas servidores já autenticados e participantes confiáveis.

```powershell
.\SOMAR.exe estagios --modelo C:\Modelos\q05.gguf --threads 6 --ssh pc-lab --script /opt/SOMAR-Linux/pipeline_qwen.py --remoto /opt/SOMAR-Linux/motor --gguf-remoto /dados/q05.gguf --linux 4 --corte 13 --bloco 8 --repeticoes 7
```

O Linux calcula as primeiras 13 camadas e o Windows as 11 finais e a saída. O teste alterna a ordem dos modos em série e sobreposto. Verifica todos os 64 tokens de duas respostas contra sequências independentes do llama-server com o mesmo microlote. A referência ignora o fim antecipado para completar 32 tokens por pergunta. Para conversar, acrescente `--consultar` e escreva duas perguntas curtas. Nesse caso respeita o fim de cada resposta. Para comparar localmente no Windows, use `.\SOMAR.exe estagios --modelo C:\Modelos\q05.gguf --threads 6 --bloco 8`. No Linux, use `./SOMAR estagios --modelo /dados/q05.gguf --threads 4 --bloco 8`.

### Matrizes quantizadas

```sh
./SOMAR ffn --local --modelo /dados/q32.gguf --threads 4 --lotes --amostras 15
```

O comando mede uma única rede interna de um bloco Qwen2.5 denso com vetores sintéticos, comparando a execução individual e em lotes. Para dividir a mesma operação entre as duas CPUs e medir o erro relativo, use no cliente Windows o caminho do GGUF que está no Linux.

```powershell
.\SOMAR.exe ffn --ssh pc-lab --script /opt/SOMAR-Linux/laboratorio_ffn.py --remoto /opt/SOMAR-Linux/motor --modelo /dados/q32.gguf --threads 6 --linux 4 --camada 0 --fracao 0.5 --amostras 31 --comparar-cliente
```

A fatia é alinhada a grupos de 256 elementos. O servidor envia os pesos necessários uma vez, fora da medição. `--comparar-cliente` também transfere os pesos da operação completa para medir o controle local. As ativações em FP16 e Q8 introduzem erro e só estão disponíveis nesta experiência. A opção `--estagios` testa duas FFN consecutivas sem atenção ou conexão residual. Nenhum dos testes FFN produz texto ou confirma a qualidade de um modelo inteiro.

### Consultar medições com MCP

O comando `SOMAR.exe mcp` ou `./SOMAR mcp` inicia um servidor local por stdio. Requer o SDK Python `mcp` (testado com 1.21.2). No processo iniciado pelo cliente MCP, forneça a variável de ambiente `TRIO_PAINEL` com a URL local completa da sessão aberta, incluindo o fragmento secreto. Use um cliente local de confiança, sem gravar a URL em repositórios ou argumentos. Atualize a variável se o painel reiniciar. As ferramentas `recursos_trio` e `desempenho_trio` retornam somente campos de recursos e medições. Não devolvem convites, caminhos, perguntas ou respostas. O MCP não inicia inferência, não administra máquinas e não transporta tensores.

## Experimentos disponíveis desde 0.5

Em **Modelo**, abra **Rede, consultas e modelo de rascunho**. A compressão sem perda inclui um filtro vetorial SSE2 e exige auxiliares compatíveis. Duas instâncias dividem as threads e a fila, reservando espaço para duas cópias. Experimente primeiro o lote contínuo com uma cópia. Para especulação, indique um segundo GGUF compatível. A CPU do coordenador propõe tokens e o modelo principal verifica. Não combine o rascunho com n-gramas.

No **Laboratório**, escolha as comparações, incluindo reorganização de pesos da CPU no modo econômico. Confira velocidade, espera pelo primeiro texto, tráfego, aceitação das propostas e memória. Use o mesmo modelo, quantidade de consultas e limite de tokens para comparar com a CPU local. A divisão adaptativa estima o custo fixo da conexão com base no tempo de ida e volta. As medições de tráfego são anteriores ao TLS.

## Modelos grandes e teste automático

Em **Modelo**, selecione **Capacidade**, comece com uma consulta, contexto 512 ou 1024, cache F16 e **Modo econômico**. Se a CPU deste PC for a coordenadora e a última camada estiver em outro PC, experimente **Calcular a saída na CPU do coordenador**. A operação usa mais uma posição RPC local e conserva a etapa de saída na contagem da CPU. Verifique o tamanho da etapa final na previsão.

**Laboratório → Simular capacidade** consulta 8 MiB do modelo escolhido no Hugging Face. Usa a RAM disponível e as GPUs selecionadas ou uma lista de valores hipotéticos de RAM livre em GiB, por exemplo `12 10 10`. A simulação exige menos dados do que o download completo e não executa o modelo. A opção IQ2_XXS de 32B economiza memória com risco de perda de qualidade.

**Iniciar otimização** exige o caminho do GGUF real e o modelo descarregado. Compara medições depois do aquecimento. Durante a procura, os pesos podem ser retransmitidos. Para testar somente o plano informado, use o limite de uma configuração. Na opção de aplicar ao terminar, as etapas ficam fixas em modo manual. Para voltar ao rebalanceamento por lote, descarregue e selecione Adaptativa.

O cache de disco é opcional por auxiliar. Ative no painel ou inclua `"CacheDisco": true` no JSON do agente. O motor grava os tensores elegíveis em uma pasta temporária própria, limpa ao desconectar normalmente. Pode ignorar o cache se faltar espaço.

## Túnel SSH opcional para dois PCs

Use uma conta autorizada que permita encaminhamento. No coordenador escolha **Túnel SSH · 1 auxiliar** em Máquinas e crie a sessão. No auxiliar, abra o túnel apontando para a conta e o endereço do coordenador. Confira a identidade do servidor com o administrador.

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:49327:127.0.0.1:49327 usuario@coordenador
```

Mantenha o comando aberto e cole no auxiliar o convite iniciado por `TUNEL`. Cada ponta escuta na sua própria interface local. O SOMAR IA continua verificando o convite e o certificado. Encerre a sessão e use Ctrl+C no terminal do túnel. Essa opção aceita um auxiliar. Para três ou mais máquinas, use LAN ou VPN privada com IPs distintos.

### Coordenador sem área de trabalho

No Linux, dentro da pasta do aplicativo, execute `TRIO_SEM_NAVEGADOR=1 ./SOMAR`. Mantenha a sessão aberta. Anote a porta dinâmica do painel mostrada no terminal. No computador de controle, abra outro encaminhamento SSH e substitua nas duas posições o número 54321 pela porta que o programa informou.

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:54321:127.0.0.1:54321 usuario@coordenador
```

Abra o endereço completo do painel no navegador do computador de controle, incluindo o trecho após `#`. Se também for o auxiliar, abra o SOMAR IA local em outra aba e cole nele só o convite. Esse segundo encaminhamento serve para o painel e pode coexistir com o da porta 49327. Feche ambos após clicar em Sair nos painéis. Mantenha o endereço e o convite privados.

## Abrir o painel

Em um terminal, como usuário normal, faça a extração em uma pasta nova, com permissão de execução, e mantenha a subpasta `motor` junto de `TrioIA`.

```sh
tar -xzf SOMAR-Linux-x64.tar.gz
cd SOMAR-Linux
./SOMAR
```

Mantenha o terminal aberto. Se o navegador não abrir, cole nele o endereço completo exibido no terminal. Esse endereço dá controle do programa neste PC e deve ficar privado. Compartilhe com os auxiliares somente o convite da sessão.

O ambiente de referência é Ubuntu 24.04 x86-64. O pacote usa glibc, libstdc++, OpenSSL 3, libgomp e o comando `taskset` de util-linux. Confira eventuais dependências com `ldd motor/libllama-server-impl.so` e `ldd motor/libggml-rpc.so`. No Ubuntu 24.04, os pacotes correspondentes incluem `libstdc++6 libssl3t64 libgomp1 util-linux ca-certificates`. Para usar a GPU, também é necessário um driver Vulkan adequado e o carregador `libvulkan1`. Para executar na CPU, a GPU é dispensável.

Se faltar apenas a biblioteca `libgomp.so.1` no Ubuntu x86-64, é possível extrair o pacote oficial na pasta do aplicativo sem instalar no sistema. A partir de `SOMAR-Linux`, com os índices do APT disponíveis, use uma pasta temporária nova. Confira a origem e a versão do pacote. Se o arquivo já existir na pasta motor, preserve-o.

```sh
destino="$PWD/motor/libgomp.so.1"
tmp=$(mktemp -d) &&
(cd "$tmp" && apt-get download libgomp1 && dpkg-deb -x libgomp1_*.deb libs && cp -nL libs/usr/lib/x86_64-linux-gnu/libgomp.so.1 "$destino")
```

Após conferir a extração, descarte somente o diretório temporário criado nesse passo. A alternativa para o administrador é manter `libgomp1` instalado pelo gerenciador de pacotes do Ubuntu.

## Teste com três PCs

1. No PC que guardará o modelo, escolha **Coordenador**, selecione o IPv4 da rede interna e clique em **Criar sessão**. Copie o convite.
2. Nos outros PCs, abra **Auxiliar**. Cole o convite completo e escolha os núcleos, o limite de threads de cálculo e as GPUs que deseja permitir. Conecte. O auxiliar entra em espera.
3. Em **Máquinas** no coordenador, escolha **Usar CPU em todos** ou **Usar CPUs e GPUs**. Em **Personalizar**, marque os dispositivos desejados de um mesmo PC. A opção **Reserva** autoriza um recurso apenas se um auxiliar ativo sair. **Só coordenar** transfere todas as etapas distribuíveis, mantendo o processamento de controle e entrada. Use **Ajustar** para escolher núcleos físicos, SMT e threads por núcleo. Zero por núcleo acompanha os processadores lógicos habilitados. Um total manual positivo prevalece. O escalonador distribui as threads entre os IDs selecionados.
4. Em **Modelo**, indique o caminho absoluto do GGUF de texto, por exemplo `/home/usuario/Modelos/modelo.gguf`. Para modelos em partes, indique a primeira terminada em `-00001-of-XXXXX.gguf` e mantenha as demais na mesma pasta. O catálogo baixa Qwen2.5 com conferência SHA-256. A pasta padrão é `~/TrioIA/Modelos`. Para retomar, repita a escolha e o destino.
5. Comece com 0,5B, contexto 2048, divisão por memória e uma consulta simultânea. Clique em **Prever divisão** e **Carregar modelo**. Os auxiliares recebem os pesos de suas camadas pela rede. A lista confirma o número de etapas por PC, incluindo a saída. A estimativa de memória é aproximada. Reserve folga para o contexto, o sistema e os cálculos.
6. Em **Consultas**, envie uma pergunta. Para testar uma fila, selecione duas consultas simultâneas antes da carga e use **Exemplo em lote**. Confira os tokens por segundo e o tráfego. Cada pergunta é independente.
7. Para alterar recursos, use **Descarregar modelo**. Com recuperação habilitada, o coordenador tenta recarregar o modelo automaticamente se um auxiliar ativo sair. A saída de um PC em espera mantém a execução. **Sair** ou Ctrl+C encerra o programa. Fechar só a aba mantém o terminal e a sessão ativos.

## Balanceamento e recuperação

Em **Modelo**, a divisão adaptativa estima a primeira distribuição pela memória, carga e recursos de CPU. Cada lote mede os segmentos com espera pela conclusão do cálculo. A comparação inclui a latência dos dispositivos remotos e pode reduzir a velocidade. A proposta procura reduzir o maior tempo medido, sem garantir ganho geral. Ajuste o limiar em porcentagem e escolha entre **Aplicar e recarregar** ou a aplicação automática antes do próximo lote. O tempo de recarga desse ajuste fica fora da taxa de geração.

Com a recuperação habilitada, a perda de um auxiliar ativo aciona uma reserva previamente marcada, se existir. O coordenador redistribui as etapas entre os recursos disponíveis. Uma divisão manual passa ao modo por memória. Respostas concluídas são preservadas e as perguntas incompletas recomeçam. O modelo pode não caber nos recursos que restaram. Por padrão, alertas de memória impedem a recuperação automática. Se o coordenador sair, a sessão termina.

## Servidor em nuvem

Use uma máquina x86-64 de sua confiança e uma VPN privada já configurada. O agente não contrata servidores. Selecione no coordenador o IPv4 da VPN. A rede precisa permitir a conexão do agente ao coordenador em TCP 49327. Em seguida, execute `./SOMAR nuvem` e cole o convite privado. O agente entra em espera. Também é possível marcar **Servidor em nuvem** ao entrar pelo painel. A marcação identifica a origem e não estabelece uma VPN.

Para restringir os recursos do agente e tentar reconectar após uma queda de rede, use `./SOMAR nuvem /caminho/agente.json`. Guarde esse arquivo privado com acesso apenas ao seu usuário. O exemplo oferece os dois primeiros núcleos, quatro threads e nenhuma GPU.

```json
{
  "Convite": "COLE O CONVITE COMPLETO",
  "Cores": [0, 1],
  "Threads": 4,
  "GPUs": [],
  "Reconectar": true
}
```

Para liberar GPUs específicas, use os identificadores do painel, por exemplo `["Vulkan0","Vulkan1"]`. Omitir Cores ou GPUs disponibiliza todos os itens detectados daquela categoria. Após reconectar, a máquina volta em espera. Um novo convite exige atualizar o arquivo e reiniciar o agente. Não envie esse arquivo para repositórios nem para terceiros. Considere os custos de instância e de transferência, inclusive na recarga.

## Sem interface gráfica

Execute `./SOMAR auxiliar 4` para oferecer até quatro threads do motor e as GPUs detectadas. O terminal pede o convite sem colocá-lo nos argumentos. Sem o número, oferece metade dos processadores lógicos, no mínimo um. Para controlar os núcleos e GPUs autorizados, use o painel.

O comando `./SOMAR coordenador 4` inicia o modo simples de CPU com quatro threads locais. Informe IPv4, quantidade de auxiliares e caminho do modelo. A divisão usa a memória livre e o contexto é 2048. Digite `/sair` para encerrar. As demais configurações estão no painel.

## Limites e rede

O motor modificado a partir do llama.cpp b13801 está configurado para até 128 dispositivos além da CPU local e 512 threads de cálculo por processo. Cada CPU remota ou GPU selecionada ocupa uma posição. É preciso uma etapa por dispositivo ativo. O ensaio de escala executou 17 dispositivos remotos e a CPU local em um PC físico. O teto de 128 não foi testado em carga. Mais threads que processadores lógicos compartilham tempo de CPU. Uma GPU integrada pode compartilhar memória com a CPU. A rede pode reduzir a velocidade.

Use somente modelos e computadores confiáveis, dados fictícios e LAN de laboratório isolada. O [RPC do motor](https://github.com/ggml-org/llama.cpp/blob/b13801/tools/rpc/README.md) é experimental. O transporte entre PCs usa TLS. Os participantes podem inspecionar ou alterar cálculos. O coordenador recebe TCP 49327 no IPv4 privado escolhido. Não exponha a porta à internet. Painel, motor e RPC escutam apenas em 127.0.0.1. O programa não altera o firewall. Se um IP desconhecido entrar, encerre a sessão e gere outro convite.
