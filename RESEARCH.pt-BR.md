# Trio IA 0.8

> Arquivo da pesquisa anterior ao SOMAR 0.9. Os nomes de programa, exemplos, limites e resultados a seguir pertencem à versão indicada. Para instalar e usar a versão atual, consulte o [guia do SOMAR](gestor/LEIA-ME.md). Consulte também os [novos testes e o comparativo](docs/RESEARCH.md).

O nome escolhido para o projeto é **SOMAR** (*Self-Optimizing Matrix Algebra Runtime*). A versão 0.8 mantém a identificação Trio IA.

Gerenciador experimental de inferência de texto em um ou mais computadores x86-64. O coordenador carrega um modelo GGUF e distribui as etapas entre as CPUs e GPUs selecionadas. Os PCs podem usar sistemas diferentes. Cada PC pode disponibilizar CPU e várias GPUs Vulkan na mesma carga. A divisão adaptativa usa medições reais do lote. A recuperação usa os recursos selecionados, incluindo reservas autorizadas.

| Sistema | Arquivo | Abertura |
| --- | --- | --- |
| Windows x64 | `TrioIA.exe` | Execute como usuário comum. O painel abre no navegador local. |
| Linux x86-64 | `TrioIA-Linux-x64.tar.gz` | Extraia em uma pasta nova e rode `./TrioIA`. [Guia do Linux](gestor/LEIA-ME.md) |

Atualize todos os PCs para **0.8** antes dos experimentos. A compressão e a segunda instância exigem um auxiliar com esses recursos. O coordenador verifica isso ao montar o plano. O protocolo TRIO3-B13801 é incompatível com 0.1 e 0.2. O modelo já baixado pode ser reutilizado. Mantenha o terminal aberto. Se o navegador não abrir sozinho, use o endereço completo exibido no terminal, apenas no próprio PC. Esse endereço permite controlar a aplicação. Compartilhe somente o convite gerado pelo botão **Criar sessão**.

## Fluxo de inferência 0.8

Em **Laboratório → Motor por estágios** ou `TrioIA fluxo`, o Trio executa um grafo de inferência próprio com os módulos de CPU GGML b13801. As camadas de atenção, o cache KV e a geração gulosa participam do teste. Cada estágio pode usar grupos diferentes nas três projeções da FFN. A partição ocorre depois da atenção. As saídas são reunidas na ordem original antes da soma residual. Durante a geração, é possível agrupar o próximo token de perguntas independentes. Um token que depende da resposta anterior ainda precisa esperar.

O fluxo é opcional. A aba **Consultas** continua usando llama-server e o RPC da versão anterior. O novo motor requer Python 3.11 ou posterior em cada participante, sem exigir NumPy. Há suporte aos GGUF exatos do catálogo Qwen2.5 Instruct 0,5B Q4_K_M, 14B Q4_K_M e 32B IQ2_XXS. Outros arquivos são recusados antes de montar o grafo. O caminho normal continua disponível para outras arquiteturas e GPUs.

1. Escolha o GGUF em **Modelo**, descarregue qualquer modelo em uso e abra o novo painel em **Laboratório**.
2. Selecione a arquitetura e crie um plano local ou abra o exemplo de três PCs. Edite o JSON antes de executar. O exemplo não configura a rede nem instala componentes.
3. Use **Comparar estratégias** para repetir as mesmas perguntas sintéticas, alternar a ordem e verificar todos os IDs de saída contra o controle em série com FFN inteira. Em seguida, escreva uma pergunta por linha e use **Responder por estágios**. Cada chamada carrega e libera os trechos. A carga inicial e a calibração são mostradas separadamente.
4. No terminal, salve o JSON como `plano.json`. Rode `./TrioIA fluxo --plano plano.json --comparar --repeticoes 3` ou `./TrioIA fluxo --plano plano.json --consultar`. No Windows, use `.\TrioIA.exe`. Em consultas, `--serie` desliga a sobreposição e `--inteiro` desliga a divisão das projeções FFN.

Exemplo com auxiliar Linux via SSH, auxiliar Windows via WinRM e saída local no Windows. Substitua os nomes e caminhos pelos do ambiente. Cada participante precisa de uma cópia do mesmo GGUF e do Trio IA 0.8. O primeiro trecho recebe tokens, os intermediários recebem ativações FP32 e o último emite tokens. O coordenador encaminha as ativações e mantém a ordem das respostas.

```json
{
  "arquitetura": "05", "consultas": 16, "bloco": 8, "tokens": 8, "amostras": 9,
  "estagios": [
    {"ssh":"auxiliar-linux", "programa":"/home/usuario/TrioIA/TrioIA-Linux/TrioIA", "modelo":"/home/usuario/TrioIA/Modelos/qwen2.5-0.5b-instruct-q4_k_m.gguf", "fim":6, "threads":2, "grupos":"auto"},
    {"winrm":"servidor-exemplo", "programa":"C:\\TrioIA\\TrioIA.exe", "modelo":"C:\\TrioIA\\Modelos\\qwen2.5-0.5b-instruct-q4_k_m.gguf", "fim":16, "threads":3, "grupos":"auto"},
    {"modelo":"C:\\TrioIA\\Modelos\\qwen2.5-0.5b-instruct-q4_k_m.gguf", "fim":24, "threads":6, "grupos":"auto"}
  ]
}
```

- **Cortes.** `fim` é exclusivo. O primeiro estágio começa em zero. Use fins crescentes até 24, 48 ou 64 para os códigos `05`, `14` ou `32`. Cada trecho carrega seus pesos. O primeiro inclui a tabela de entrada e o último inclui a saída. O plano aceita vários processos locais, que não equivalem a computadores físicos adicionais. `cpus` é uma lista opcional de IDs lógicos do sistema operacional, por exemplo `[0,1]`. No Windows o recurso usa o primeiro grupo de processadores.
- **Grupos.** `auto` calibra a primeira FFN do trecho com vetores sintéticos. Compara a partição de menor custo estimado com o lote inteiro em novas amostras e verifica o erro numérico. Também aceita `inteiro` ou uma lista como `[4,4]` que some o tamanho de `bloco`. Um ganho isolado pode desaparecer no modelo completo. Se os tokens divergirem ou o ganho não se repetir, prefira o controle. O painel não treina os pesos do modelo nem altera permanentemente a configuração.
- **Escala experimental.** De 1 a 8 vetores por bloco e de 1 a 32 perguntas por rodada. O fluxo usa 64 posições KV F32 privadas por pergunta, incluindo entrada formatada e contexto de saída. Comece com poucas vagas em modelos grandes. Vagas adicionais consomem RAM. Os grupos de entrada e os lotes independentes podem ocupar etapas simultaneamente. Uma só pergunta não permite antecipar tokens dependentes.
- **Acesso.** A conexão SSH requer alias, chave de host já verificada e caminhos absolutos sem espaços. O WinRM é opcional, com coordenador Windows, PowerShell Remoting previamente autorizado e o Trio disponível no destino. Por padrão usa a sessão atual. O campo opcional `usuario` pede credenciais na janela nativa do Windows. Não coloque senhas no JSON. O Trio não altera firewall, políticas nem lista de confiança. Use somente participantes e planos confiáveis.
- **Temperatura.** Os agentes Linux iniciados pelo executável usam o monitor térmico da 0.7. Os tempos incluem eventuais pausas. O terminal registra o pico e as pausas ao final. A execução direta do script Python não substitui o monitor do executável. O monitor não mede a temperatura do Windows.

## Histórico da pesquisa

O [relatório dos ensaios de 29 e 30 de dezembro de 2026](RELATORIO-ENSAIOS-2026-12.md) registra os testes de capacidade com 6 GiB por participante, as filas de até 1.000 pedidos, a comparação entre processadores, o controle térmico e os resultados dos modelos de 0,5B a 32B. O [laboratório de telemetria](gestor/laboratorio_telemetria.py) agora integra a distribuição. Mantenha os dados da 0.6 em lote separado, pois as entradas, o ambiente e as medições podem diferir.

A [análise dos experimentos da 0.1 à 0.6](ANALISE-EXPERIMENTOS.md) reúne os ganhos medidos, as possíveis causas dos resultados insatisfatórios, os limites das comparações e os testes prioritários para os dois PCs. Os registros de validação por versão permanecem no fim deste guia.

## Novidades da 0.7

- **Laboratório.** Para uma pergunta por vez, selecione o objetivo de menor tempo estimado e informe entrada e saída em tokens. A projeção multiplica a espera mediana até a primeira emissão pela razão entre entrada prevista e medida, depois soma o tempo dos demais tokens à taxa medida. É uma aproximação sem cache, fila ou carga inicial. Confira o resultado com sua tarefa real.
- **Confirmação.** O painel reserva duas execuções para repetir o candidato e a referência em ordem invertida se houver troca. Mantém a referência se a vantagem desaparecer. Escolha limite zero ou pelo menos quatro. O laboratório só escolhe automaticamente candidatos com a precisão de cache inicial. A taxa sozinha não avalia a qualidade do texto.
- **Modelo.** Comece em F16. A opção K F16 com V Q8 economiza parte da memória de contexto e requer Flash Attention. A leitura integral usa `--load-mode none`, pode elevar o uso de RAM e não impede paginação. O painel compara também microlotes de entrada e threads próximas à quantidade de núcleos selecionados.
- **Fila.** A abertura e a conferência das réplicas ocorrem em paralelo. O padrão `"Politica":"dinamica"` segue a ordem de entrada. Use `"Politica":"longas"` para priorizar o maior teto de saída e desempatar pelo tamanho da pergunta em bytes. Com `"Politica":"adaptativa"`, o Trio mede uma onda concorrente de oito tokens sintéticos por vaga antes das consultas. Envia as tarefas mais longas às réplicas com latência mediana até 15% acima da mínima. As demais puxam as mais curtas. A calibração é adicional e aparece separada. A fila continua dinâmica, sem reservar cotas fixas. O campo opcional `"Limites":[4,8,16]` no plano dá um teto a cada uma de três consultas, respeitando Tokens. O teste usa os comprimentos exatos. A saída preserva a ordem inicial. Mediana e p95 incluem a espera no lote. Por PC, são opcionais SemEspera, Residente e PrefixoMiB.
- **Linux.** Com sensor k10temp Tctl ou coretemp Package id, o Trio amostra a cada 250 ms e suspende somente os próprios servidores de inferência e RPC ao alcançar 82 °C. Retoma em 66 °C ou menos. Após 90 s suspenso ou perda de leitura durante a pausa, encerra aquele motor. Variável opcional `TRIO_TERMICO=82,66` no processo local de cada PC. Zero desativa. O painel e a fila mostram pico e pausas acumulados da sessão com motor monitorado. A última leitura pode ser de um motor já encerrado. Sem sensor compatível ou no Windows, não há pausa automática. Não cobre os protótipos Python ou as sondas de memória. É uma precaução experimental, sujeita a atrasos e interrupções de rede.
- **Protótipos.** `TrioIA ffn --local --modelo CAMINHO --threads 2 --otimizar-lotes 8 --amostras 15` calibra tamanhos de 1 a 8, escolhe uma partição pelo custo total e a compara com o lote inteiro em ordem alternada. Um único bloco FFN denso Qwen2.5, entradas sintéticas, erro relativo máximo padrão de 0,01 perante vetores individuais. Não modifica o modelo de conversa. `TrioIA telemetria --help` abre o preditor offline, que requer Python e NumPy. No Linux, use `./TrioIA`.
- **Histórico opcional.** No fim do laboratório use **Exportar medições de CPU em JSONL**. O arquivo inclui tempos por repetição, threads, IDs lógicos e instante. Somente CPU local, uma consulta, sem pausa térmica e com a mesma precisão, carga e lotes iniciais. Guarde em uma pasta privada por CPU, GGUF, versão e carga. Para treinar, repita ao menos quatro configurações em duas rodadas. O preditor pressupõe que o segundo irmão SMT do núcleo i seja i + número de núcleos físicos. A última rodada fica para validação. Exemplo no Linux com quatro núcleos físicos, substituindo os nomes dos arquivos.

```bash
./TrioIA telemetria --pasta ~/TrioIA/Laboratorio/meu-lote --lote meu-lote --host L --fisicos 4 --metrica tt rodada1.jsonl rodada2.jsonl
./TrioIA telemetria --pasta ~/TrioIA/Laboratorio/meu-lote --lote meu-lote --host L --fisicos 4 --metrica g
./TrioIA telemetria --pasta ~/TrioIA/Laboratorio/meu-lote --lote meu-lote --host L --fisicos 4 --estimar 256 32
```

No Windows use `TrioIA.exe`, `--host W`, sua contagem física e caminhos locais. O preditor offline não troca o plano automaticamente.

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

Use `TrioIA.exe fila plano.json` no Windows ou `./TrioIA fila plano.json` no Linux. Crie o plano com os caminhos reais de cada máquina. O primeiro exemplo usa o cliente local e um Linux com alias SSH já configurado. Os dados abaixo são fictícios.

```json
{
  "PCs": [
    {"Arquivo": "C:\\Modelos\\qwen.gguf", "Slots": 4, "Threads": 6, "Contexto": 512},
    {"SSH": "pc-lab", "Programa": "/opt/trio/TrioIA", "Arquivo": "/dados/qwen.gguf", "Slots": 4, "Threads": 4, "Contexto": 512}
  ],
  "Geracao": {"Tokens": 48, "Temperatura": 0, "TopP": 1, "Seed": 42},
  "Perguntas": ["Qual é a capital do Brasil?", "Qual é a capital da França?"]
}
```

Omitir `SSH` executa localmente. Use no máximo uma entrada local e um alias por computador. Todos os participantes precisam de um GGUF único e idêntico que caiba no orçamento individual. A fila confere SHA-256 antes de distribuir texto. A inicialização mede essa leitura e a carga separadamente. O caminho remoto do programa precisa ser absoluto e sem espaços. O caminho do GGUF vai pelo canal JSON e pode conter espaços. A conexão requer chave e identidade do host já validadas no OpenSSH. Somente o coordenador precisa do cliente SSH. O auxiliar precisa do servidor SSH e da distribuição do Trio IA. Não são criados serviços permanentes.

Os campos opcionais de cada CPU são `ThreadsEntrada`, `FixarCPU`, `SMT` e `Cores` (índices físicos a partir de zero). A fila abre tantos trabalhos simultâneos por máquina quanto indicado em `Slots`, distribui a primeira leva em rodízio e reutiliza as vagas que terminam antes. Os resultados são apresentados na ordem das perguntas. Uma falha encerra o lote com erro. Use participantes confiáveis, pois eles recebem o texto.

Para medir, substitua os campos `Geracao` e `Perguntas` por `"Teste": {"Consultas": 16, "Tokens": 32, "Repeticoes": 5}`. Use o mesmo lote com cada PC isolado e com todos juntos. O ensaio faz aquecimento, usa perguntas sintéticas, semente 42, temperatura zero e quantidade fixa de tokens, e exclui a carga do cronômetro.

## Protótipos opcionais e MCP

O painel e a fila funcionam sem Python. Para os ensaios abaixo, use Python 3.11 ou posterior de 64 bits acessível por `python` no Windows e `python3` no Linux. Os scripts acompanham a distribuição e dependem do motor b13801. O comando seleciona o módulo local de CPU detectado. Para o outro computador, use `--modulo-linux` com o nome que o laboratório mostrar. O padrão remoto é `haswell`, usado nos dois PCs do experimento. Não force um módulo incompatível com a CPU.

### Duas perguntas em estágios

Cada PC precisa do mesmo arquivo Qwen2.5 Instruct 0,5B Q4_K_M do catálogo, verificado por SHA-256. Os dois leem o arquivo para a verificação. Cada um carrega apenas os tensores de seu trecho para a inferência. O protótipo executa as 24 camadas, com dois contextos independentes de 64 posições no total por pergunta, incluindo molde e geração. A seleção de tokens é gulosa e o cache KV é F32. O uso se limita a esse GGUF. O modo do painel permanece separado.

Exemplo em PowerShell com servidor Linux acessível pelo alias SSH fictício `pc-lab`. Substitua os caminhos e use apenas servidores já autenticados e participantes confiáveis.

```powershell
.\TrioIA.exe estagios --modelo C:\Modelos\q05.gguf --threads 6 --ssh pc-lab --script /opt/TrioIA-Linux/pipeline_qwen.py --remoto /opt/TrioIA-Linux/motor --gguf-remoto /dados/q05.gguf --linux 4 --corte 13 --bloco 8 --repeticoes 7
```

O Linux calcula as primeiras 13 camadas e o Windows as 11 finais e a saída. O teste alterna a ordem dos modos em série e sobreposto. Verifica todos os 64 tokens de duas respostas contra sequências independentes do llama-server com o mesmo microlote. A referência ignora o fim antecipado para completar 32 tokens por pergunta. Para conversar, acrescente `--consultar` e escreva duas perguntas curtas. Nesse caso respeita o fim de cada resposta. Para comparar localmente no Windows, use `.\TrioIA.exe estagios --modelo C:\Modelos\q05.gguf --threads 6 --bloco 8`. No Linux, use `./TrioIA estagios --modelo /dados/q05.gguf --threads 4 --bloco 8`.

### Matrizes quantizadas

```sh
./TrioIA ffn --local --modelo /dados/q32.gguf --threads 4 --lotes --amostras 15
```

O comando mede uma única rede interna de um bloco Qwen2.5 denso com vetores sintéticos, comparando a execução individual e em lotes. Para dividir a mesma operação entre as duas CPUs e medir o erro relativo, use no cliente Windows o caminho do GGUF que está no Linux.

```powershell
.\TrioIA.exe ffn --ssh pc-lab --script /opt/TrioIA-Linux/laboratorio_ffn.py --remoto /opt/TrioIA-Linux/motor --modelo /dados/q32.gguf --threads 6 --linux 4 --camada 0 --fracao 0.5 --amostras 31 --comparar-cliente
```

A fatia é alinhada a grupos de 256 elementos. O servidor envia os pesos necessários uma vez, fora da medição. `--comparar-cliente` também transfere os pesos da operação completa para medir o controle local. As ativações em FP16 e Q8 introduzem erro e só estão disponíveis nesta experiência. A opção `--estagios` testa duas FFN consecutivas sem atenção ou conexão residual. Nenhum dos testes FFN produz texto ou confirma a qualidade de um modelo inteiro.

### Consultar medições com MCP

O comando `TrioIA.exe mcp` ou `./TrioIA mcp` inicia um servidor local por stdio. Requer o SDK Python `mcp` (testado com 1.21.2). No processo iniciado pelo cliente MCP, forneça a variável de ambiente `TRIO_PAINEL` com a URL local completa da sessão aberta, incluindo o fragmento secreto. Use um cliente local de confiança, sem gravar a URL em repositórios ou argumentos. Atualize a variável se o painel reiniciar. As ferramentas `recursos_trio` e `desempenho_trio` retornam somente campos de recursos e medições. Não devolvem convites, caminhos, perguntas ou respostas. O MCP não inicia inferência, não administra máquinas e não transporta tensores.

## Primeiro ensaio com três PCs

1. Escolha um PC com espaço para o GGUF completo. No Windows, o motor é extraído temporariamente e pode precisar do [Visual C++ Redistributable x64](https://learn.microsoft.com/pt-br/cpp/windows/latest-supported-vc-redist?view=msvc-170). No Linux, mantenha a pasta `motor` junto do aplicativo. Para usar a GPU, instale o driver Vulkan do fabricante. Nenhuma GPU é necessária para rodar na CPU.
2. No PC com o modelo, em **Coordenador → Máquinas**, escolha o IPv4 da LAN de teste e clique em **Criar sessão**. Transfira o convite de modo privado. Prefira Ethernet. Para testar somente o PC local, pule a criação da sessão e vá direto a **Modelo**.
3. Nos outros PCs, selecione **Auxiliar**, cole o convite com IP e código e defina quais núcleos e GPUs oferece e o teto de threads do motor. Clique em **Conectar ao coordenador**. Os novos participantes começam em espera.
4. Confira nomes e IPs no coordenador. Para o primeiro teste, clique em **Usar CPU em todos**. Em **Ajustar**, comece com uma thread por núcleo físico e o total manual em zero. O painel atualiza a CPU do PC inteiro, a RAM disponível e os bytes transferidos.
5. Em **Modelo**, informe o caminho completo de um GGUF de texto confiável ou baixe o Qwen2.5 0,5B pelo catálogo. Use um disco com espaço para o arquivo e para o sistema continuar operando. Comece com divisão por memória, contexto 2048 e uma consulta simultânea. Clique em **Prever divisão** e confira as etapas. Clique em **Carregar modelo**. A primeira transferência pode demorar.
6. Em **Consultas**, use **Enviar** ou Ctrl+Enter. Confira a resposta e o tráfego de cada auxiliar durante o lote. Em **Máquinas**, os totais desde a carga também incluem os pesos transferidos. Cada consulta começa sem histórico. O botão **Parar** interrompe a geração e cancela a fila.
7. Use **Descarregar modelo** para alterar máquinas, dispositivo, afinidade ou parâmetros do motor. **Encerrar sessão** libera os auxiliares. **Sair** ou Ctrl+C encerra o programa. Fechar a aba mantém o processo ativo.

## Rodar um modelo maior

1. No painel **Modelo**, comece com divisão **Capacidade**, modo econômico, uma consulta e contexto de 512 ou 1024 tokens. Comece em F16 para preservar a precisão do cache. Se a CPU do coordenador participa e o último dispositivo é remoto, experimente **Calcular a saída na CPU do coordenador**.
2. Em **Laboratório**, selecione o modelo do catálogo e clique em **Simular capacidade**. O coordenador lê 8 MiB do início do arquivo, sem gravar pesos. Deixe o campo de RAM vazio para usar os recursos escolhidos. Para planejar três máquinas ainda desconectadas, digite, por exemplo, `12 10 10` se tiverem essa quantidade de GiB **livres**. O primeiro valor representa o coordenador. Os valores simulados representam apenas CPUs.
3. Confira quanto cabe em cada dispositivo e o limite estimado de contexto com cache F16, Q8 ou Q4. O limite considera os cortes daquela simulação e a quantidade de consultas. A simulação não comprova a execução nem valida o arquivo inteiro. O botão **Baixar** em Modelo verifica o SHA-256 completo.
4. Escolha o mesmo modelo na lista de download ou indique um GGUF já presente no coordenador. Clique em **Prever divisão** e depois em **Carregar modelo**. Para comparar configurações, faça a otimização antes de carregar ou descarregue o modelo atual.
5. Comece com perguntas curtas de resposta conhecida. O desempenho pode cair em redes lentas. Compare também a qualidade das respostas. IQ2_XXS comprime os pesos de modo agressivo. Q8 e Q4 no painel afetam o cache de contexto, independentemente da quantização dos pesos.

### Como a previsão funciona

O gerenciador lê o índice de tensores GGUF. Separa os pesos de entrada no coordenador, soma os tamanhos de cada bloco e trata a saída separadamente. Se a saída reutiliza a matriz de entrada, reserva espaço para outra cópia por precaução. Em arquivos particionados e arquiteturas sem índice reconhecido, mostra uma aproximação pela média. A estimativa do cache K/V é para atenção convencional com dimensões conhecidas. Outros mecanismos de atenção, modelos recorrentes ou híbridos podem exigir memória diferente.

A distribuição por capacidade minimiza a maior fração do orçamento ocupada por um dispositivo, mantendo os blocos em sequência. Considera 80% da memória disponível, deduz 256 MiB por dispositivo e acrescenta 12% sobre os pesos. Dispositivos identificados pelo Vulkan como UMA dividem o orçamento da RAM com a CPU se ambos participarem. A previsão reserva memória de entrada no coordenador mesmo quando ele só coordena. Os limites de contexto por precisão usam blocos de 256 tokens e o teto de treino informado pelo modelo. O consumo do driver, as ativações e outros programas podem variar. O aviso de memória pode ser aceito manualmente.

O modo econômico mantém o arquivo mapeado e desliga o cache adicional de consultas. Por padrão, também dispensa a reorganização de pesos. O cache K/V continua ativo. Q8 e Q4 solicitam Flash Attention e dependem do suporte do motor e dos dispositivos. A antecipação por n-gramas procura trechos repetidos para o modelo verificar e dispensa um segundo modelo.

### Experimentos disponíveis desde a versão 0.5

Comece com **Modelo → Rede, consultas e modelo de rascunho**. As opções novas começam desligadas. Faça uma prévia e confira a memória. Em **Laboratório**, selecione as comparações desejadas. Cada candidato precisa completar o aquecimento e todas as repetições para concorrer. O melhor resultado depende do modelo, da rede e do tipo de consulta.

| Opção | Como funciona | O que comparar |
| --- | --- | --- |
| Reorganizar pesos | Solicita ao llama.cpp o rearranjo de pesos compatíveis com o módulo vetorial selecionado na CPU, mesmo em modo econômico. Fora desse modo o motor já o permite por padrão. | Tempo de carga, RAM e tokens/s. A disponibilidade depende do formato dos tensores e do módulo. |
| Comprimir tráfego RPC | Cada direção usa blocos independentes de até 32 KiB. O filtro SSE2 separa em quatro sequências os bytes de grupos de 32 bits quando a amostra se parece com ativações. O DEFLATE rápido é usado quando compensa em tamanho. A operação preserva todos os bits. | O painel compara os bytes originais com o total efetivamente enviado pela ponte, incluindo os cabeçalhos de quatro bytes. Os números excluem TLS, SSH e TCP. Mensagens curtas podem crescer e a CPU pode gastar mais tempo. |
| Duas instâncias | Cada instância tem seu próprio servidor, contextos e canais RPC, com a mesma distribuição do modelo. As duas atendem a fila em paralelo e dividem os IDs de CPU quando possível, as threads e os slots. | Exige pelo menos duas consultas simultâneas e duas threads por máquina ativa, inclusive no coordenador. A estimativa reserva os pesos em dobro. Para modelos grandes prefira começar pelo lote contínuo de uma cópia. Este experimento usa réplicas e ainda não sobrepõe estágios de uma única cópia via RPC. |
| GGUF de rascunho | A CPU do coordenador propõe sequências curtas. O modelo principal, local ou distribuído, verifica as propostas. Use dois GGUF distintos com vocabulário compatível, por exemplo Qwen2.5 Instruct 0,5B e 1,5B. Desmarque os n-gramas. | Inicie com três propostas. Compare a taxa de aceitação e o tempo total com a execução sem rascunho. O laboratório também testa uma, três e cinco propostas se couberem no lote e no contexto. A previsão inclui o GGUF adicional, uma margem e o cache F16 estimado no coordenador. |
| Divisão adaptativa | O motor mede o tempo dos segmentos sincronizados por dispositivo. Em cada segmento remoto, estima como custo fixo uma ida e volta da conexão. O restante é atribuído às etapas. | A estimativa da parte fixa é limitada a metade do tempo observado no dispositivo para reduzir o efeito de picos de latência. Sem amostra de rede, considera todo o tempo proporcional às etapas. Os ajustes continuam sujeitos à margem de memória. |

Os dois servidores da opção de réplicas usam os mesmos dispositivos. É possível que disputem a largura de banda da RAM ou o tempo da GPU. Se uma instância falhar, a sessão inteira passa pelo mecanismo de recuperação configurado. Os registros de respostas mostram qual instância atendeu cada pergunta. A estimativa vetorial do formato dos dados só influencia a forma de armazenar os bytes durante o transporte.

### Reduzir o tráfego da saída

Com CPU local e um último dispositivo remoto, o coordenador pode executar a projeção final em um processo RPC local adicional. Em modelos com vocabulário grande isso evita trazer da rede um vetor de pontuações para cada token. O plano conta a saída como uma das etapas da CPU local e usa uma posição extra do agendador. A primeira parte da CPU pode ter zero blocos se ela tiver só uma etapa. O restante fica com os auxiliares, na ordem escolhida. O motor precisa confirmar a atribuição para a carga ser aceita. O controle fica sem efeito se o coordenador estiver sem CPU selecionada ou se a saída já for local.

### Otimização automática

O laboratório usa texto de teste fixo, semente 42, temperatura zero e o mesmo número solicitado de tokens em cada consulta, ignorando a parada antecipada na medição. Desativa a reutilização do prefixo, faz um aquecimento curto por configuração e compara a mediana das repetições válidas. A taxa inclui leitura da entrada e geração em todas as consultas simultâneas. A carga é medida à parte. O tempo até o primeiro texto é a mediana das consultas de cada rodada e depois das rodadas. O tráfego é a soma registrada pelas pontes RPC durante as repetições, sem a carga inicial dos pesos.

- A busca começa pela configuração atual. Nas comparações isoladas com uma medição inicial válida, preserva os mesmos cortes entre dispositivos. Depois testa propostas por tempo e latência, a posição da saída e divisões por memória ou iguais. Em modo manual mantém os cortes, exceto se a comparação de dispositivos isolados for autorizada. A medição adaptativa permite testar tanto a redução do maior tempo individual quanto a redução da soma dos tempos por etapa, com restrição de memória. As propostas entram no ranking só depois de executar a mesma carga de trabalho.
- A busca de threads ajusta uma CPU de cada vez. Compara metade do número de núcleos, uma thread por núcleo e os multiplicadores escolhidos. Mantém os IDs permitidos, a escolha de SMT e o teto do auxiliar. Um multiplicador não cria novos núcleos. As medições são específicas para a carga testada. A busca pode deixar combinações melhores sem testar.
- A cópia em RAM mede a mediana de cinco cópias de 32 MiB com uma thread do gerenciador. Indica o desempenho de cópia nessas condições, sem estimar o limite físico do barramento. A latência usa o último sinal de ida e volta da sessão. O motor escolhe automaticamente o módulo de CPU. O painel identifica o módulo carregado e as instruções vetoriais detectadas pelo sistema.
- A comparação de cache econômico, a antecipação, o isolamento de dispositivos e a comparação com execução em fila são opcionais. Para comparar simultaneidade, escolha duas ou mais consultas em Modelo. O laboratório repete as mesmas entradas com o mesmo limite de saída, uma por vez e em paralelo. A taxa inclui a espera em fila. O tempo até o primeiro texto de cada consulta começa no envio ao motor. Cada configuração pode exigir nova transferência de pesos. Use o limite de configurações para restringir o custo. Zero percorre as propostas da busca. Se houver alerta de memória, o laboratório pula o ensaio por padrão.
- Ao aplicar, o gerenciador revalida os recursos e carrega o vencedor com a distribuição fixa em modo manual. Para experimentar outra linha, descarregue, abra os detalhes e escolha **Usar configuração**. Para recalcular após cada lote, volte para **Adaptativa**. A velocidade do ensaio não avalia a correção das respostas.
- É possível ativar o cache de pesos no computador auxiliar. Por padrão, os tensores elegíveis ficam em uma pasta temporária da sessão, descartada quando o auxiliar desconecta normalmente. Se optar por manter o cache entre sessões, reserve espaço permanente no auxiliar. O auxiliar verifica espaço para a estimativa do trecho mais uma reserva de 2 GiB antes de ativar o cache naquela carga. Confira o espaço disponível durante comparações longas.

## Túnel SSH opcional para dois computadores

Se o coordenador Linux não tiver interface gráfica, veja o [acesso privado ao painel](gestor/LEIA-ME.md#coordenador-sem-área-de-trabalho).

Quando a porta da LAN está indisponível e existe acesso SSH autorizado ao coordenador, escolha **Túnel SSH · 1 auxiliar** no seletor de rede e crie uma sessão. No PC auxiliar, abra um terminal com o OpenSSH, substitua a conta e o nome do coordenador e confira a identidade do servidor.

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:49327:127.0.0.1:49327 usuario@coordenador
```

Mantenha o túnel aberto. Cole no auxiliar o convite que começa por `TUNEL`. O Trio IA continua usando TLS com o certificado da sessão. Esse modo escuta exclusivamente na interface local e identifica somente um auxiliar pelo túnel. Ao concluir, encerre a sessão e use Ctrl+C no terminal do encaminhamento. Para três ou mais computadores use IPs privados distintos em LAN ou VPN. Nenhuma dessas opções altera o firewall.

## Escolher os recursos

| Controle | Efeito |
| --- | --- |
| CPU | Usa as rotinas de CPU que o motor seleciona de acordo com as instruções disponíveis no PC. |
| Vulkan | Atribui as etapas a uma GPU detectada e autorizada. A CPU continua executando tarefas auxiliares. GPUs integradas podem compartilhar a RAM indicada no painel. |
| CPU + todas as GPUs | Divide as etapas entre a CPU e todas as GPUs autorizadas desse PC. **Usar CPUs e GPUs** aplica a escolha a todos os PCs, incluindo os que estavam em espera. |
| Personalizar | Marque qualquer combinação de CPU e GPUs Vulkan da mesma máquina. O cálculo só começa após o motor confirmar a atribuição das etapas. |
| Reserva | Autoriza uma CPU ou GPU em espera a assumir etapas se um auxiliar ativo sair. |
| Em espera | Mantém o auxiliar conectado sem executar camadas. Ele pode sair sem interromper o modelo. |
| Só coordenar | Distribui todas as etapas disponíveis entre os auxiliares. Leitura do arquivo, entrada, tratamento da saída e controle ainda consomem recursos locais. |
| Núcleos físicos e SMT | Limita a afinidade dos processos de cálculo. Sem SMT, usa um ID lógico por núcleo escolhido. Com SMT, inclui os demais IDs disponíveis no mesmo núcleo. |
| Threads por núcleo | Multiplica o número de núcleos escolhidos. Zero usa a quantidade de IDs habilitados. Um total manual maior que zero substitui o cálculo. |
| Divisão | Capacidade com pesos por camada, adaptativa, por memória disponível com margem, igual ou manual por etapas inteiras para cada dispositivo. A previsão pode mudar com a memória disponível na carga. Para fixar os valores, passe para o modo manual após prever. |
| Consultas simultâneas | Define quantas perguntas podem estar em processamento no mesmo motor. As demais aguardam em fila. O contexto solicitado ao motor é o contexto por consulta multiplicado pela simultaneidade. |

Por exemplo, quatro núcleos com duas threads por núcleo solicitam oito threads de cálculo. Em quatro IDs lógicos as tarefas disputam tempo. Com SMT habilitado e oito IDs disponíveis, o processador pode usar os oito. O sistema operacional escolhe onde executar cada thread dentro da afinidade. Os limites são do conjunto de cálculo do motor. O programa, o driver e a rede também têm tarefas próprias.

Selecione apenas os recursos que deseja usar. O limite de threads de CPU é por processo de cálculo. Em modo híbrido, a GPU também usa tarefas auxiliares no processador. A CPU pode calcular as mesmas camadas em uma máquina sem GPU. Ela continua sendo CPU. A memória da GPU é uma estimativa inicial. Não some a memória compartilhada de uma GPU integrada com a RAM do próprio PC.

A divisão inclui os blocos transformadores e uma etapa de saída. Se a CPU local participa, recebe as primeiras etapas e pode também executar a saída quando o último dispositivo for remoto. Os auxiliares seguem a ordem do plano e as GPUs locais selecionadas recebem as últimas etapas. O painel só confirma a carga após verificar a atribuição informada pelo motor e a transferência para os auxiliares. Usar CPU e GPU na mesma carga atribui camadas a ambas. Um token passa pelas camadas em sequência. Os dispositivos não ficam necessariamente ocupados ao mesmo tempo.

## Distribuição adaptativa

1. Em **Modelo**, selecione **Adaptativa**. O primeiro plano estima a capacidade pela folga de memória, pelo uso de CPU e pelos recursos selecionados. Confira a prévia e carregue o arquivo.
2. Envie um lote representativo. Em **Modelo**, veja o tempo acumulado em milissegundos por dispositivo e a nova sugestão de etapas. O motor sincroniza cada segmento medido. Em RPC, espera a confirmação de conclusão do cálculo remoto, incluindo a latência. Essa instrumentação pode reduzir o desempenho.
3. O gerenciador estima o tempo por etapa e procura reduzir o maior tempo acumulado de um dispositivo. Conserva uma etapa por dispositivo e verifica a margem de memória estimada antes de aumentar a carga. Os tempos das camadas podem variar muito. O percentual projetado se refere ao maior tempo individual ou à soma, se essa opção estiver habilitada. Meça os tokens por segundo para verificar o efeito no lote completo.
4. Ajuste o limiar (15% inicialmente). **Aplicar e recarregar** aceita a proposta imediatamente. Com a aplicação automática habilitada, o próximo lote dispara a recarga antes de gerar respostas. A taxa desse lote exclui a preparação inicial e a recarga preventiva. Uma redistribuição pode transferir novamente os pesos pela rede. Se ela falhar, o gerenciador tenta restaurar o plano anterior.

## Recuperar ao perder um auxiliar

Marque **Recuperar quando um auxiliar ativo sair** antes da carga. Se desejar, deixe máquinas prontas com a opção **Reserva**. Máquinas em espera comum permanecem fora da recuperação.

Ao identificar a perda de um auxiliar, o coordenador tenta ativar uma reserva por participante perdido e recalcula a distribuição com os recursos disponíveis. Um plano manual passa para divisão por memória. O motor recarrega o modelo e reenvia as perguntas incompletas desde o início. Respostas já concluídas são mantidas. O texto parcial pode mudar. O indicador do lote recuperado inclui o tempo dessa interrupção.

A recuperação depende dos recursos restantes e do coordenador. O modelo pode deixar de caber, a GPU pode falhar ou a rede pode ficar indisponível. Por padrão, uma previsão de pouca memória suspende a recarga automática. É possível autorizar esse risco antes da carga. Se o coordenador sair, a sessão termina. Quem reconecta volta em espera.

## Integrar uma máquina de nuvem via VPN

1. Use um servidor Windows ou Linux x86-64 de confiança, com a mesma versão do Trio IA, e uma VPN privada já configurada. A ferramenta não cria VMs, contrata serviços ou abre portas. A máquina, os dados e a transferência de pesos podem gerar custos no provedor.
2. Crie a sessão no IPv4 da interface privada ou VPN que a VM alcança. O coordenador aceita as redes privadas 10/8, 172.16/12 e 192.168/16. Também reconhece [endereços compartilhados 100.64/10](https://tailscale.com/docs/concepts/tailscale-ip-addresses) em interfaces com nomes de VPN conhecidos. Confirme a interface antes de criar a sessão.
3. No servidor, assinale **Servidor em nuvem** ao entrar pelo painel ou rode `./TrioIA nuvem` no Linux ou `.\TrioIA.exe nuvem` no Windows. Cole o convite no terminal. A marcação identifica o servidor. Ela não cria o túnel. Confira o IP, a latência de ida e volta no painel e os recursos oferecidos.
4. Para configurar limites e reconexão com um arquivo privado, siga o [exemplo de agente JSON](gestor/LEIA-ME.md#servidor-em-nuvem). É possível selecionar os núcleos e filtrar as GPUs. O arquivo contém um convite secreto. O agente reconecta com espera crescente até um minuto entre tentativas. Um convite novo exige atualizar a configuração e reiniciar o agente.

## Medir e comparar

- Meça primeiro **Só este PC**. Depois compare as CPUs da rede, a distribuição mista com GPU e diferentes quantidades de threads. Mude um parâmetro por vez. Use o mesmo GGUF, as mesmas perguntas, limite de saída e semente fixa. Faça uma rodada para aquecer e repita as demais. Se o modelo não couber em um único PC, comece com a menor combinação que o comporte.
- Para comparar lotes, escolha duas consultas simultâneas antes da carga e use **Exemplo em lote**. As três perguntas serão independentes. Em **Comparar medições**, expanda cada linha para conferir as configurações. O histórico fica na aba até limpar ou recarregar. A taxa do lote considera o tempo total, incluindo o processamento da entrada e a fila. A taxa de cada resposta vem do motor durante a geração.
- A geração de um token percorre as etapas em ordem. A vantagem da distribuição pode ser comportar um modelo maior. A velocidade depende da memória, do hardware e da rede. Mais participantes, threads ou consultas podem reduzir a velocidade e aumentar o consumo de memória.
- **Exportar perfil** guarda as funções, os núcleos, os parâmetros e os caminhos dos modelos principal e de rascunho em JSON. O formato 6 lê também perfis das versões 2 a 5. O arquivo contém nomes de máquinas e IPs privados. Não contém convite, perguntas, instrução de sistema nem respostas. Para **Importar perfil**, conecte os PCs primeiro e confira a identificação e os dispositivos. Máquinas sem correspondência ficam desativadas.

## Modelos

O catálogo é opcional. Para outros modelos de texto compatíveis, informe o caminho absoluto do GGUF. Para modelos em várias partes no padrão do llama.cpp, indique a primeira, por exemplo `D:\Modelos\modelo-00001-of-00003.gguf`, e coloque todas na mesma pasta. O painel soma os tamanhos. Confira a procedência, integridade e licença antes de carregar arquivos externos.

| Qwen2.5 Instruct Q4_K_M | Download aproximado | Origem |
| --- | ---: | --- |
| 0,5B | 491 MB | [Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) |
| 1,5B | 1,12 GB | [Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) |
| 7B | 4,68 GB | [bartowski](https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF) |
| 14B | 8,99 GB | [bartowski](https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF) |
| 32B | 19,85 GB | [bartowski](https://huggingface.co/bartowski/Qwen2.5-32B-Instruct-GGUF) |

Estão disponíveis [Qwen3 30B A3B Q4_K_M](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/tree/e4d4bafdfb96a411a163846265362aceb0b9c63a) de 18,56 GB e [Qwen3 30B A3B IQ2_XXS](https://huggingface.co/bartowski/Qwen_Qwen3-30B-A3B-GGUF/tree/46f17e079cba70b04390bef39b57d2783e9fd015) de 8,15 GB. São modelos de mistura de especialistas. Cada bloco mantém juntos seus especialistas. Apenas alguns deles são acionados por token, mas todos os pesos precisam de espaço. A quantização IQ2 é agressiva. Verifique as respostas.

O catálogo inclui também [32B IQ2_XXS](https://huggingface.co/bartowski/Qwen2.5-32B-Instruct-GGUF/blob/2116cbb385b8ce3a4d28cf3bf1cd2039a55821a6/Qwen2.5-32B-Instruct-IQ2_XXS.gguf), de 9,03 GB. É uma variante com perda de precisão.

Só o coordenador precisa do arquivo. A inferência local funciona sem internet. Para baixar pelo catálogo, o coordenador acessa o Hugging Face e verifica o SHA-256 antes de disponibilizar o arquivo. Por padrão, usa a pasta **TrioIA/Modelos** do usuário. Em **Pasta de destino opcional**, indique outro diretório absoluto para mudar de disco. Use um sistema de arquivos com suporte a links físicos. Para retomar um download pausado, escolha o mesmo destino e modelo. Reserve memória adicional para o contexto, as ativações e o sistema. A previsão não garante que o modelo caiba. Se faltar memória, tente menos consultas simultâneas, contexto menor ou outro modelo.

## Rede e limites

- Use somente PCs e modelos de confiança, rede de laboratório isolada e informações fictícias. O [RPC experimental do llama.cpp](https://github.com/ggml-org/llama.cpp/blob/b13801/tools/rpc/README.md) exige um ambiente confiável. O TLS protege o transporte. Cada participante tem acesso aos dados que processa. O piloto não tem auditoria de produção nem assinatura digital.
- Cada auxiliar inicia as conexões para **TCP 49327** no IPv4 privado escolhido pelo coordenador. Uma participação por IP. O convite combina a identificação do certificado temporário da sessão e um segredo. Encerre a sessão para invalidar o convite se ele vazar ou um IP for inesperado. O RPC, o servidor do modelo e o painel escutam somente em 127.0.0.1, em portas dinâmicas.
- Em caso de falha, verifique IP, versão do Trio IA e isolamento do Wi-Fi. Se necessário, autorize apenas a porta do coordenador na interface privada para os IPs dos auxiliares. Evite expor a porta na internet. O programa não modifica o firewall nem instala serviços.
- O painel aceita PCs em espera além dos usados no modelo. Cada recurso ativo precisa de uma etapa. O motor modificado está configurado para **128 dispositivos além da CPU do coordenador**, com 129 posições no agendador. Cada CPU remota e cada GPU local ou remota ocupam uma posição. Um GGUF de 24 blocos oferece só 25 etapas com a saída. São até [512 threads de cálculo](https://github.com/ggml-org/llama.cpp/blob/b13801/ggml/include/ggml.h) por processo. No Windows a afinidade usa o grupo de processadores acessível, de até 64 IDs. O Linux usa os IDs permitidos pelo sistema.
- Um modelo de texto por sessão, com inferência distribuída por camadas. Esta distribuição não faz treinamento de pesos. O modo de terminal simples do coordenador usa CPU. A interface completa está no painel do navegador.

## Manutenção

O código comum para Windows e Linux está em `gestor/`, em Go com painel HTML incorporado e um filtro SSE2 em assembly para x86-64. Para os testes unitários e a análise estática, execute `go test ./...` e `go vet ./...` dentro de `gestor/`. Em PowerShell, `.\build.ps1 -Testes` executa os testes. Use Go 1.23 ou posterior.

Para reproduzir a distribuição, use uma pasta temporária exclusiva para as compilações intermediárias e os arquivos de origem. Comece pelo [tar.gz da revisão b13801](https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b13801). No Ubuntu 24.04 x86-64 com Python 3.12, CMake, Ninja, g++, binutils e `g++-mingw-w64-x86-64-posix`, execute a partir da raiz do projeto, com a variável `TEMP_TRIO` apontando para a pasta temporária.

```sh
python3 gestor/compilar_motor.py --fonte "$TEMP_TRIO/source.tar.gz" --saida "$TEMP_TRIO/nativo"
python3 gestor/build.py --nativo "$TEMP_TRIO/nativo"
```

O primeiro script confere o hash do código, ajusta os limites do agendador e a medição síncrona por dispositivo e adia a inicialização do serviço de sessões do servidor até terminar a análise dos argumentos. Ele gera os componentes necessários e as licenças dos ambientes de execução. O segundo empacota os componentes com os módulos de CPU e Vulkan dos [pacotes oficiais](https://github.com/ggml-org/llama.cpp/releases/tag/b13801), também verificados por SHA-256. Para empacotar no Windows, use `.\build.ps1 -Nativo CAMINHO` com o diretório gerado na etapa Linux.

Os argumentos opcionais de `build.py` incluem `--pacotes DIRETORIO` para reutilizar os pacotes oficiais, `--saida DIRETORIO` para direcionar a entrega a outra pasta existente e `--alvo windows` ou `--alvo linux` para um único sistema. O código C# e WPF 0.1 está preservado em `src/` e `tests/` com o script separado `build-0.1.ps1`. Não participa do programa 0.8.

## Validação de 0.8 · 30 de dezembro de 2026

**Foram dois computadores físicos.** O i5-8400 com Windows usou seis núcleos e o Ryzen 5 3400G com Linux usou dois. O terceiro servidor respondeu ao WinRM, mas a sessão não foi autorizada. Os três estágios testados correspondem a um processo no Linux e dois processos em grupos distintos de três núcleos no Windows. A comunicação entre os PCs foi por SSH.

### Mesmo Qwen2.5 0,5B Q4_K_M, 16 consultas e 8 tokens de saída por consulta

A comparação alternou as ordens. Medianas em tokens/s com leitura da entrada, sem carga nem calibração inicial. Duas rodadas por modo e três de reprodução com os mesmos grupos fixados, exceto o controle local com três e três. Cada rodada usa 128 tokens gerados em duas perguntas curtas repetidas. A referência numérica é a versão em série do mesmo grafo com FFN inteira, dentro de cada execução.

| Distribuição de camadas | Inteira em série | Grupos em série | Inteira sobreposta | Grupos sobrepostos |
| --- | ---: | ---: | ---: | ---: |
| Windows, 24 camadas | 34,96 | 33,91 | — | — |
| Dois estágios, 7 + 17 | 19,57 | 22,38 | 36,34 | **41,45** |
| Três estágios, 6 + 10 + 8 | 16,06 | 17,12 | 36,13 | 38,12 |

No plano com dois estágios, o Ryzen escolheu 4 + 4 e o Intel manteve 8. No plano com três estágios, o Ryzen escolheu 4 + 4, o segundo trecho usou 4 + 4 manualmente e o último escolheu 6 + 2. O melhor plano fez 18,5% mais tokens por segundo que o primeiro controle do Windows. Dentro da mesma dupla, a sobreposição com grupos passou de 22,38 para 41,45 tokens/s. Já com a sobreposição ativa, trocar a FFN inteira pelos grupos medidos acrescentou 14,0% na comparação das medianas. A melhoria não ocorreu em todas as rodadas. No controle local o agrupador manteve oito vetores juntos, então as duas colunas dessa linha medem a variação do mesmo cálculo. Os 6.656 tokens medidos nessa tabela coincidiram com as referências de cada execução. A sobreposição utiliza trabalho independente em outros estágios. Os números se referem ao fluxo de CPU da 0.8 e não quantificam ganho sobre llama-server nem sobre réplicas com uma cópia completa por PC.

### Verificação com modelos maiores

Execução do modelo inteiro em um único estágio no Linux, um aquecimento e duas medições por modo em ordem invertida. A pergunta usou 22 tokens de entrada e só dois de saída. Oito entradas independentes permitiram dividir as FFN durante a leitura. Na geração individual, o token seguinte continuou dependente do anterior.

| Modelo | Partição medida | Tempo inteiro | Tempo com grupos | Interpretação |
| --- | --- | ---: | ---: | --- |
| 14B Q4_K_M | 4 + 4 | 14,21 s | 10,32 s | Redução de 27,4% nesse ensaio. A espera pelo primeiro token caiu de 13,73 para 9,84 s. O intervalo restante ficou perto de 0,48 s nos dois modos. |
| 32B IQ2_XXS | 7 + 1 | 52,42 s | 52,20 s | Inconclusivo. As rodadas com grupos duraram 62,32 e 42,09 s. Houve seis pausas térmicas no conjunto. |

As cargas e calibrações duraram 117,76 s e 70,44 s, respectivamente. No laboratório usamos limites de pausa e retomada de 78 e 65 °C. O pico Tctl foi 76,1 °C no 14B e 85,4 °C no 32B. A amostragem não garante um teto instantâneo de temperatura. As pausas no 32B totalizaram 63,25 s na sessão e estão incluídas quando ocorreram nas medições. Os quatro tokens comparados por modo em cada modelo coincidiram com os controles. Isso não valida respostas longas nem precisão semântica.

O painel foi verificado no Chrome com criação de plano, comparação local e perguntas. A interface de dois estágios anterior passou no controle de 64 IDs com bloco 8. Em uma checagem de três perguntas nos dois PCs, houve igualdade dos textos em série e com sobreposição, inclusive um erro ao somar dois mais dois por extenso. A fila convencional respondeu corretamente. Com o mesmo molde de entrada do fluxo e KV F32, o llama-server também errou em microlotes de 1 e 8. Isto mostra sensibilidade à configuração, sem isolar sua causa. A igualdade de tokens não garante a correção das respostas.

Passaram 68 testes Go em cada sistema e 14 testes Python no Windows. O transporte WinRM foi verificado somente na parte local, com inicialização e dois quadros de resposta de 28.680 bytes, sem sessão remota autenticada. O teste com três máquinas físicas segue pendente. Os pacotes recompilaram o gestor e atualizaram o grafo e os agentes, preservando os binários nativos b13801 conferidos contra a 0.7.

### Ensaio matricial posterior à 0.8 · 30 de dezembro de 2026

Protótipos temporários, sem alteração dos executáveis. Em três janelas de 10 s por modo, a mediana de produtos FP32 1024 × 1024 confirmados em grupos de quatro foi 1.536 no i5 e 2.404 no i5 + Ryzen (6 e 4 threads, OpenBLAS 0.3.29). Cada nó já tinha os operandos. O coordenador distribuiu pares distintos de duas coleções de 100 matrizes. Cada nó conferiu uma posição por produto após validar a matriz inicial contra FP64. O coordenador recebeu confirmações. Ao devolver ativações completas em outro teste (64 vetores de largura 2.048), a melhor divisão por SSH levou 12,39 ms com quantização de 8 bits contra 4,08 ms locais em FP32. Reavaliar com cada rede e contar pausas térmicas no tempo real.

O [GGML b13801](https://github.com/ggml-org/llama.cpp/blob/b13801/ggml/src/ggml-cpu/tiled/tiled.cpp#L1112-L1132) habilita um caminho em blocos a partir de oito linhas em operações compatíveis. Nas FFN reais do 14B e 32B, com duas e quatro threads no Ryzen, camadas 0, 11 e 31, dois grupos de quatro venceram oito juntos nos 44 pares. Para 64 entradas na camada zero, grupos de 32 venceram grupos de quatro nos 20 pares. Com 17 e 33 entradas, separar a última linha acelerou as quatro projeções estudadas. No 32B, manter 32 entradas nas duas primeiras projeções e dividir só a última em grupos de quatro reduziu 7,4% na camada 0 (Q2_K) e custou 18,8% a mais na 31 (IQ2_XXS), medianas de cinco repetições. Calibrar por dimensão, projeção, tipo de peso e CPU. Não desativar o caminho globalmente.

O protótipo selecionou blocos de 32, 16, 8, 4, 2 ou 1 para a leitura conforme a quantidade restante. No 0,5B, 12 perguntas em português em ordem alternada entre métodos, duas rodadas, 192 tokens iguais à referência 8/1 e redução mediana pareada de 19% até a primeira emissão. O intervalo dos sete tokens seguintes ficou praticamente igual. No Linux, pausa a 76 °C e retomada a 58 °C. Duas rodadas cruzadas usaram 33 tokens de entrada, quatro de saída e duas threads para comparar quatro blocos de oito (FFN 4 + 4) com um de 32. O tempo total do 14B caiu de 16,48 para 12,65 s sem pausas ou divergência. No 32B, 93,87 para 52,46 s, com dez pausas térmicas somadas nos quatro ensaios. Descontando apenas as pausas, 53,42 para 33,03 s. Um dos oito tokens comparados mudou após “do Brasil.” no primeiro caso. Preservar o controle e verificar saídas antes de incorporar estes tamanhos ao fluxo. Não atribuir o ganho da leitura à geração sequencial.

## Validação de 0.7 · 30 de dezembro de 2026

Testes em CPU no i5-8400 com Windows e no Ryzen 5 3400G com Linux. Usamos seis núcleos no primeiro e dois no segundo para limitar o aquecimento. A versão 0.7 mantém o motor nativo b13801. O empacotamento desta entrega recompilou o gestor e substituiu os scripts, com verificação dos binários nativos contra os pacotes 0.6. Nenhum modelo foi alterado. A campanha inclui a compilação de validação e a final, que acrescentou a exportação de telemetria e a fila adaptativa. O desempenho de cada PC combina sistema, hardware e carga.

| Experimento | Observação | Decisão |
| --- | --- | --- |
| Qwen2.5 0,5B Q4_K_M, fila de 16 consultas de 12 tokens | A verificação e carga caíram de 4,52 s na 0.6 para 2,97 s na 0.7, medianas de quatro aberturas por versão. Após o aquecimento, 56,90 e 57,36 tokens/s respectivamente, 12 lotes por versão. Windows sozinho na 0.7 chegou a 43,79 tokens/s em seis lotes. O par ganhou 31% sobre o Windows nessa carga. A variação de 0,8% entre versões não demonstra ganho sustentado de geração. | Usar réplicas para pedidos independentes. |
| Mesmo GGUF, 24 tokens por resposta, plano fixo com 17 etapas locais e 8 remotas | Geração de 49,63 e 49,77 tokens/s nos dois controles locais, 24,85 no par. Cinco repetições por configuração. Pelo túnel SSH foram 82,52 MB de carga e 4,28 MB nas cinco consultas. | Uma pergunta pequena ficou melhor localmente. |
| Fila de 24 consultas com saídas de 4, 8, 16 e 32 tokens, total de 240 | Mediana de 44,38 tokens/s na dinâmica, 40,87 priorizando longas e 42,59 na adaptativa. A espera mediana por lote foi 2,54 s, 3,57 s e 3,67 s. A adaptativa ainda gastou 2,21 e 2,59 s na calibração de cada abertura. | Deixar a fila dinâmica como padrão. A ordem de chegada muda o resultado. |
| Projeção para 256 tokens de entrada e 32 de saída no Intel | Seis threads venceram a referência de três em ambas as ordens. Em duas rodadas adicionais, seis também venceram cinco, sete e doze. Com seis perguntas reais de validação em cada configuração, os tempos somados foram 11,53 s com três threads e 7,61 s com seis selecionadas. Seis configuradas manualmente somaram 8,03 s. Os textos coincidiram entre os modos e algumas respostas acabaram em 7 tokens. | Começar com uma thread por núcleo. A comparação com três threads é um ajuste de configuração, sem atribuir a diferença à versão. |
| Contexto de 1.024 tokens no 0,5B | Estimativa de KV de 12 MiB em F16 e 9,19 MiB no modo misto. Em cinco entradas com prefixo comum, o texto mudou em uma delas. Com F16, após a primeira consulta a mediana de primeira emissão foi 57,6 ms sem reserva extra e 59,1 ms com 16 MiB. | Manter F16. O comportamento indica reuso na própria vaga mesmo sem a reserva adicional. |
| Uma FFN do Qwen2.5 14B Q4_K_M e do 32B IQ2_XXS no Ryzen | Com oito vetores e 15 medições por modo, o plano 4 + 4 reduziu a mediana de 88,60 para 46,44 ms no 14B e de 207,66 para 125,21 ms no 32B. O erro relativo da partição foi zero diante dos vetores individuais nessa amostra. | No 0,5B com seis threads no Intel, 4 + 4 perdeu 0,89% e o programa manteve o lote inteiro. Aceleração restrita ao bloco FFN isolado. Não corresponde ao tempo de uma resposta do modelo inteiro. |

A fila usa quatro vagas no Windows e três no Linux, com aquecimento antes da medição. A taxa soma os tokens gerados e divide pelo tempo do lote com entrada. As cargas e calibrações ficam separadas. As séries uniformes alternaram as versões e a 0.6 usou um supervisor térmico externo no Linux, com pequeno custo de inicialização possível. Para a fila mista usamos doze repetições da dinâmica e seis de cada alternativa. Os comprimentos estavam em ordem crescente. A amostra não determina qual política vence em todos os cenários.

A proteção no Linux foi exercitada com limites reduzidos de 55 e 52 °C somente no processo de teste. Houve oito pausas, com 49,75 s acumulados, e duas respostas de 48 tokens concluídas. O padrão continua em 82 e 66 °C. A temperatura de controle é uma referência do sensor, sem equivalência garantida com a temperatura interna do chip.

Passaram 65 testes Go em cada sistema, sete testes Python no Windows e a análise estática em Go. Duas séries exportadas com cinco configurações permitiram treinar o estimador offline e ordenar as combinações. São poucas medições para generalizar a precisão da rede. O teste do painel no Chrome validou a leitura integral, o cache misto, o objetivo de duração, a classificação e o download JSONL.

Em uma checagem com três perguntas, a fila adaptativa preservou a ordem e os textos coincidiram com o controle só no Windows. O modelo 0,5B respondeu “Rio de Janeiro” como capital do Brasil. A mesma resposta incorreta apareceu na pergunta isolada em sessão nova no Windows com cache F16. Esse erro não dependeu do uso da rede no ensaio. A qualidade exige validação independente.

## Validação de 0.6

Ensaios em dois computadores físicos, com Ryzen 5 3400G no Linux e Core i5-8400 no Windows. Os ensaios principais utilizaram apenas CPUs com o módulo Haswell do motor b13801. A GPU integrada participou de um controle à parte. A conexão do Linux continuou a 100 Mb/s. O painel usou TLS sobre túnel SSH. A fila e os protótipos usaram os canais de uma sessão SSH, com autenticação por chave. As medições de ambos os PCs incluem o custo da comunicação. Usamos compilações de desenvolvimento de 0.6 e validamos os pacotes finais separadamente. As versões de 0.5 e 0.6 usam os mesmos binários nativos.

### Uma pergunta por vez

As primeiras linhas de cada par usam apenas o Linux. O corte indica etapas no Linux e no Windows. O Linux executou a saída. GGUF no Linux, contexto por consulta de 512, lote e microlote 128, cache KV F16, modo econômico, compressão sem perda, quatro threads no Linux e seis no Windows. Antes das medições, pedimos a capital do Brasil para verificar a carga. Em seguida fizemos três perguntas diferentes, sobre clorofila, arquivos e nuvens, com até 32 tokens, temperatura zero e semente 42. No Qwen3 usamos `/no_think`.

| Modelo e corte | Carga observada | Primeiro texto | Geração em tokens/s | Tempo total por resposta |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5 32B IQ2_XXS · 65 + 0 | 38,1 s | 14,40 s | 1,258 | 39,53 s |
| Qwen2.5 32B IQ2_XXS · 55 + 10 | 116,7 s | 12,80 s | 1,200 | 38,97 s |
| Qwen3 30B A3B IQ2_XXS · 49 + 0 | 12,1 s | 9,04 s | 2,162 | 21,45 s |
| Qwen3 30B A3B IQ2_XXS · 41 + 8 | 127,2 s | 9,11 s | 2,214 | 21,13 s |
| Qwen2.5 14B Q4_K_M · 49 + 0 | 92,2 s | 5,96 s | 3,215 | 15,44 s |
| Qwen2.5 14B Q4_K_M · 41 + 8 | 125,2 s | 4,92 s | 2,964 | 15,43 s |

A carga foi cronometrada uma vez por configuração, com consulta do estado a cada dois segundos. Varia com o cache do sistema e a transferência. As outras colunas mostram medianas separadas. A geração é a taxa informada pelo motor. O primeiro texto é o primeiro trecho visível. O tempo total inclui a leitura da pergunta e a resposta, sem a carga. Para carregar o auxiliar, o 32B transferiu 1,27 GB, o 30B transferiu 1,41 GB e o 14B transferiu 1,38 GB. Houve atividade de disco de outro processo durante o ensaio do 14B. O modelo MoE foi dividido por camadas inteiras, sem rotear especialistas individualmente pela rede. Nenhuma destas medições é um teste de qualidade.

Em alguns testes locais com GGUF grande, demos continuidade ao aviso conservador de RAM sob monitoramento de memória disponível. O Linux tinha espaço para manter pesos mapeados, que o sistema também contabiliza como cache recuperável. A simulação pelos índices reais do Qwen2.5 32B Q4_K_M e do Qwen3 30B A3B Q4_K_M excedeu o orçamento do par com as margens e a carga de trabalho da sessão. Não executamos essas variantes. Os modelos usados nos ensaios foram temporários.

Em outro ensaio, com Qwen2.5 0,5B Q4_K_M, uma consulta e contexto 1024, medimos sete repetições de 32 tokens com entrada. Com 13 etapas no Linux e 12 no Windows, a mediana passou de 30,13 em 0.5 a 31,74 tokens/s em 0.6. O Linux sozinho marcou 34,59 em 0.6, o Windows sozinho marcou 41,51 em uma série separada. Há variação entre rodadas. Comprimir, trocar o corte ou adicionar computadores não garantiu vantagem para uma pergunta.

Com o 0,5B no Windows, a Intel UHD 630 via Vulkan recebeu uma ou três das 25 etapas. A mediana de cinco rodadas foi 22,40 e 19,11 tokens/s, respectivamente. O controle só na CPU antes e depois marcou 43,30 e 41,15. Isso se aplica a essa carga e a essa GPU integrada.

### Reuso de contexto

No Windows, 0,5B, contexto 1024 e seis threads. Alternamos dois textos fixos com uma pergunta diferente no fim de cada um. Cache de respostas desligado. Em quatro séries com o cache extra de prefixos em 0, 64, 64 e 0 MiB, desconsideradas as duas primeiras consultas de cada série, o tempo mediano para o primeiro texto caiu de 1.246,75 para 94,05 ms, com 12 observações por configuração. Esse ensaio de latência limitou a saída a oito tokens.

Repetimos com oito perguntas sobre capitais, limite de 32 tokens e parada normal em todas. Depois das duas primeiras, a espera mediana caiu de 1.197,85 para 90,55 ms. Os oito textos foram idênticos nas duas condições, inclusive dois erros do modelo, Porto para Portugal e Mendoza para a Argentina. A redução se refere à parte comum da entrada com o cache já preenchido. Não se estende automaticamente a prompts inéditos ou à velocidade de geração. Em outro teste, o cache opcional de respostas exatas devolveu Brasília na repetição sem somar tokens gerados.

### Muitas perguntas

- Qwen2.5 0,5B Q4_K_M, fila com um GGUF inteiro por PC. Em duas séries com ordem invertida e cinco repetições cada, o mesmo lote de 16 consultas de 32 tokens, quatro vagas por PC, atingiu medianas de 77,76 tokens/s no Windows, 42,45 no Linux e 106,92 no par. Houve um download simultâneo no Linux. O total de vagas dobrou no teste conjunto. A taxa inclui as entradas, sem carga dos pesos, após aquecimento.
- Controle com o mesmo total de vagas, usando a distribuição final. Com oito vagas e cinco repetições do lote de 16 perguntas, o Windows fez 82,99 tokens/s e o par 105,94 com quatro vagas em cada PC. Com 16 vagas repetimos em duas ordens inversas, cinco vezes por ordem. Com dez vagas no Windows e seis no Linux as medianas foram 118,94 e 120,69 tokens/s. Com todas no Windows foram 88,75 e 88,40. Com oito em cada foram 87,67 e 83,25. Juntando as dez taxas de cada opção, arredondadas pelo terminal, as medianas foram 119,56, 88,58 e 85,35 tokens/s. Dividir 10 + 6 aumentou a vazão em cerca de 35% frente ao Windows e reduziu o tempo do lote em cerca de 26%. No exemplo de JSON da fila, use `"Slots": 10` no Windows e `"Slots": 6` no Linux para reproduzir essa divisão. Medimos o lote após aquecimento. A carga dos processos e a verificação dos arquivos podem superar o ganho em usos curtos. Houve variação na atividade de outros processos no Linux.
- Laboratório no Windows com oito perguntas de 32 tokens. A mediana de três rodadas subiu de 39,78 para 62,54, 73,56 e 90,91 tokens/s com uma, duas, quatro e oito consultas simultâneas. A espera mediana pelo primeiro texto, contada após envio ao motor, subiu de 183 a 964 ms. Aplicar o melhor resultado por vazão confirmou oito vagas.
- Protótipo `estagios`, uma cópia de pesos em uso entre as CPUs, com o GGUF nos dois discos. Teste com duas perguntas, 13 camadas no Linux, 11 no Windows, bloco de entrada 8 e saída de 32 tokens por pergunta. Em sete rodadas alternando a ordem, a execução em série fez 29,59 tokens/s no total, e a sobreposta fez 55,59. Com o mesmo protótipo em cinco rodadas locais, o Windows marcou 40,04 e o Linux 39,05. Com bloco 1, o par passou de 26,76 para 48,88 em cinco repetições. O teste conferiu os 64 tokens em cada rodada. Com perguntas diferentes, devolveu Tokyo e Lisboa. Não comparar essas taxas diretamente com a fila ou o painel, que usam outros contextos, lotes e modos de execução.

### Memória, vetores e comunicação

- Com o 0,5B no Ryzen, a mediana de cinco medições com entrada foi 37,33 tokens/s com quatro núcleos físicos, 23,73 com dois núcleos e SMT e 28,45 com oito threads lógicas. Um teste sintético de leitura não prevê o melhor arranjo para o modelo.
- Em uma busca no Linux com 16 configurações e três medições por opção, o resultado inicial de 33,06 tokens/s passou a 35,77 no vencedor com oito threads de entrada, quatro na geração e afinidade estrita. A rede de controle contribuiu para a ordem dos testes. Não há ensaio isolando sua contribuição. Em outra rodada a mesma estratégia de threads perdeu para quatro núcleos físicos.
- Na FFN da camada zero do 32B IQ2, mediana de 31 amostras com um vetor sintético, o Windows isolado levou 7,03 ms e o Linux 11,55 ms. A divisão em duas metades levou 13,78 ms com transporte FP32, 12,04 ms em FP16 e 12,24 ms em Q8. Os erros relativos em relação à referência integral foram aproximadamente 0,00000031, 0,00325 e 0,01037, respectivamente. A sincronização de cada operação custou mais que a economia de cálculo nessa configuração.
- No Linux, usando uma FFN do 32B e 15 amostras, 16 vetores demoraram 146,68 ms em separado e 109,66 ms em lote. Com oito vetores ocorreu o contrário, 75,91 e 111,63 ms respectivamente. Havia um download em segundo plano. Os tempos são de operações isoladas.
- Em uma segunda série local com o 32B, durante o download do 14B e com variação de carga no Linux, as três perguntas abertas tiveram medianas de 1,179 token/s no controle, 0,778 com o 0,5B como rascunho de até três tokens, 0,851 com antecipação por n-gramas e 0,918 com oito threads de entrada, quatro na geração e afinidade estrita. O rascunho acertou 61 de 94 propostas. As medições adicionais com contagem de números e o aquecimento ficaram fora dessas medianas. Essas opções continuam experimentais.
- Testamos o cache de pesos em duas sessões distintas com a etapa de saída do 0,5B no auxiliar Windows. A primeira carga registrou 145.339.639 bytes e 14,25 s. A segunda, 677.233 bytes e 1,21 s. O conteúdo persistente medido foi de 144.643.072 bytes. A redução de tráfego é específica dessa divisão e dos tensores elegíveis. O cache ficou em diretório temporário exclusivo para os ensaios.
- Com o 0,5B em 18 + 7 etapas e saída no Linux, a compressão sem perda convencional transmitiu 3,22 e 3,21 MB em dois lotes de cinco repetições, ante 4,68 MB antes da compressão por lote. Ajustada a 94 Mb/s, a política adaptativa transmitiu 3,50 e 3,54 MB. As medianas de velocidade por lote variaram entre 28,23 e 32,14 tokens/s, sem vantagem consistente para a política adaptativa.
- Na sonda do pacote final, a latência média por acesso dependente, usando a mediana de cinco amostras, variou de 1,59 ns em 16 KiB até 109,76 ns em 64 MiB no Ryzen. No i5, foi de 1,86 a 82,86 ns nos mesmos tamanhos. As taxas de leitura paralela em 64 MiB foram 21,32 GiB/s e 22,96 GiB/s, respectivamente. Esses indicadores não representam os limites do barramento físico.

### Verificação da distribuição

As 59 verificações de Go passaram nos dois sistemas, assim como a análise estática. O painel foi verificado no Edge em 390 e 1280 pixels. Validamos as duas ferramentas de leitura do MCP por stdio, os comandos de laboratório e os binários do motor dos pacotes. A versão é experimental. O ensaio não abrange produção, 20 máquinas físicas, alteração de firmware, modificações do kernel nem medição de energia em watts.

## Validação de 0.5

Em 29/12/2026, o coordenador Linux com Ryzen 5 3400G e o auxiliar Windows com Core i5-8400 usaram somente as CPUs, com quatro e seis threads respectivamente, TLS sobre encaminhamento SSH. Ambos carregaram o módulo de CPU Haswell. O teste principal usou Qwen2.5 Instruct 0,5B Q4_K_M com 13 etapas no coordenador, incluindo a saída, e 12 no auxiliar. Contexto 1024, cache F16, lote e microlote 128, modo econômico, uma consulta por vez. A taxa inclui o processamento da entrada e exclui a carga do modelo.

| Configuração | Repetições de 32 tokens | Mediana em tokens/s | Tráfego RPC total nas repetições |
| --- | ---: | ---: | ---: |
| Linux local | 7 | 37,63 | 0 |
| Dois PCs, sem compressão | 14 | 28,68 | 15.144.696 bytes |
| Dois PCs, com compressão | 14 | 32,28 | 9.209.612 bytes |

Foram duas séries distribuídas com sete repetições de cada configuração após aquecimento, em ordens opostas. Na primeira série, a versão com compressão foi testada antes e alcançou 32,91 tokens/s contra 28,82 sem compressão. Na segunda série, foi testada depois e alcançou 32,22 contra 27,98. No conjunto, a economia foi de 39,2% dos bytes das pontes e a mediana subiu 12,5% frente ao mesmo plano distribuído sem compressão. Uma resposta de 48 tokens foi idêntica nas duas modalidades. As medições descrevem esta carga e podem variar em outras redes e modelos.

Outros ensaios, com três repetições de 24 tokens por consulta e aquecimento, em CPUs nos mesmos dois PCs, sem compressão.

- Duas consultas com o 0,5B atingiram 26,71 tokens/s em fila, 35,56 com lote contínuo e uma cópia e 35,11 com duas cópias. As duas cópias levaram 22,9 s para carregar, contra 11,6 s com uma.
- No Qwen2.5 Instruct 1,5B Q4_K_M, o rascunho 0,5B com até três propostas teve 33 tokens aceitos em 102 propostos. A mediana caiu de 10,53 para 6,67 tokens/s. A opção fica desligada por padrão. Outro ensaio de conversa, com uma pergunta diferente, teve 33 aceitos em 41 propostos.
- No 0,5B, reorganizar os pesos no modo econômico deu 24,84 tokens/s ante 24,31 na mesma série. A diferença é pequena diante da variação das amostras.

No teste adaptativo final, as duas primeiras configurações mantiveram 18 etapas no Linux e 7 no Windows. A previsão pelo tempo e pela latência sugeriu testar 11 e 14. O laboratório mediu as três opções e recarregou a mais rápida, com 18 e 7 e compressão. As 40 verificações automatizadas e a análise estática passaram nos dois sistemas. No Windows, o painel foi testado no Edge com larguras de 390 e 1280 pixels, três perguntas em duas instâncias e comparação da reorganização de pesos.

Os resultados de 14B e 32B abaixo pertencem à versão 0.4. Os ensaios de 0.5 não estabelecem ganhos nesses modelos.

## Validação de 0.4

Ensaios de 29/12/2026 em **dois computadores físicos**. O coordenador Ubuntu 24.04 usou um Ryzen 5 3400G e o auxiliar Windows 10 um Core i5-8400. A conexão direta ao TCP 49327 expirou. O teste usou encaminhamento local por SSH e manteve o TLS da aplicação. A interface Ethernet do coordenador indicou 100 Mb/s. O Linux precisou de libgomp1, extraída apenas no ambiente temporário. A GPU Intel UHD 630 foi testada separadamente no modelo pequeno.

### Execução de modelos maiores

- Qwen2.5 32B Instruct IQ2_XXS de 9.028.250.496 bytes, SHA-256 conferido. Contexto 512, cache F16, modo econômico, saída no coordenador. O motor confirmou 36 etapas no Linux com quatro threads e 29 no Windows com seis. A carga levou aproximadamente 413 s, com 3,70 GB registrados na ponte do auxiliar. Houve tráfego de inferência em cada consulta. O tempo até o primeiro texto variou de 10,1 a 13,0 s. Respondeu Brasília, calculou 13 × 7 como 91 e explicou a clorofila em 37 tokens. A última resposta levou 39,68 s incluindo a entrada. O motor indicou 1,22 tokens/s na geração.
- Qwen2.5 14B Instruct Q4_K_M de 8.988.110.976 bytes, SHA-256 conferido. Mesmos computadores, contexto 512, cache F16, modo econômico, saída no coordenador e uma consulta por vez. Foram 27 etapas no Linux e 22 no Windows. A carga levou 384 s, com 3,65 GB registrados na ponte. Respondeu Brasília e 91. A explicação sobre a clorofila teve 39 tokens, 3,96 s até o primeiro texto, 17,55 s no total e 2,80 tokens/s durante a geração.
- Qwen2.5 7B Q4_K_M no Windows local, contexto 512 e cache Q8, com aviso de margem baixa. A mediana de três repetições com oito tokens foi 2,79 tokens/s com seis threads e 2,03 com três. A explicação sobre a clorofila levou 8,24 s para 37 tokens. Rodou com memória disponível abaixo da margem conservadora.
- Qwen2.5 32B Q4_K_M de 19,85 GB foi apenas simulado pelo índice real. Com três CPUs hipotéticas e 12, 10 e 10 GiB de RAM livre, contexto 2048 e F16, a previsão ficou dentro da margem. Não foi executado em três PCs. Também não houve comparação do 32B IQ2_XXS isolado em cada PC.

### Comparações curtas com Qwen2.5 0,5B

Com uma consulta por vez, 12 tokens por repetição e três repetições, o teste de 13 etapas no Linux e 12 no Windows teve mediana de 7,95 tokens/s com saída remota e 14,01 com saída local. Na ordem inversa, 13,18 com saída local e 6,93 com saída remota. Os contadores registraram 24.085.212 bytes por conjunto de três repetições com saída remota e 2.415.132 com saída local. Os totais excluem a carga dos pesos. Havia download de outro modelo no coordenador.

Com as mesmas duas entradas, 12 tokens por consulta e quatro repetições, estas foram as medianas em tokens/s do lote.

| Configuração | Em fila | Em paralelo |
| --- | ---: | ---: |
| Windows, CPU | 32,01 | 47,49 |
| Linux, CPU | 22,11 | 25,24 |
| Linux e Windows, CPUs, saída local | 13,66 | 19,19 |

No i5, com cache Q4 e 16 tokens de saída, seis threads alcançaram 37,47 tokens/s e 384 chegaram a 1,88. A escolha do cache Q4 também resultou em resposta incorreta à pergunta sobre a capital. No Ryzen com SMT disponível, F16 e quatro repetições de 16 tokens, quatro threads alcançaram 26,37 tokens/s, oito chegaram a 21,71 e dezesseis a 16,66. O melhor número de threads pode mudar com o modelo.

Em uma execução adicional de seis configurações com duas repetições curtas de oito tokens, o laboratório manteve os dois computadores ativos e escolheu 24 blocos no Windows e a saída no coordenador Linux. A mediana desse arranjo foi 16,04 tokens/s. A confirmação ocorreu depois de recarregar o plano e gerar uma resposta. Não compare essa taxa diretamente à rodada de 12 tokens.

O ensaio misto confirmou nove etapas na CPU Linux, nove na CPU Windows e sete na GPU integrada Windows. Com a desconexão intencional do auxiliar após uma resposta, o coordenador recuperou as 25 etapas e respondeu de novo. Foi possível simular, otimizar, carregar, consultar, descarregar e reaplicar uma configuração pelo navegador. As abas foram conferidas a 375 e 1280 pixels de largura.

No gestor, 31 testes passaram no Windows e no Linux. A análise estática `go vet` passou nos dois alvos. Entre os testes, 300 combinações de tamanhos, orçamentos e tempos para três dispositivos foram comparadas com a enumeração de todas as divisões válidas.

Os pacotes de 0.4 reutilizam os componentes nativos verificados de 0.3. O gerenciador, o painel incorporado e o guia do Linux foram atualizados.

Os ensaios são curtos, com máquinas em uso, e não medem qualidade geral, energia, estabilidade prolongada, desempenho de produção ou ganho universal. Permanecem sem validação física a rede de três ou mais PCs, o uso de nuvem, GPUs dedicadas e o teto do agendador.

## Validação de 0.3

Em 29/12/2026, 17 testes passaram no Windows e 17 no Linux. O Qwen2.5 0,5B gerou texto no Windows 10 com CPU e Intel UHD 630 na mesma carga. O coordenador Ubuntu 24.04 em WSL2 usou CPU e GPU de um auxiliar Windows e ativou um auxiliar de reserva durante um lote. Em outro ensaio, um coordenador e 17 auxiliares Linux em rede virtual executaram um modelo com tráfego de inferência nos 17 canais. Os testes usaram um computador físico.

O sentido direto de um agente Linux em WSL2 para o coordenador Windows neste PC apresentou tempo limite em TCP 49327. A causa não foi confirmada. Nenhuma regra de firewall foi alterada. Para repetir o cenário misto validado, use o Linux como coordenador. O agente de nuvem foi exercitado em rede virtual com limites de CPU configurados. Após a perda da interface de rede do agente, o coordenador recuperou o modelo e respondeu sozinho. Quando a interface voltou, o agente reconectou em espera. Permanecem pendentes uma nuvem real, três ou mais máquinas físicas, múltiplas GPUs reais na mesma máquina, placas dedicadas, Vulkan no Linux, SMT físico, modelos grandes e o teto de 128 dispositivos em carga.
