# Trio IA • O que aprendemos da versão 0.1 à 0.6

**Registro de pesquisa para a próxima rodada.** Revisão dos testes de 29/12/2026, do histórico de desenvolvimento e do código da 0.6. Os números abaixo vêm dos ensaios já realizados. Os cálculos derivados servem para escolher experimentos. Esta revisão não executou novas inferências.

[Decisões](#decisões-para-os-dois-pcs) · [1. Histórico](#1-histórico-e-força-das-evidências) · [2. Resposta individual](#2-por-que-o-par-começa-antes-e-termina-quase-junto) · [3. Rede e caches](#3-o-que-a-rede-explica-e-o-que-ela-não-explica) · [4. Paralelismo](#4-onde-o-trabalho-paralelo-realmente-apareceu)

[5. Hardware](#5-por-que-parte-do-hardware-ficou-mais-lenta) · [6. Matrizes](#6-por-que-dividir-uma-multiplicação-perdeu-para-o-windows-sozinho) · [7. Previsão](#7-por-que-prever-tokens-ou-configurações-nem-sempre-ajudou) · [8. Qualidade](#8-respostas-incorretas-exigem-um-teste-separado) · [9. Próximos testes](#9-plano-de-repetição-por-ordem-de-decisão)

## Decisões para os dois PCs

| Necessidade | O que eu usaria hoje | Evidência e limite |
|---|---|---|
| Uma resposta longa, modelo que cabe localmente | Começar pela CPU do melhor PC que comporta o modelo | Dividir a geração do 14B e do 32B deixou cada token mais demorado. Para esses modelos, o controle individual disponível é o Linux. |
| Várias pessoas, modelo que cabe inteiro em cada PC | Uma cópia por PC e fila comum. Para o 0,5B, começar com dez vagas no Windows e seis no Linux | Ganho de 35% em 16 perguntas curtas. A proporção deve mudar conforme o modelo e a demanda. |
| Duas perguntas, pesos divididos entre as CPUs | Desenvolver a sobreposição dos estágios | O protótipo validou os tokens de referência do 0,5B. Ainda faltam contextos longos, outros modelos e comparação com o melhor motor local em lote. |
| Perguntas sobre os mesmos documentos | Manter o início das entradas estável e testar o cache de prefixos | Cerca de 92% menos espera após aquecimento no teste do 0,5B. |
| Recargas frequentes | Reter os pesos elegíveis no auxiliar quando autorizado e conferir espaço | A repetição do mesmo trecho transferiu 99,5% menos bytes. |
| Modelo que exige somar memória | Planejar por tamanho real de cada etapa e medir residência em RAM | A distribuição funciona. Ainda falta demonstrar um modelo utilizável no par que os dois PCs isolados não consigam sustentar sob o mesmo critério. |

**Minha prioridade é medir separadamente o que acontece antes do primeiro texto e entre os tokens seguintes.** A mudança que mais ajuda alguém lendo um documento pode atrapalhar quem pede uma resposta longa. Para muitos usuários, também importa quanto tempo cada um espera na fila.

## 1. Histórico e força das evidências

| Versão | O que foi aprendido | Onde a evidência termina |
|---|---|---|
| 0.1 | O [primeiro cliente Windows](src/App.cs) e o [plano de inferência](src/Inference.cs) organizavam uma CPU local e dois auxiliares. | O código preserva a arquitetura. Não há série comparável de velocidade de três PCs físicos. |
| 0.2 | No histórico da conversa, o 0,5B fez 18,02 tokens/s na CPU local, 17,18 em duas CPUs virtuais, 16,03 com quatro participantes, 7,56 em CPU remota com GPU integrada e 1,71 na GPU integrada. | Mesmo hardware físico compartilhado e configurações diferentes. Não usar essas taxas para calcular evolução percentual até a 0.6. |
| [0.3](README.md#validação-de-03) | Funcionaram CPU e GPU juntas, reserva, recuperação e 17 canais de inferência remotos com um coordenador. | Era um PC físico. O cenário de nuvem também era virtual. O tempo limite em uma direção da conexão não revelou a causa. |
| [0.4](README.md#validação-de-04) | Duas máquinas físicas executaram 14B Q4 e 32B IQ2. A recuperação também funcionou com um modelo pequeno. Saída local reduziu tráfego. | Cortes diferentes dos usados depois. O 32B Q4 foi simulado. O 7B Q4 local no Windows teve margem baixa e ensaio curto. |
| [0.5](README.md#validação-de-05) | Isolamos o benefício da compressão convencional e do lote contínuo. A primeira previsão de redistribuição perdeu para o plano inicial medido. | No 0,5B, a compressão melhorou o par, mas o Linux sozinho ainda foi mais rápido nessa consulta. |
| [0.6](README.md#validação-de-06) | Medimos controles locais dos modelos grandes, fila, sobreposição, caches, FFN, especulação e busca automática. | Dois PCs físicos, poucas perguntas grandes, atividade de fundo variável. Não há validação de 20 PCs, produção, GPU dedicada, energia ou nuvem real. |

**Ambiente físico.** Windows 10 com i5-8400, seis núcleos e seis processadores lógicos, 12 GB de RAM em módulos de 8 e 4 GB e Intel UHD 630. Ubuntu 24.04 com Ryzen 5 3400G, quatro núcleos e oito processadores lógicos, 16 GB instalados e cerca de 13,5 GiB visíveis no sistema. Nos testes principais do painel, Linux coordenou e Windows auxiliou. O enlace Linux negociou 100 Mb/s. A medição anterior por SSH registrou 91,83 a 94,35 Mb/s e latência mediana de 0,41 ms. O painel usou TLS sobre túnel SSH. Fila e protótipos usaram SSH. A velocidade útil medida serve como referência aproximada, não como relógio de cada requisição.

**Três caminhos de execução.** No painel, um token atravessa os trechos do modelo em ordem. Na fila, cada computador carrega um modelo completo e executa perguntas próprias. No protótipo de estágios, cada máquina calcula um trecho das duas perguntas alternadas. Os dois discos contêm o mesmo GGUF, mas cada processo usa os pesos do seu trecho. Comparar percentuais entre esses caminhos exige igualar as entradas, o contexto, a precisão, o número de consultas e o método de cronometragem.

**O número da versão não explica sozinho a diferença.** O mesmo motor nativo b13801 foi usado na 0.5 e na 0.6. Em uma comparação com corte 13 + 12, a mediana com entrada subiu de 30,13 para 31,74 tokens/s. Em outra série, a própria 0.5 com compressão chegou a 32,28. Não há evidência de ganho geral entre versões. No 14B, comparar diretamente os 2,80 tokens/s da 0.4 aos 2,964 da 0.6 também confundiria uma resposta de 39 tokens e 22 etapas remotas com três respostas de até 32 tokens e oito etapas remotas.

## 2. Por que o par começa antes e termina quase junto?

Os [ensaios com os modelos grandes](README.md#uma-pergunta-por-vez) tiveram uma pergunta de aquecimento e três perguntas abertas, com até 32 tokens de saída, contexto 512, cache KV F16, temperatura zero e semente 42. Na tabela, cada seta vai do Linux sozinho para os dois PCs. O corte conta etapas no Linux e no Windows, incluindo a saída no coordenador.

| Modelo e corte | Primeiro texto | Geração em tokens/s | Total por resposta | Diferença por token na geração |
|---|---:|---:|---:|---:|
| Qwen2.5 14B Q4, 41 + 8 | 5,96 → 4,92 s | 3,215 → 2,964 | 15,44 → 15,43 s | +26,3 ms |
| Qwen2.5 32B IQ2, 55 + 10 | 14,40 → 12,80 s | 1,258 → 1,200 | 39,53 → 38,97 s | +38,4 ms |
| Qwen3 30B A3B IQ2, 41 + 8 | 9,04 → 9,11 s | 2,162 → 2,214 | 21,45 → 21,13 s | −10,9 ms |

**Mecanismo.** Na leitura da pergunta, o motor dispõe de vários tokens conhecidos e pode agrupá-los. Na geração comum, precisa do token selecionado para começar o passo seguinte. Com uma pergunta e camadas inteiras em sequência, o percurso inclui o cálculo no Linux, a ida ao Windows, o trecho remoto, a volta e a saída local. A outra CPU pode ficar esperando. O [estudo Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal) descreve a diferença entre essas fases. Os números acima são do Trio IA.

**O que ficou sem explicação isolada.** A espera até o primeiro texto inclui preparação, execução e entrega do primeiro conteúdo visível. Não temos tempo exclusivo por etapa da entrada nessas três perguntas. O Windows pode ter processado bem parte da entrada, mas aquecimento, estado dos caches, ordem local antes do par e carga de fundo também mudaram. O 14B coincidiu com atividade externa de disco. Três perguntas distintas não substituem repetições da mesma pergunta. Essas medianas não demonstram que distribuir sempre acelera a entrada.

**Hipótese quantitativa para repetir.** O custo adicional aproximado por token é `1 / taxa do par − 1 / taxa local`. No 14B, a folga inicial de 1,04 s dividida por 0,0263 s dá cerca de 39,5 tokens adicionais. No 32B, 1,60 s divididos por 0,0384 s dão 41,6. Se as taxas persistirem, respostas perto de 40 tokens adicionais podem inverter a vantagem inicial. As colunas são medianas independentes, e o primeiro conteúdo visível pode agrupar tokens. Esse cruzamento é uma previsão de teste, sem precisão de um token. Medir diretamente 16, 32, 48, 64, 128 e 256 tokens com as mesmas entradas.

**Por que mais memória pode ajudar mesmo sem acelerar.** Modelos IQ2 comprimem muito os pesos. O 32B IQ2 de 9,03 GB coube no Linux sob monitoramento. O 14B Q4 de 8,99 GB tem quase o mesmo tamanho em disco, apesar da diferença de parâmetros. O 30B IQ2 de 8,15 GB também rodou sozinho. O painel usa `mmap` e [margens para pesos e contexto](gestor/memoria.go). O Linux contabiliza parte do cache recuperável em [MemAvailable](https://docs.kernel.org/filesystems/proc.html). Nem a abertura bem-sucedida do modelo nem a quantidade de swap em uso ou de RAM disponível revelam, isoladamente, quantas páginas dos pesos ficaram residentes. Os índices do 32B Q4 e do 30B Q4 excederam a margem do par. Não houve execução dessas variantes.

**Por que o MoE não resolveu a velocidade.** A [ficha do Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) informa 30,5 bilhões de parâmetros totais, 3,3 bilhões ativados e oito especialistas ativos. A divisão utilizada manteve juntos os especialistas de cada camada. Os PCs ainda precisam atravessar as camadas em ordem. Não testamos roteamento de especialistas entre máquinas. A diferença de 2,4% na geração é pequena frente à variação das três perguntas. Medir a frequência de seleção, custo por camada e localização dos especialistas antes de propor outra divisão. Comparar modelos densos e MoE também exige medir qualidade e usar instruções de conversa equivalentes.

## 3. O que a rede explica e o que ela não explica

### Carregamento e geração

Na 0.4, o 32B enviou 3,70 GB e carregou em cerca de 413 s com 29 etapas no auxiliar. Na 0.6, enviou 1,27 GB e carregou em 116,7 s com dez etapas remotas. A redução do trecho explica grande parte da diminuição dos bytes. A comparação também mistura cache de arquivos, disco e configuração. Não atribuir o tempo poupado integralmente à mudança de versão.

Um cálculo com o 14B mostra onde a rede pesa. O contador da ponte registrou aproximadamente 1,38 GB na carga e de 2,68 a 2,75 MB por pergunta de 32 tokens na rodada distribuída. Estes últimos números vêm da saída do ensaio no histórico da sessão. A 94 Mb/s, dividir os bits pela taxa dá cerca de **117 s de transferência equivalente na carga** de 125,2 s e **0,23 s por pergunta** de aproximadamente 15,4 s. É uma conta de volume, sem cabeçalhos externos, espera entre mensagens, disputa pela rede ou sobreposição. Não mede o tempo real bloqueado. A banda é uma explicação forte para a carga. Na geração, faltam contagens de trocas, espera de cada uma e tempo de cálculo. Um cabo mais rápido pode reduzir a carga de forma muito mais perceptível que o tempo por token.

Para reproduzir a estimativa do 14B, o contador em [painel.go](gestor/painel.go) subtrai o acumulado no início de cada lote. Os valores observados foram 1.376.560.076 bytes na carga e 2.751.510, 2.676.021 e 2.708.685 bytes nos três lotes de uma pergunta. Multiplicar os bytes por oito e dividir por 94.000.000 resulta em 117,15 s para carregar e 0,231 s para a pergunta mediana. A redução do volume tem retorno diferente em cada fase.

### Saída local

Com o 0,5B na 0.4, a saída remota movimentou 24.085.212 bytes contra 2.415.132 na saída local em três respostas de 12 tokens. A diferença foi **601.947 bytes por token de saída**, em média. O [protótipo desse GGUF](gestor/pipeline_qwen.py) usa 151.936 posições no vocabulário e largura interna 896. Em FP32, a diferença entre esses dois vetores seria 604.160 bytes. A proximidade dos valores sustenta a explicação de que a saída local evita transportar as pontuações do vocabulário completo. O [gerenciador](gestor/motor.go) ainda cria um processo RPC local para a projeção final. O custo desse processo pode importar em redes mais rápidas. A inferência de 0.4 tinha um download concorrente. Repetir a comparação com e sem carga externa.

### Compressão convencional e adaptativa

A versão 0.5 comparou o mesmo corte em duas ordens. A compressão sem perda reduziu o tráfego de 15,14 para 9,21 MB e aumentou a taxa de 28,68 para 32,28 tokens/s. O controle Linux marcou 37,63. Havia bytes suficientes para que a economia de transporte compensasse o processamento adicional naquela configuração.

Na 0.6, a [política adaptativa](gestor/compressao.go) mede o custo de codificar um bloco, estima a economia com a taxa informada e pode pular sete blocos da mesma classe. Um bloco pouco compressível pode fazer o emissor pular outros vantajosos. A decisão não mede o custo completo do receptor ou a espera do outro PC. Com 94 Mb/s informados e outro corte, a política adaptativa enviou 3,50 a 3,54 MB por série contra 3,21 a 3,22 MB da convencional. A velocidade variou nas duas direções. Falta classificar os blocos por conteúdo, contar decisões e medir codificação, espera e decodificação separadamente.

### Cache de pesos, de prefixos e de respostas

- **Pesos.** Ao repetir o mesmo trecho de saída no auxiliar, o tráfego caiu de 145,34 para 0,68 MB e a carga de 14,25 para 1,21 s. O [cache persistente](gestor/cache_disco.go) permite ao servidor nativo reutilizar tensores elegíveis. A queda dos bytes é evidência direta. O tempo inclui também o aquecimento do disco. Repetir sem cache persistente e com o mesmo disco já aquecido, depois mudar o corte e medir quantos pesos ainda são reaproveitados.
- **Prefixos.** Dois documentos alternados voltavam a aparecer com outra pergunta no fim. O [cache adicional de 64 MiB](gestor/otimizacoes.go) permitiu aproveitar cálculos das partes iniciais. Em quatro séries, a mediana após aquecimento caiu de 1.246,75 para 94,05 ms. Com respostas completas, de 1.197,85 para 90,55 ms. O efeito se concentra na entrada comum. Repetir mudando o começo, o meio e o fim e depois exceder o espaço do cache. Medir tokens de entrada realmente recalculados.
- **Respostas.** A [memória de respostas exatas](gestor/fases.go) pode devolver texto já concluído com zero tokens novos. É útil para uma repetição idêntica. Desativar em medições de inferência. Resposta rápida por reutilização não equivale a gerar mais tokens por segundo.

## 4. Onde o trabalho paralelo realmente apareceu

### Uma réplica em cada PC e a fila de consultas

A [fila](gestor/fila.go) envia perguntas independentes, uma por vaga, em rodízio. Quando uma resposta chega, o coordenador pode ocupar aquela vaga novamente. A duração de um lote depende do último PC a terminar. Se uma máquina termina cedo e as perguntas restantes já foram atribuídas à outra, ela não consegue adiantar as respostas em andamento.

| Vagas no Windows e no Linux | Mediana para 16 perguntas de 32 tokens | Tempo aproximado para os 512 tokens |
|---|---:|---:|
| 16 e 0 | 88,58 tokens/s | 5,78 s |
| 8 e 8 | 85,35 tokens/s | 6,00 s |
| 10 e 6 | 119,56 tokens/s | 4,28 s |

Cada configuração teve dez repetições em duas ordens. O ganho de 35% em taxa equivale a reduzir em aproximadamente 26% o tempo desse lote aquecido. O custo para iniciar os processos, verificar os arquivos e carregar os modelos fica fora do cronômetro.

**Por que 10 e 6 é plausível.** Em outra série, com quatro vagas por PC, Windows e Linux fizeram individualmente 77,76 e 42,45 tokens/s. A participação do Windows na soma dessas taxas é 64,7%, perto das dez vagas em 16, ou 62,5%. A série tinha um download simultâneo, e a taxa individual varia com as vagas. É uma pista para iniciar a busca. As duas máquinas têm seis e quatro núcleos físicos, mas o teste não demonstra que basta contar núcleos.

**O que esse teste realmente isolou.** Dezesseis trabalhos ocuparam as 16 vagas na primeira distribuição. Não havia uma 17ª pergunta para aproveitar uma vaga liberada. O ensaio com oito vagas totais teve redistribuição e chegou a 105,94 tokens/s no par contra 82,99 no Windows, mas também mudou o conjunto de CPUs. Para medir o benefício do agendamento dinâmico, comparar as mesmas máquinas com fila fixa e dinâmica, demanda maior que o número de vagas e trabalhos de tamanhos variados. Registrar hora da última resposta por PC e tempo ocioso enquanto o outro ainda trabalha.

### Dois estágios de uma mesma cópia distribuída

No [protótipo](gestor/pipeline_qwen.py), depois que o Windows recebe a ativação de A, solicita ao Linux o próximo bloco de B **antes** de terminar o cálculo de A. Isso cria trabalho útil durante uma espera. A próxima etapa de uma pergunta isolada ainda depende do resultado anterior dela.

Com 13 camadas no Linux e 11 no Windows, duas entradas, bloco 8 e sete rodadas em ordem alternada, o total passou de 29,59 para 55,59 tokens/s, ganho de 87,9% no par. O Windows sozinho marcou 40,04 e o Linux 39,05 no mesmo protótipo. Com bloco 1, o par passou de 26,76 para 48,88. O ganho nas duas configurações reforça o papel da sobreposição. Houve conferência dos 64 tokens de cada rodada contra a referência do respectivo microlote.

**Limite importante.** O caminho local desse protótipo alterna as perguntas. Ele não reúne os dois tokens de geração em uma única multiplicação em lote. O motor do painel oferece lote contínuo. Antes de afirmar que a nova arquitetura vence a melhor execução local, repetir contra esse controle com as mesmas entradas, política de parada, precisão e contagem de tokens. O protótipo atual tem dois contextos de 64 posições e só aceita o GGUF específico do 0,5B. Expandir primeiro para um segundo modelo pequeno e depois para o 14B e o 32B.

### Por que atender mais gente pode piorar a espera

No Windows, ao passar de uma para oito vagas, o laboratório subiu de 39,78 para 90,91 tokens/s no lote de oito perguntas. A mediana até o primeiro texto depois do envio ao motor subiu de 183 para 964 ms. O motor pode compartilhar a leitura de pesos entre entradas. Cada pessoa também passa a dividir tempo de cálculo com as outras.

O [laboratório](gestor/otimizador.go) cronometra a chamada individual depois de obter uma vaga. A espera no gerenciador fica fora do indicador individual. Quem está em oitavo lugar na fila pode demorar muito para ver o primeiro texto, mesmo com uma mediana interna baixa. O cronômetro do lote mede o conjunto. No [painel](gestor/painel.go), uma recarga preventiva também pode acontecer antes de iniciar o relógio do lote. Medir desde a chegada ao gerenciador, incluindo fila e recargas, e guardar em separado o tempo no motor.

Na 0.5, duas perguntas no mesmo par fizeram 26,71 tokens/s em fila, 35,56 com lote contínuo e 35,11 com duas cópias distribuídas. A carga subiu de 11,6 para 22,9 s com duas cópias. O [modo duplo](gestor/otimizacoes.go) reparte threads e IDs entre dois servidores e duplica os contextos. Os servidores ainda usam as mesmas CPUs e a mesma RAM. Isso é diferente de manter uma réplica integral em cada computador sem transferir ativações pela rede.

## 5. Por que parte do hardware ficou mais lenta

### Threads, SMT, afinidade e memória

- **Excesso de threads.** No i5 com cache KV Q4, seis threads renderam 37,47 tokens/s e 384 renderam 1,88. São até 64 threads de cálculo disputando cada um dos seis processadores lógicos. Quando todas têm trabalho, uma equipe grande pode gastar mais tempo alternando tarefas, aguardando barreiras e recarregando dados. A queda foi medida. A parcela de cada mecanismo exige contadores de escalonamento, espera e cache. Não repetiria a busca extrema como estratégia de aceleração.
- **SMT no Ryzen.** O teste sintético anterior favoreceu quatro threads em dois núcleos físicos. Na inferência do 0,5B elas fizeram 23,73 tokens/s, contra 37,33 em quatro núcleos físicos e 28,45 com oito threads lógicas. O teste sintético percorre dados. A inferência combina operações quantizadas, vetores, reduções e sincronização. Os irmãos lógicos compartilham recursos do núcleo. Mais acessos simultâneos podem ajudar a leitura sem melhorar essas outras operações. Usar quatro núcleos físicos como referência inicial, com SMT opcional.
- **Oito threads na entrada e quatro na geração.** Venceu uma busca e perdeu em outras rodadas. Essa opção alterou também a afinidade e o acesso aos IDs com SMT em parte das comparações. O [controle de fases](gestor/fases.go) fornece a mesma máscara às duas equipes quando há fixação estrita. O RPC remoto mantém um número único de threads. Ainda não reservamos de forma independente núcleos para cálculo, preparação e comunicação. Comparar 4/4, 8/4, 4/8 e 8/8 com a mesma máscara permitida, em seguida variar a fixação. Conferir em quais IDs cada equipe realmente rodou.
- **Custo da memória.** A [sonda](gestor/sondas.go) registrou 21,32 GiB/s de leitura paralela no Ryzen e 22,96 GiB/s no i5. O custo de acessos dependentes entre 16 KiB e 64 MiB cresceu de 1,59 para 109,76 ns no Ryzen e de 1,86 para 82,86 ns no i5. O padrão aleatório também mede tradução de endereços e custo do laço. Isso não identifica, por si só, a causa de uma resposta lenta. Comparar ciclos, instruções, faltas de cache e leituras de disco **por token** na mesma inferência.
- **Vetorização, blocos e reorganização.** Os dois PCs carregaram o módulo Haswell. Não houve controle equivalente sem vetorização. Na 0.5, reorganizar pesos fez 24,84 contra 24,31 tokens/s. Confirmar primeiro se os tensores usados foram de fato reorganizados. Em uma FFN do 32B, 16 entradas juntas levaram 109,66 contra 146,68 ms em separado, mas oito juntas levaram 111,63 contra 75,91 ms. Pode haver uma troca de rotina matemática ou de bloco interno, além de ruído de carga. Testar tamanhos vizinhos, rastrear a rotina escolhida e comparar os erros numéricos. A coincidência entre oito e 16 tempos em lote é uma pista, não uma identificação da causa.

### CPU e Intel UHD 630

No 0,5B, o controle em CPU marcou 43,30 antes e 41,15 tokens/s depois. Enviar só a saída para a GPU deu 22,40 e enviar três etapas deu 19,11. Há pelo menos três fatores misturados.

1. A GPU integrada usa a [memória do sistema](https://www.intel.com/content/www/us/en/support/articles/000020962/graphics.html). Não adiciona outro banco independente de memória para o modelo.
2. No [caminho misto](gestor/motor.go), o programa abre um processo RPC local para a GPU. Há transferência de dados, execução pelo driver e sincronização, mesmo sem cabo de rede.
3. A saída é uma projeção sobre o vocabulário inteiro. Uma etapa de saída e uma camada intermediária não representam o mesmo trabalho. Uma operação pequena ou isolada pode não amortizar o custo de despacho.

O resultado justifica começar com a CPU neste PC. Para localizar a perda, comparar CPU direta e CPU via RPC local, depois GPU direta e GPU via RPC com a mesma operação. Variar lote e quantidade de etapas. Só depois avaliar uma tarefa auxiliar independente. O teste não permite julgar GPUs dedicadas ou Vulkan no Linux.

## 6. Por que dividir uma multiplicação perdeu para o Windows sozinho

A [sonda de matrizes](gestor/laboratorio_ffn.py) divide a rede interna de uma camada, chamada FFN. O Linux calcula sua fatia, o Windows calcula a outra e soma os resultados. A operação só termina quando **as duas partes** chegam. O teste usou a primeira camada do 32B IQ2, um vetor sintético e 31 amostras por configuração.

| Configuração | Tempo mediano | Erro relativo aproximado |
|---|---:|---:|
| Windows inteiro | 7,03 ms | Referência local conferida |
| Linux inteiro | 11,55 ms | Referência integral |
| Divisão 50/50, transporte FP32 | 13,78 ms | 0,00000031 |
| Divisão 50/50, transporte FP16 | 12,04 ms | 0,00325 |
| Divisão 50/50, transporte Q8 | 12,24 ms | 0,01037 |

**A conta que muda a prioridade.** Se o tempo fosse proporcional ao tamanho da fatia, metade do trabalho no Linux levaria 5,77 ms. Para superar os 7,03 ms do Windows, restariam cerca de 1,25 ms para todo o custo adicional no percurso remoto. Em FP16, cada direção envia 5.120 valores de dois bytes. Os 20.480 bytes de ida e volta exigiriam cerca de 1,74 ms a 94 Mb/s, antes de considerar latência, preparo e soma. O servidor dessa sonda precisa receber o vetor antes de iniciar a operação. Sob essa hipótese linear, a própria escolha 50/50 já parte em desvantagem. Medir a fatia Linux diretamente é essencial, pois o custo real não precisa ser linear.

**Por que Q8 não ganhou de FP16.** Q8 reduz o volume, mas exige conversões nos dois lados. O cliente Python ainda soma 5.120 pares de valores, reempacota o vetor e usa pipes do SSH. A medição local integral não inclui essa soma. Os formatos foram testados em ordem fixa. A diferença de 0,20 ms entre Q8 e FP16 pode estar dentro da variação normal. Não atribuir toda a perda à rede. Transportar em menor precisão também introduziu erro. Não há avaliação acumulada ao longo de 64 camadas.

**Como repetir.** Usar os mesmos dados para cronometrar cada fatia isolada, a ida e volta sem multiplicação, a conversão e soma sem rede e finalmente o percurso completo. Usar uma soma vetorial nativa como controle. Alternar a ordem dos formatos. Depois testar frações do Windows de 50%, 55%, 60%, 62%, 65%, 70%, 75% e 80%. Igualar os tempos lineares das duas CPUs daria cerca de 62% no Windows sem comunicação. O custo remoto pode deslocar o melhor corte ainda mais para o Windows.

No script atual, **`--fracao` indica a parte do Linux**. Para aproximadamente 62% no Windows usar `--fracao 0.38`. O alinhamento é de 256 elementos. Repetir em camadas iniciais, centrais e finais com ativações reais. Comparar múltiplas entradas independentes e agrupar somente operações sem dependência pendente. Repetir em Gigabit quando disponível. Avaliar a inferência completa antes de integrar o método ao painel.

## 7. Por que prever tokens ou configurações nem sempre ajudou

### Antecipação com modelo menor e por n-gramas

| Ensaio | Geração convencional | Com antecipação | O que limita a conclusão |
|---|---:|---:|---|
| 0.5, modelo 1,5B e rascunho 0,5B | 10,53 tokens/s no lote | 6,67 tokens/s no lote | 33 de 102 propostas aceitas no teste. Outra pergunta teve 33 de 41. |
| 0.6, 32B local e rascunho 0,5B | 1,179 token/s na geração | 0,778 token/s na geração | 61 de 94 aceitas nas três perguntas abertas. |
| 0.6, 32B local e n-gramas | 1,179 token/s na geração | 0,851 token/s na geração | A repetição de sequências varia de acordo com o texto. |

O [método especulativo](https://proceedings.mlr.press/v202/leviathan23a.html) ganha tempo quando verificar várias previsões juntas custa menos do que produzir separadamente os tokens úteis. Uma rejeição cedo pode invalidar o resto da sequência. A taxa global de aceitação não informa quantos passos completos do modelo maior foram poupados.

No [Trio IA 0.6](gestor/otimizacoes.go), o rascunho usa a CPU do coordenador e recebe a mesma contagem de threads do motor principal. Há uma segunda leitura de pesos, geração das propostas, verificação e descarte do que não foi aceito. No teste de arquivos do 32B, mesmo com 22 de 27 aceitas, o tempo total foi de 48,91 s contra 40,95 s no controle. Os testes locais de antecipação do 32B coincidiram com o download do 14B e carga variável. A comparação correta é com o controle dessa mesma série.

**Reteste decisivo.** Separar texto livre, código repetitivo, extração literal e listas. Alternar ausência de rascunho, n-gramas e propostas de 1, 3 e 5 tokens. Registrar tempo do rascunho, verificação, espera, rodadas, tokens consecutivos aceitos e tempo total por token efetivamente entregue. Testar depois o Windows dedicado ao rascunho e o Linux ao modelo principal. Esse caminho remoto precisa ser desenvolvido. Incluir a ressincronização do estado após uma rejeição. Desligar a técnica quando o custo por token útil superar o controle.

### Otimizador, rede neural e redistribuição

O laboratório mediu 33,06 tokens/s na configuração inicial e 35,77 na escolhida entre 16 opções. É uma diferença de 8,2% na própria busca. A configuração com oito threads de entrada já tinha atingido 35,05 antes da fase de propostas da rede. A comparação do vencedor com o ponto de partida não isola o mérito da rede. Escolher o maior número entre muitas medições curtas também favorece configurações que tiveram uma rodada excepcional.

A [rede pequena](gestor/aprendizado.go) aprende na RAM do estudo e pode ajudar a ordenar candidatos depois de comparar os próprios erros com os da regressão. Os [atributos da busca](gestor/busca.go) descrevem configuração, threads, opções e proporção de etapas. Não incorporam diretamente a pressão de disco do momento, a latência de cada mensagem ou o tamanho de cada pergunta. A seleção final usa ensaios reais. Ainda falta validar em cargas novas antes de conservar esse aprendizado entre sessões.

Na 0.5 a sugestão de 11 etapas no Linux e 14 no Windows perdeu para 18 e 7. A [estimativa](gestor/equilibrio.go) usa custos médios por etapa. A saída e os blocos internos podem ter custos distintos. A [instrumentação](gestor/compilar_motor.py) introduz espera de conclusão para medir cada trecho. Um sinal de ida e volta no canal de controle não mede todo o custo das mensagens de dados. Minimizar o maior tempo de um estágio faz sentido quando há vários trabalhos sobrepostos. Para uma consulta sequencial interessa a [soma dos tempos](gestor/sequencia.go) e o custo de voltar ao coordenador.

**Reteste decisivo.** Comparar regras simples, sorteio, busca bayesiana e busca com rede sob o mesmo conjunto de candidatos, orçamento e entradas. Dar a cada vencedor uma nova avaliação, em ordem aleatória, com perguntas que não participaram da seleção. Cronometrar procura e recarga. Em um exemplo hipotético, uma recarga de 60 s que poupa 0,5 s por consulta precisa de 120 consultas só para empatar. Medir o mesmo corte com e sem a instrumentação síncrona.

## 8. Respostas incorretas exigem um teste separado

Ao alternar documentos e pedir capitais, o 0,5B respondeu Porto para Portugal e Mendoza para a Argentina. As oito respostas coincidiram integralmente com e sem cache de prefixos. Isso enfraquece a hipótese de erro introduzido por esse cache naquele conjunto. Não identifica por si só o motivo dos erros. Uma pergunta com bastante texto irrelevante, o modelo pequeno, a quantização dos pesos e o formato da conversa são explicações que ainda precisam ser separadas.

Também houve erro em uma configuração com cache KV Q4 na 0.4. O formato Q4 do arquivo de pesos, a precisão do cache KV e a compressão no transporte são controles diferentes. Na 0.6, o [motor](gestor/motor.go) também solicita Flash Attention ao selecionar KV Q8 ou Q4. Uma comparação contra F16 no modo automático pode mudar mais de uma variável. FP16 e Q8 na sonda FFN são experiências com perda. A compressão da ponte normal é reversível.

O [teste automático de velocidade](gestor/otimizador.go) usa uma pergunta sintética sobre biblioteca, muda o índice, solicita uma quantidade fixa de tokens, ignora a parada antecipada e desativa o reaproveitamento do prefixo. O resultado de 119,56 tokens/s mede volume de trabalho nessas condições. Ele não mede acerto, satisfação dos usuários ou diversidade das perguntas. Os 64 tokens de referência do protótipo validam aquele cálculo contra o motor de referência. Um modelo pode reproduzir fielmente uma resposta incorreta.

**Como investigar a origem de um erro.** Usar perguntas com gabarito e instruções idênticas em todas as condições. Perguntar primeiro sem distração, depois com documento relevante e com texto irrelevante. Fixar o mesmo GGUF, molde, semente, amostragem e limite de saída. Comparar o local com o distribuído sem cache de respostas. Identificar o primeiro token divergente, a condição de parada e, quando possível, as probabilidades dos candidatos naquele ponto. Depois variar só o cache KV mantendo a mesma rotina de atenção, a seguir a quantização dos pesos do mesmo modelo e por fim o tamanho do modelo. Se o erro já ocorrer no controle local, investigar o modelo e a entrada. Se aparecer só no distribuído, investigar ordem das operações, estado e transporte. Se a resposta for truncada, registrar a interrupção em categoria própria.

## 9. Plano de repetição por ordem de decisão

As quantidades abaixo são propostas para a próxima rodada. Não são limites do produto nem resultados já obtidos.

| Prioridade | Experimento | O que o faria avançar |
|---|---|---|
| 1 | Primeiro texto e duração total no 14B e 32B. Alternar Linux e par com o mesmo arquivo. Medir primeiro 32, 48, 64 e 128 tokens de saída. | Encontrar combinações de entrada e saída em que o ganho dure até o fim da resposta, com qualidade preservada. |
| 2 | Fila com mais perguntas que vagas e trabalhos desiguais. Comparar 8/8, 10/6 e divisão guiada por velocidade em 100, 500 e 1.000 consultas. | Melhorar duração total e controlar a espera dos últimos usuários. Acompanhar aquecimento, RAM, paginação, frequência, temperatura e falhas ao longo do tempo. |
| 3 | Estágios sobrepostos contra o melhor lote contínuo local, com as mesmas duas entradas. Testar mais cortes e, progressivamente, modelos maiores. | Confirmar o ganho no motor comparável e contar o tempo ocioso de cada estágio. |
| 4 | Prova de capacidade com o 14B Q4. Propor um orçamento isolado de 6 GiB por processo ou grupo em cada PC, sem limitar outros serviços. | Verificar se cada PC isolado ultrapassa o orçamento ou depende de releituras e se o par sustenta a inferência dentro dele. Registrar residência dos pesos, cache de arquivos, faltas de página que exigem disco, leituras e swap. Usar limites equivalentes nos dois sistemas. Só declarar a demonstração sob as condições verificadas. |
| 5 | Distinguir custo de rede, conversão e cálculo na FFN. Medir ida e volta com tamanhos reais, TLS sobre SSH e, quando disponível em rede privada autorizada, TLS direto. Comparar protocolo binário persistente, envio assíncrono e blocos agrupados. | Superar o melhor controle local em operações completas e manter precisão aceitável. Repetir sem mudar o software quando houver Gigabit. |
| 6 | Especializar núcleos, avaliar rascunho remoto, pesos reorganizados e estratégias de compressão por tipo de dado. | Medir economia líquida depois de contabilizar núcleos retirados do cálculo, conversões e tráfego. |
| 7 | Comparar os quatro otimizadores e a política de distribuição por fase. Explorar roteamento de especialistas. | Superar políticas simples em perguntas inéditas, incluindo tempo de adaptação, recarga e transferência do cache KV. |

**Matriz complementar de entrada × saída em tokens.** Para entradas de 32, testar saídas de 16, 256 e 1.024. Para 512, saídas de 32 e 256. Para 2.048, saídas de 32 e 512. Para 4.096 e 8.192, saídas de 128. Reservar espaço para a entrada, o molde e a saída. Se a RAM disponível impedir uma combinação, registrar a condição e comparar apenas configurações equivalentes.

**Especialização experimental.** No Ryzen, comparar quatro núcleos de cálculo com três de cálculo e um para comunicação e preparação. No i5, comparar seis de cálculo com quatro de cálculo, um para preparação e um para comunicação. Avaliar também dois núcleos do Ryzen com SMT para cálculo e os outros dois separados por função. Variar uma função por vez. O mapeamento depende da topologia real, e reservar recursos pode custar mais do que economiza.

**Distribuição por fase.** Começar variando threads e lotes sem mover pesos. Depois medir se compensa interpretar uma entrada longa nos dois PCs e continuar a geração em um deles. O destino precisa dos pesos e do estado de atenção necessários. Incluir o tempo de preparar ou copiar esse estado, a RAM de pesos duplicados e a verificação da continuidade do texto. Quando o modelo não couber em um PC, manter os pesos distribuídos e testar só mudanças que caibam no orçamento.

### Como conduzir e interpretar cada rodada

1. Declarar o objetivo antes do teste. Medir tempo até o primeiro texto, tempo total, tokens/s por resposta, vazão do conjunto, RAM e acerto separadamente. Para economia de energia, medir joules por token útil com instrumento adequado. Threads ocupadas não medem energia.
2. Manter modelo, hash, contexto, lote, precisão, parâmetros, quantidade de trabalho e perguntas comparáveis. Separar um teste sintético de tamanho fixo de outro que respeite a parada natural. Usar textos de documentos, programação, extração, conversa e geração longa.
3. Separar abertura a frio, recarga com dados em cache e execução aquecida. Alternar ordens e guardar as diferenças por pergunta. Repetir primeiro em período sem downloads ou compilação concorrentes. Testar disputa por recursos em outra série identificada.
4. Registrar chegada, despacho, primeiro conteúdo, último token e fim do lote. Contar bytes, mensagens, tempo de espera e cálculo por etapa. Comparar com instrumentação desligada. Guardar dispersão e número de amostras. Com menos de 20 observações, o p95 implementado equivale ao máximo.
5. Confirmar o plano vencedor em uma série independente. Se a diferença for pequena diante da variação entre rodadas, registrar empate prático ou resultado inconclusivo. Uma falha de acesso, um aviso de RAM e uma resposta errada têm causas e tratamentos diferentes.

**O que não priorizar agora.** Centenas de threads, GPU integrada obrigatória, duas cópias da mesma divisão em recursos já ocupados, overclock e alterações de BIOS ou kernel. Uma eventual revisão de páginas grandes, política de frequência, prefetch ou rotinas específicas de CPU deve partir de um gargalo identificado. O MCP serve para consultar medições. O custo do transporte de tensores deve ser investigado no próprio motor. Ainda faltam três ou mais PCs físicos, testes prolongados de recuperação, nuvem real, GPUs dedicadas e validação de escala antes de extrapolar para 20 computadores.
