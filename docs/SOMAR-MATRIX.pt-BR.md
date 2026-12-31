# SOMAR Matrix em dois e três computadores

**[Versão 1.3.0-rc1](https://github.com/felipesistemas2026moc/SOMAR/releases/tag/v1.3.0-rc1) · [Configuração e protocolo](MATRIX.md) · [Resultados da dupla](#comparação-de-tarefas)**

## Pausa da pesquisa e testes em GPUs dedicadas

Em 31 de dezembro de 2026, a Felipe Sistemas decidiu pausar o desenvolvimento ativo do SOMAR e deixar o código, os resultados e as discussões abertos à comunidade. Agradecemos a quem decidir reproduzir os ensaios, inclusive quando encontrar resultados piores.

**Por que não testamos placas dedicadas?** Não tínhamos uma placa de vídeo dedicada disponível para os ensaios. As medições de GPU deste laboratório foram feitas na Intel UHD 630 integrada, que compartilha a RAM do computador. O Ryzen 5 3400G executou a geração integral de referência do AniSora pela CPU. Ficaram sem medição o custo de manter os pesos na memória própria de uma placa e o tempo de transferi-los entre GPUs.

**Por que consideramos essa pesquisa promissora?** O caso mais interessante é o de um modelo que excede a memória de uma placa, mas cabe em duas. Se cada GPU mantiver sua parte dos pesos e ambas colaborarem na mesma resposta, talvez seja possível evitar transferências repetidas entre a RAM e as placas. A vantagem depende de quanto tempo se economiza frente ao custo de trocar resultados intermediários e esperar pela outra GPU.

Três observações orientam essa hipótese.

- **Movimentação dos pesos.** Na UHD 630, o tempo para preparar e executar oito vezes a mesma metade de uma rede de alimentação direta (FFN) caiu de 859,85 para 406,55 ms com índices. Os 1.966.080 valores de saída coincidiram. A preparação explicou a economia. As multiplicações isoladas ficaram mais lentas. Calcular as duas metades separadamente na mesma GPU também levou mais tempo que a operação integral.
- **Precisão mista.** Nos quatro blocos estudados, usar entradas e pesos em FP16 com soma em FP32 reduziu em 26,3% a soma dos tempos medianos da primeira projeção. O erro relativo L2 ficou abaixo de 0,02% por bloco. Ainda falta comparar com uma biblioteca otimizada para a placa escolhida e avaliar a qualidade do vídeo completo.
- **Cooperação entre máquinas.** Três CPUs dividiram posições distintas de uma única FFN e concluíram a operação em 1,85 s, ante 4,62 s em uma CPU, incluindo a comunicação e preservando a saída byte a byte. A atenção e outras etapas continuaram no coordenador. O ganho de 2,49 vezes se restringe a essa operação.

Esses resultados vêm de ensaios diferentes. Somar os percentuais ou usá-los para prever a velocidade de uma GPU dedicada produziria uma estimativa sem base experimental. A meta de gerar 14 segundos com 224 quadros originais em 30 minutos permanece aberta.

**Para quem quiser continuar.** Com uma placa, compare a reorganização dos pesos com a melhor implementação local disponível. Com duas, compare o tempo de uma resposta inteira usando uma placa com apoio da CPU e usando as duas com partes distintas do mesmo modelo. Mantenha entradas e qualidade fixas e divulgue também os casos em que a segunda placa atrapalha. O chat Matrix ainda divide os cálculos entre CPUs. Os testes OpenCL de vídeo estão disponíveis no código-fonte.

[Roteiro de reprodução](../CONTRIBUTING.md#dedicated-gpu-test-plan) · [Discussão sobre vídeo](https://github.com/felipesistemas2026moc/SOMAR/discussions/2) · [Discussão sobre modelos de linguagem](https://github.com/felipesistemas2026moc/SOMAR/discussions/1)

## Como reproduzir a configuração de CPU

Para reproduzir a maior velocidade de geração da última comparação, selecione **Windows · Server**, **Equilíbrio** e **1.024 tokens**. O primeiro preparo ainda usa o Linux como origem do modelo. Depois que os pesos ficam nos dois Windows, somente eles calculam a resposta nesse perfil. O padrão continua sendo **Adaptativo**. Equilíbrio pode mudar os tokens escolhidos. Na tarefa de listar dez números, a divisão fixa terminou primeiro. As seções a seguir preservam a evolução dos experimentos, inclusive os resultados negativos.

## Primeiro estudo em três computadores

**Caderno de pesquisa de Felipe Sistemas · 30 de dezembro de 2026 · Protótipo experimental após a versão 0.9**

O objetivo desta campanha era acelerar **uma única resposta** de um modelo denso. Três CPUs físicas conseguiram calcular partes da mesma camada em paralelo. A vantagem sobre o Linux apareceu inclusive com quatro núcleos físicos no coordenador. Ainda falta demonstrar uma velocidade sustentada superior ao melhor motor local disponível, com qualidade equivalente em perguntas variadas.

**Como ler os resultados.** A campanha de 128 tokens tem a amostra mais longa, mas usou somente dois núcleos no Linux. Os controles com quatro núcleos são mais competitivos e muito mais curtos. A diferença de 44,92% no 32B corresponde a **cinco intervalos de geração**. A comparação de 25% no 14B cobre 15 intervalos. Não extrapolar para uma conversa longa.

[Ensaios e controles](#ensaios-e-controles) · [Escolha automática](#escolha-automática-e-divergências) · [Cache e próximos estudos](#hipótese-de-felipe-sobre-o-cache-do-processador) · [Instruções de reprodução](../research/README.md) · [Histórico até 0.9](RESEARCH.md)

## Escopo e origem dos dados

Este documento consolida os valores observados durante as sessões de laboratório e registrados na conversa do projeto. Os arquivos temporários da campanha, incluindo logs, certificados e perfis locais, foram descartados ao encerrar as sessões. Os números novos não fazem parte das 1.431 observações históricas em [matrix.ndjson](data/matrix.ndjson). Não há dados brutos completos disponíveis para recalcular os intervalos de confiança desta campanha. O protocolo e os programas estão preservados para uma repetição independente.

| Identificação | Máquina | Núcleos físicos / lógicos | Função principal |
| --- | --- | ---: | --- |
| L | Linux, Ryzen 5 3400G | 4 / 8 | Coordenador, modelo completo mapeado, atenção, cache KV e redução |
| W | Windows 10, Core i5-8400 | 6 / 6 | Primeiro auxiliar de matrizes e vocabulário |
| S | Windows Server, Ryzen 5 3400G | 4 / 8 | Segundo auxiliar de matrizes e vocabulário |

Foram usados três computadores físicos, 14 núcleos e 22 processadores lógicos, exclusivamente em CPU. A dupla LW combinou o Linux e o i5. LWS usou as três máquinas. A rede local Gigabit transportou mensagens binárias por conexões TLS diretas. Os serviços preexistentes permaneceram em operação. Carga concorrente, temperatura, memória disponível e ordem de acesso aos pesos são fontes de variação.

| Qwen2.5 Instruct | Camadas | Largura interna | Largura da FFN | Blocos de 256 | Tamanho do GGUF em bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 14B Q4_K_M | 48 | 5.120 | 13.824 | 54 | 8.988.110.976 |
| 32B IQ2_XXS | 64 | 5.120 | 27.648 | 108 | 9.028.250.496 |

Os dois arquivos têm tamanho parecido e quantizações diferentes. O número de parâmetros, o formato dos pesos e o custo das operações mudam juntos. Não é possível atribuir a diferença de ganho apenas ao número de parâmetros. Os modelos completos foram executados isoladamente no Linux. Nos dois Windows, as comparações individuais cobriram operações reais que couberam na memória disponível.

## O que mudou no motor

O [protótipo de matrizes](../research/matrix.py) usa os kernels nativos de CPU do GGML b13801. Python coordena os grafos, a rede e a instrumentação. É um caminho experimental independente do executável Go e do Studio 0.9.

1. O coordenador verifica os GGUF e transmite aos auxiliares os fragmentos necessários, incluindo uma pequena sobreposição. O mapeamento do original completo no Linux permite calcular a referência e variar a divisão.
2. Em cada FFN, cada participante recebe o mesmo vetor de entrada e calcula um intervalo próprio das linhas de `gate` e `up`, a ativação SwiGLU e as colunas correspondentes de `down`. As contribuições são somadas. Cada posição intermediária entra uma única vez, mesmo havendo pesos duplicados de reserva.
3. O coordenador despacha os pedidos antes de calcular a parte local. A [comunicação](../research/matrix_link.py) e o trabalho remoto podem avançar enquanto ele calcula. A próxima etapa depende da combinação dos resultados.
4. A atenção e as chaves e valores do contexto ficam no Linux durante a geração completa. O teste de dividir a atenção foi isolado. A saída contém 152.064 candidatos. Em modo guloso, cada participante devolve sua melhor pontuação e o identificador do token, oito bytes de conteúdo mais o protocolo. Em empate, a combinação favorece o menor identificador.
5. Os fragmentos opcionais em disco são conferidos por tamanho e SHA-256. A reserva em RAM permite mudar a atribuição sem retransmitir o fragmento. Esse mecanismo é distinto do cache de contexto e dos caches físicos da CPU.

## Ensaios e controles

### 1. Calibração por operação

O [laboratório](../research/matrix_lab.py) usou pesos quantizados reais da primeira camada e da saída, com entradas sintéticas. Foram explorados os 22 processadores lógicos individualmente na FFN, subconjuntos de núcleos físicos, SMT e uma thread extra por software. A trilha passou por piloto de 13 amostras, calibração de 17 e validação de 31 com novas entradas, mantendo os cortes e as afinidades dos candidatos selecionados. A comparação individual exclui o transporte do resultado de um PC usado sozinho. A distribuída inclui o percurso de ida, cálculo, espera, retorno e combinação.

| Modelo e operação | Melhor CPU isolada, ms | Dupla LW, ms | Trio avaliado, ms | Interpretação |
| --- | ---: | ---: | ---: | --- |
| 14B, FFN | W 6,261 | 5,164 | 5,020 | Trio venceu W em 31 de 31 pares |
| 32B, FFN | W 7,446 | 9,298 | 7,150 | 18 vitórias em 31 contra W. Vantagem pequena e instável |
| 14B, vocabulário | L 23,650 | 14,480 | 21,915 | Dupla mais rápida |
| 32B, vocabulário | W 24,012 | 14,892 | 20,500 | Dupla mais rápida |
| 14B, atenção | W 2,653 | 3,546 | 3,580 | Melhor resultado individual |
| 32B, atenção | W 2,191 | 4,089 | 3,723 | Melhor resultado individual |

Os valores são medianas. Na FFN do 32B, o melhor corte avaliado do trio nessa validação atribuiu 37, 52 e 19 blocos a L, W e S. A velocidade de uma camada isolada não determina a melhor divisão quando todos os pesos, o cache de contexto, a pressão de memória e o custo da atenção entram na execução. O teste curto de atenção também deixa em aberto contextos maiores. Uma primeira divisão em 3/3/2 grupos de atenção produziu valores inválidos. A implementação passou a manter pares de grupos para alinhar as colunas de saída a blocos quantizados de 256 posições.

### 2. Comunicação, compressão e cache de fragmentos

| Medição em uma FFN, ms | 14B | 32B |
| --- | ---: | ---: |
| Esperar pelos auxiliares antes de calcular localmente | 7,048 | 11,005 |
| Sobrepor o cálculo local ao remoto, FP32 | 3,867 | 6,076 |
| Mesma estratégia com transporte FP16 | 4,291 | 6,179 |
| Mesma estratégia com transporte Q8 | 4,073 | 5,772 |

Na calibração, os erros relativos máximos em FP16 ficaram próximos de 0,54% e 0,30% para 14B e 32B. Em Q8 chegaram a 1,09% e 0,65%. O ganho pontual do Q8 no 32B veio acompanhado de erro. O [decodificador completo](../research/matrix_decode.py) manteve o transporte FP32.

Em [outro ensaio](../research/matrix_stream.py), com 15 medições por variante e a mesma divisão entre participantes dentro do ensaio, aumentamos o número de respostas parciais por auxiliar.

| Partes por auxiliar | 14B, mediana em ms | 32B, mediana em ms |
| ---: | ---: | ---: |
| 1 | 4,908 | 5,319 |
| 2 | 6,375 | 6,782 |
| 4 | 9,687 | 9,234 |

Cada subdivisão acrescentou mensagens, vetores parciais e somas. A experiência apoia manter a granularidade da rede independente do tamanho dos blocos **dentro** da CPU. Na calibração, o eco de 20.480 bytes levou cerca de 0,78 ms em W e 0,97 ms em S. São tempos de ida e volta de uma mensagem, não medidas da largura de banda da RAM.

No piloto, os contadores acumulados até a segunda projeção de vocabulário indicaram 1.448.906.752 bytes de pesos por auxiliar. Na repetição com os fragmentos verificados, o contador correspondente ficou em zero. Identificadores, checagens, vetores e resultados ainda atravessam a rede. Não se mediu carregamento instantâneo do modelo completo.

### 3. Geração de 128 tokens

Pergunta comum — “Liste os números de 1 a 200 separados por vírgulas.” O prefixo formatado ocupou 27 posições. O contexto experimental tinha 256 posições em FP32. A geração gulosa bloqueou os dois marcadores de fim para fixar o comprimento. Cada configuração manteve seu próprio cache KV. A ordem variou entre posições. Os 128 identificadores coincidiram nos três modos para cada modelo.

O Linux usou dois núcleos físicos em todos os modos. W usou seis threads no 14B e sete no 32B. S usou nove threads sobre oito processadores lógicos. O i5 e o Windows Server receberam inicialmente 24,5% e 32% dos blocos antes do arredondamento. No trio, as divisões em ordem **W / L / S** foram 13 / 24 / 17 e 14 / 22 / 18 no 14B, e 26 / 47 / 35 e 29 / 41 / 38 no 32B.

| Modelo | Modo | Tokens/s ativos | Tokens/s com pausas | Mediana ativa por intervalo | Tempo até o primeiro token com pausas |
| --- | --- | ---: | ---: | ---: | ---: |
| 14B | L | 1,893 | 0,755 | 513 ms | 27,89 s |
| 14B | LW | 2,005 | 2,005 | 484 ms | 35,79 s |
| 14B | LWS | 2,465 | 1,909 | 400 ms | 28,87 s |
| 32B | L | 0,645 | 0,208 | 1.509 ms | 127,69 s |
| 32B | LW | 0,795 | 0,375 | 1.231 ms | 94,34 s |
| 32B | LWS | 1,098 | 0,584 | 893 ms | 95,38 s |

As taxas usam os 127 intervalos após a primeira emissão. Dividem-se os intervalos pela soma de suas durações. O tempo ativo exclui apenas as pausas térmicas explícitas do SOMAR. Inclui comunicação e espera. O tempo com pausas soma os trechos daquela configuração, excluindo os outros modos intercalados. O carregamento comum ficou separado, em cerca de 76 s no 14B e 78 s no 32B. O primeiro acesso aos pesos pode sofrer faltas de página.

O trio ganhou da dupla em atividade por 22,97% no 14B e 38,19% no 32B. Venceu em 126 e 127 intervalos, respectivamente. Em relação a L com dois núcleos, os ganhos ativos foram 30,24% e 70,36%. Contando as pausas, a dupla ficou à frente do trio na geração do 14B. O calor acumulado por um modo influencia o próximo. Essas taxas não substituem rodadas contínuas e independentes.

| Tempo médio por token, ms | 14B L | 14B LWS | 32B L | 32B LWS |
| --- | ---: | ---: | ---: | ---: |
| Atenção, normalizações e soma associada | 149,59 | 151,82 | 252,13 | 256,10 |
| Caminho completo das FFNs | 342,19 | 239,66 | 1.262,84 | 640,58 |
| Projeção de vocabulário e escolha | 33,82 | 12,00 | 32,96 | 11,23 |

No 32B distribuído, as FFNs consumiram em média 552 ms no Linux, 158 ms no i5 e 519 ms no Windows Server por token. Esses tempos se sobrepõem. A espera do coordenador após o cálculo local foi de aproximadamente 76 ms e a redução dos vetores de 2,2 ms. O i5 terminava cedo. Isso motivou atribuir mais blocos a ele. A redução sozinha representa uma parcela pequena do tempo total.

### 4. Controle de núcleos

Com `--probe 7 --wshare .30 --sshare .22`, repetimos a primeira posição de saída após um aquecimento. Todas as variantes usaram o mesmo prefixo já calculado e sobrescreveram a última posição. A tabela apresenta a mediana ativa de sete execuções por combinação em milissegundos. Menor é melhor.

| Modelo | Threads em L | L | LW | LWS |
| --- | ---: | ---: | ---: | ---: |
| 14B | 2 | 580,0 | 454,8 | 391,4 |
| 14B | 4 | 332,1 | 329,0 | 310,1 |
| 14B | 8 | 401,2 | 317,2 | 333,9 |
| 32B | 2 | 1.486,2 | 1.199,5 | 905,8 |
| 32B | 4 | 830,2 | 666,8 | 608,1 |
| 32B | 8 | 889,5 | 692,0 | 641,0 |

Com quatro núcleos, o trio venceu L nos sete pares de cada modelo. A razão das medianas equivale a 7,10% e 36,54% mais posições por segundo. Oito threads no Linux não melhoraram o trio. A mesma posição repetida tem menos variedade que uma sequência gerada. O corte também mudou em relação à campanha de 128 tokens.

### 5. Previsão independente de tokens

O [experimento especulativo](../research/matrix_speculate.py) distribuiu o 14B entre os Windows, com as primeiras 14 camadas em W e as 34 restantes em S. O 32B completo em L, com duas threads, verificou grupos de até duas propostas e uma posição adicional. Parte da preparação do contexto do auxiliar avançou durante a verificação. O prefixo foi preparado antes da comparação.

| Medida para 16 tokens da lista numérica | 32B sozinho | 14B propondo e 32B verificando |
| --- | ---: | ---: |
| Rodadas do modelo principal | 16 | 6 |
| Tempo ativo | 24,18 s | 30,46 s |
| Tempo com pausas | 35,95 s | 42,48 s |
| Tempo do modelo principal | 24,18 s | 24,89 s |
| Tempo de preparação das sugestões | — | 5,57 s |

O 32B aceitou 10 de 10 propostas. Os 16 IDs coincidiram. Mesmo em uma tarefa favorável, o tempo ativo aumentou 26%. Verificar em lote custou quase o mesmo que gerar a sequência diretamente. O 14B ainda acrescentou trabalho. Um auxiliar mais leve continua sendo uma hipótese separada.

## Escolha automática e divergências

O [seletor](../research/matrix_policy.py) compara medições pareadas. Na calibração isolada, só considera candidatos dentro da tolerância de erro e compara com a melhor CPU individual. No modelo completo, `--adapt` mede L, LW e LWS em cada FFN e na projeção final durante o prefixo. Após descartar a primeira posição, aceita uma alternativa de mediana menor que vença ao menos 60% dos pares contra a escolha vigente. O limiar é experimental. A escolha é congelada antes do primeiro token.

O quarto fluxo, A, usa o trio durante o prefixo e segue o plano aprendido na geração. Cada fluxo possui seu próprio estado de atenção. A comparação exige executar também os controles. O custo de calibrar precisa ser amortizado antes de estimar benefício em atendimento real. O sistema grava planos por configuração e valida a compatibilidade ao reler. Nenhum peso de uma rede neural de gerenciamento foi treinado.

### Pergunta aberta

“Por que chove?” ocupou 13 posições formatadas. Usamos quatro núcleos em L, frações de 31,5% em W e 21% em S antes do arredondamento e 16 tokens de resposta. O seletor atribuiu 14 das 48 FFNs do 14B à dupla e 34 ao trio. No 32B, foram 3 de 64 à dupla e 61 ao trio. Ambos escolheram o trio para o vocabulário.

| Modelo | L, tokens/s ativos | LW | LWS | A | Primeira diferença em relação a L |
| --- | ---: | ---: | ---: | ---: | --- |
| 14B | 2,869 | 3,240 | 3,367 | 3,323 | LW coincidiu. LWS e A mudaram no token 4 |
| 32B | 1,120 | 1,497 | 1,645 | 1,604 | LW mudou no primeiro token. LWS e A mudaram no token 14 |

No 14B, L e LW começaram com “A chuva é um processo”. LWS e A começaram com “A chuva ocorre”. A dupla ganhou 12,92% do Linux com os 16 IDs iguais. No 32B, ao restringir a comparação aos 13 primeiros IDs iguais de L, LWS e A, as taxas ativas foram 1,101, 1,661 e 1,590 tokens/s. Os 12 intervalos foram favoráveis ao trio. Essa seleção retrospectiva de um prefixo é exploratória.

As duas campanhas com divergências impediram a gravação dos respectivos planos. Uma repetição de seis tokens por modelo produziu IDs coincidentes e permitiu a gravação. O plano de 65 decisões do 32B foi relido. Isso verifica o mecanismo de persistência. Ainda não há validação de generalização em conversas novas.

### Reserva fixa contra mudança térmica

Repetimos a pergunta aberta com `--compare-reserve`. BASE usa os cortes iniciais, RESERVE atribui sempre a reserva aos auxiliares e LWS varia conforme a temperatura. A atenção, o vocabulário e os limites de resfriamento continuam iguais entre os três planos distribuídos. Cada modo mantém contexto próprio.

| Modelo | W / L / S inicial | W / L / S com reserva | L | BASE | RESERVE | LWS variável |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 14B, 16 tokens | 17 / 26 / 11 | 18 / 24 / 12 | 2,7141 | 3,2525 | 3,3916 | 3,3604 |
| 32B, 6 tokens | 34 / 51 / 23 | 37 / 45 / 26 | 1,1825 | 1,7129 | 1,7138 | 1,6758 |

As taxas são tokens/s ativos. As sequências foram iguais dentro de cada rodada. RESERVE venceu L nos 15 intervalos do 14B e nos cinco do 32B. O ganho relativo foi de 24,96% e 44,92%. A diferença entre os dois cortes fixos do 32B é pequena demais para eleger um vencedor. No 14B não houve pausa. No 32B o conjunto dos quatro fluxos acumulou 116,94 s de pausas, com forte concentração no controle local. A auditoria, fora do cronômetro, também pode alterar a temperatura.

### O que a auditoria mostrou

Em novas execuções com `--audit`, o Linux refez cada FFN com a **mesma entrada recebida por aquela configuração**. Também recalculou a projeção completa do vocabulário sobre o vetor final de cada fluxo. O erro relativo é a norma da diferença dividida pela norma da referência. A comparação de vetores entre fluxos só é interpretável enquanto o histórico de tokens coincide.

| Posição inspecionada | Maior erro relativo de FFN com entrada idêntica | Diferença relativa do vetor final distribuído contra L |
| --- | ---: | ---: |
| 14B, token 4 | Menor que 0,000062% | Cerca de 2,6% a 2,9% |
| 32B, token 1 | Menor que 0,000077% | Cerca de 4,8% a 6,0% |

Nas repetições auditadas, a escolha local completa confirmou o vencedor de cada fluxo. No 14B, “é” e “ocorre” ficaram nas duas primeiras posições. A margem entre os dois variou com a divisão. As divergências originais não se repetiram nesses pontos. Isso impede determinar retroativamente a causa exata. Mesmo os cortes fixos apresentaram diferenças nos vetores. Mudanças térmicas sozinhas não explicam todo o efeito.

As hipóteses incluem ordem das somas em ponto flutuante, arredondamentos na representação intermediária usada pelos kernels quantizados, diferenças de execução entre CPUs e propagação pelo estado de atenção. Para separar as causas, seria necessário comparar os vetores após cada etapa com os mesmos tokens de entrada, mantendo afinidade, cortes e ordem da redução fixos. Avaliar também logits, margem entre candidatos e qualidade em respostas livres. Diferença vetorial de 6% não significa perda de 6% de qualidade.

### Condições operacionais e limites

- O coordenador usou o sensor AMD k10temp. O plano variável deslocava trabalho para os auxiliares a partir de 70 °C. A pausa era acionada ao observar 76 °C e o retorno ocorria a 58 °C ou menos. A amostragem entre grupos de operações permitiu picos de até 86 °C. Faltaram medições térmicas equivalentes nos Windows.
- A primeira sequência completa do 32B terminou antes de a verificação de memória impedir a carga do próximo GGUF. O 14B foi executado separadamente. A liberação de arenas entre modelos foi revista. Uma tentativa preliminar também revelou excesso de registros de grafos, corrigido antes das comparações completas.
- A campanha anterior terminou com 33 testes Python aprovados e conferência do acervo histórico. As duas permissões temporárias de firewall foram removidas e a configuração anterior foi conferida. Sessões e auxiliares temporários foram encerrados. Os GGUF originais permaneceram no Linux.
- As metas de 4 tokens/s no 14B e 2,5 tokens/s no 32B continuam experimentais. A comparação decisiva exige sessões independentes, alternância de ordem, contexto equivalente, referência local otimizada, temperatura inicial comparável, registro de paginação e mais perguntas. Para 256 ou 512 tokens gerados será preciso ampliar o contexto atual de 256 posições, que também acomoda a pergunta.

## Hipótese de Felipe sobre o cache do processador

**Brainstorm, sem nova execução.** A proposta é reduzir a quantidade de dados que precisam ficar próximos do núcleo ao mesmo tempo, consumir os resultados intermediários enquanto ainda estão disponíveis e aprender uma organização eficiente para cada processador.

### O que cabe e o que precisa circular

Nos dois modelos, o vetor que entra em uma FFN e o resultado parcial que sai de cada PC têm 5.120 valores FP32. Cada vetor ocupa **20.480 bytes ou 20 KiB**. Uma entrada e uma saída já ocupam 40 KiB, antes dos pesos, das escalas de quantização, de outros vetores e do trabalho simultâneo dos núcleos. O vetor intermediário inteiro do 32B tem 27.648 valores FP32, ou 108 KiB. Uma faixa de 256 desses valores ocupa 1 KiB.

Em contraste, só as três projeções de uma FFN do 32B contêm `3 × 5.120 × 27.648 = 424.673.280` pesos. Mesmo numa conta idealizada de dois bits por peso, seriam **101,25 MiB** por camada, sem escalas e metadados. Uma faixa de 256 neurônios envolveria 960 KiB de pesos nessa mesma conta idealizada. O tamanho real varia conforme o tipo de cada tensor. O inventário anterior indicou 9 MB de L3 no i5 e 4 MB em cada Ryzen. Cada cache pertence ao seu computador.

O programa organiza a memória e a sequência das operações. O hardware decide quais linhas de memória permanecem nos caches. É possível favorecer a reutilização com blocos locais, acesso contíguo, afinidade e instruções de pré-busca. Não se pode contar com a permanência de um vetor em um nível específico do cache. Outro programa teria de acessar um buffer compartilhado por meios normais. Uma cópia adicional, a sincronização e o uso de outro núcleo podem consumir a economia. A [Intel explica a técnica de blocos e a importância da reutilização](https://www.intel.com/content/www/us/en/developer/articles/technical/cache-blocking-techniques.html).

### Duas formas de reduzir uma matriz

| Caminho | O que muda | Risco a avaliar |
| --- | --- | --- |
| Calcular por partes menores | Preserva os pesos e a operação matemática pretendida. Diminui o conjunto de dados simultaneamente em uso | Mais chamadas, acessos com saltos e mudança na ordem de soma |
| Representar o mesmo cálculo com menos dados ou menos parâmetros | Quantização adicional, fatoração de baixo posto ou remoção de conexões podem diminuir armazenamento e trabalho | Pode modificar a função aprendida. Medir qualidade e custo de conversão separadamente |

Para uma resposta individual, cada token novo depende do anterior. Na parte densa, grande parte dos pesos será lida de novo a cada passo. Dividir uma leitura em várias menores não elimina, por si, os bytes lidos. Durante o processamento da pergunta ou com consultas independentes, o mesmo trecho de pesos pode servir a vários vetores antes de ser substituído. A [análise de multiplicação de matrizes da NVIDIA](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html) explica a relação entre trabalho e bytes transferidos. O [estudo de inferência em CPU](https://arxiv.org/abs/2311.00502) discute a capacidade, a largura de banda e os kernels quantizados. Nenhuma dessas referências mede as três máquinas desta campanha.

### Pistas já presentes no SOMAR

O [código AVX2](../research/block.c) e o [ensaio histórico](../research/tile.py) com vetores e matrizes sintéticas FP32 já exploraram algumas ideias. Estes valores vêm da série `tile` do [acervo anterior](data/matrix.ndjson).

| Situação histórica | Tempos registrados | Leitura |
| --- | --- | --- |
| Matriz quadrada de ordem 512 | Bloco 512 em 10,388 ms, bloco 32 em 6,245 ms e BLAS em 2,560 ms | A divisão ajudou o código manual. A biblioteca otimizada ainda venceu |
| Pré-busca manual com bloco 64 | Sem pré-busca explícita em 6,354 ms. Melhor distância testada em 7,140 ms | Antecipar mais leituras pode prejudicar |
| Duas operações sobre 4.194.304 valores | Separadas em 5,428 ms e fundidas em 3,073 ms | Evitar um intermediário trouxe benefício nessa rotina |
| Oito conjuntos de pesos de ordem 2.048 com oito entradas cada | Alternar pesos em 57,509 ms, agrupar por peso em 51,908 ms e usar lote em 30,489 ms | Reutilização e processamento em lote merecem controles separados |

Esses resultados não medem ganho de tokens/s nem isolam a taxa de acertos do cache. O código mudou também a ordem dos acessos, o número de chamadas e a vetorização.

### Oportunidade concreta no protótipo

O [grafo de projeção](../research/matrix.py) já combina a ativação e a multiplicação por meio de `swiglu_split`. Ele ainda usa `ctypes.memmove` e `ctypes.string_at` ao cruzar algumas fronteiras entre buffers nativos e Python. O [decodificador](../research/matrix_decode.py) encadeia atenção, somas, normalizações e FFNs. Nem toda cópia representa leitura de RAM. Parte pode ocorrer dentro da própria hierarquia de cache.

Uma primeira candidata seria manter o vetor de saída em um buffer nativo reutilizável e fazer a próxima operação consumir esse mesmo endereço assim que estiver pronto. Onde houver dependências simultâneas, usar buffers alternados e preservar o original até o último consumidor. Um segundo caminho seria calcular `gate` e `up` por faixas, aplicar SwiGLU e acumular a contribuição em `down` antes de formar o vetor intermediário inteiro. As faixas locais devem respeitar o formato quantizado e a ordem de redução. O auxiliar continuaria devolvendo **um único vetor por FFN**, sem criar uma mensagem de rede por faixa de cache.

Uma terceira possibilidade é construir pequenas tabelas temporárias com combinações úteis de uma mesma entrada para reutilizá-las em muitas linhas de pesos de poucos bits. O [T-MAC](https://arxiv.org/abs/2407.00088) é uma referência para essa ideia. A compatibilidade e o custo de construir tabelas para os tipos exatos de Q4_K_M e IQ2_XXS deste projeto permanecem em aberto.

### Qual seria o papel de uma rede neural auxiliar

Uma rede pequena poderia prever a organização mais rápida por hardware, fase, formato dos pesos e tamanho da entrada. Exemplos de decisões incluem tamanho de bloco, número de threads, fusão de operações, distância de pré-busca e divisão entre máquinas. O [Ansor, apresentado no OSDI](https://www.usenix.org/conference/osdi20/presentation/zheng), demonstra a busca de programas com um modelo de custo aprendido.

No SOMAR, o caminho mais econômico seria tomar essas decisões na calibração ou quando as condições mudarem, guardar o plano e deixar o código nativo consumir diretamente os resultados. Uma rede que lesse cada vetor e o transformasse passaria a interferir na inferência. Uma rede que apenas o copiasse precisaria justificar o custo extra. A referência inicial continua sendo o seletor estatístico simples.

### Critérios propostos para uma futura campanha

1. Preservar o GGUF, os tokens de entrada, o corte entre computadores e a precisão. Comparar primeiro somente a reutilização de buffers, depois a fusão e só então os blocos locais. Usar o GGML atual como controle.
2. Separar uma resposta individual, leitura da pergunta e consultas simultâneas. Medir tempo até o primeiro token, intervalos medianos e p95, tokens/s com pausas, tempo de calibração, temperatura e consumo de memória. Onde houver acesso a contadores, observar faltas de cache, ciclos de espera e tráfego de RAM por token.
3. Comparar a melhor configuração fixa, o seletor atual e um eventual modelo aprendido em perguntas fora da calibração. Contabilizar o custo de coletar dados e escolher a estratégia.
4. Verificar cada etapa com a mesma entrada antes de comparar o texto livre. Registrar erros, margens e a primeira divergência. Só atribuir o ganho ao cache se a redução do tráfego ou das esperas acompanhar a melhora de tempo e sobreviver a controles independentes.

Nenhuma dessas novas propostas foi executada ao documentar o brainstorm. Não houve alteração do motor, dos modelos ou da infraestrutura nesta etapa.

## Resultados do laboratório de cache

**30 de dezembro de 2026.** Esta etapa posterior ao brainstorm usa o motor experimental de pesquisa. Os originais GGUF foram conferidos por SHA-256. As rotinas e os argumentos estão no [guia de reprodução](../research/README.md#cpu-cache-and-iq2-experiments). Nenhuma opção experimental foi promovida a padrão do Studio. Os registros agregados abaixo seguem o mesmo critério de retenção deste caderno.

### A tabela de 4,5 KiB e o que funcionou no lugar dela

O [ensaio em C](../research/cache_iq2.c) implementou a conta de Felipe. Uma ativação quantizada Q8_K de 256 componentes produz 128 pares. Para cada par, 18 somas com sinal reversível ocupam 4.608 bytes de resultados em inteiros de 16 bits. Escalas, índices, vetores e acumuladores ocupam memória adicional. O programa refaz as tabelas para cada entrada e bloco necessários. A residência em L1 fica a cargo do hardware.

O código recupera o vocabulário de padrões do próprio GGML. Os 256 padrões, 128 códigos de sinal e magnitudes 8, 25 e 43 foram conferidos contra o [núcleo de CPU b13801](https://github.com/ggml-org/llama.cpp/blob/b13801/ggml/src/ggml-cpu/arch/x86/quants.c). Os [testes de equivalência](../tests/test_cache.py) percorreram as 32.768 combinações, variando escalas e limites dos blocos. Os resultados das rotinas testadas coincidiram byte a byte com o produto nativo nos três computadores. A cobertura do dicionário não esgota todas as ativações possíveis.

O [primeiro ensaio](../research/cache_lab.py) usa a matriz real `gate` do bloco zero do 32B, 27.648 × 5.120, e vetores sintéticos. Medianas em milissegundos após um aquecimento e nove medições em ordem embaralhada. Inclui quantização da entrada e construção das tabelas temporárias. Exclui a reorganização única dos pesos. O executor deste ensaio difere do grafo GGML.

| CPU e threads | GGML | 18 somas | 36 somas | 6 somas e cálculo direto | Cálculo escalar dos pares | AVX2 com índices de 4 bits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| i5, 1 | 14,65 | 156,81 | 78,18 | 436,03 | 239,06 | 6,41 |
| i5, 6 | 2,68 | 28,06 | 14,19 | 76,91 | 42,94 | 3,68 |
| Ryzen Linux, 4 | 5,52 | 49,78 | 22,88 | 127,70 | 81,81 | 3,63 |
| Ryzen Linux, 8 | 5,66 | 43,00 | 18,16 | 103,89 | 69,56 | 3,79 |

As primeiras seis entradas cobriram 61,25% dos pares nas 256 primeiras linhas. Mesmo assim, decidir entre consulta e multiplicação em cada par custou caro. A tabela de 36 itens foi mais rápida que a de 18. A hipótese é que retirar o ajuste de sinal poupou trabalho, mas faltam contadores específicos para atribuir a causa. A rotina de pares segue escalar na consulta. O resultado desfavorável vale para essa implementação.

A alternativa AVX2 prepara uma vez os índices dos seis valores com sinal e os fatores de escala. A instrução de permutação consulta os coeficientes em registradores. As operações vetoriais preservam a ordem das oito acumulações do produto quantizado. As ativações continuam sendo calculadas para cada entrada. O custo foi aumentar a representação de 66 para 138 bytes por bloco, de 36.495.360 para 76.308.480 bytes por matriz completa. O arquivo original permanece intacto. Na série de calibração, a transformação levou 27,48 ms no i5 e 18,74 ms no Linux, fora da alocação inicial. Um dicionário de 32.768 padrões com sinal, sem expansão prévia da matriz, também foi testado.

### Grafo nativo, cache físico e paralelismo

O [grafo GGML](../research/cache_graph.py) chamou o código AVX2 com os próprios trabalhadores nativos, incluindo a quantização por thread. Onze medições após aquecimento. Para a projeção completa do 32B, as saídas coincidiram byte a byte nos controles individuais.

| Configuração | GGML em ms | Índices de 4 bits em ms | Dicionário em ms |
| --- | ---: | ---: | ---: |
| i5, uma thread | 14,714 | 6,529 | 23,312 |
| i5, seis threads | 2,570 | 3,326 | 4,520 |
| Ryzen Linux, uma thread | 11,917 | 8,424 | 15,150 |
| Ryzen Linux, quatro threads | 3,277 | 2,539 | 4,000 |
| Ryzen Linux, oito threads | 3,457 | 2,542 | 4,619 |

No Ryzen Linux com quatro threads houve 22,5% menos tempo de projeção. No i5 com seis, a expansão piorou o tempo em 29,4%. Variar a ordem de acesso em blocos de 8 a 256 linhas e antecipar 2, 4 ou 8 blocos não produziu uma regra geral. Com uma thread no i5 a melhor pré-busca marcou 6,15 ms no ensaio inicial. Com quatro no Linux, 3,63 ms sem antecipação explícita venceram as três distâncias.

No Ryzen Windows Server, a espera e a ordem dos ensaios importaram. Em espera passiva a projeção GGML do 32B ficou em 14,07 ms com uma thread e 14,23 ms com quatro. Inverter a ordem resultou em 14,16 ms com quatro. Em processo separado, 17,58 ms com quatro e 7,15 ms com oito. Sem forçar espera passiva, nove threads sobre oito processadores lógicos deram 3,87 ms nativos e 3,37 ms reorganizados numa rodada. A dispersão impede atribuir isso ao Windows, ao SMT ou à política de espera isoladamente. O servidor tinha outras funções. Os testes de rede mantiveram nove threads em S. Não surgiram núcleos físicos adicionais.

[Contadores Linux](../research/cache_counters.py) do próprio processo, três janelas de 480 ms por método com quatro threads, registraram medianas da razão de faltas de leitura L1 de 1,52% no GGML e 5,05% na variante. A razão genérica de faltas passou de 4,42% para 2,88%. As contagens de instruções por janela foram aproximadamente 22,91 e 7,77 bilhões. As janelas tiveram trabalho variável e contadores possivelmente multiplexados. Não são taxas de L3 nem tráfego de DRAM por token. Escolher sempre a menor taxa L1 privilegiaria o método mais lento neste teste.

### Trabalho em blocos, fusão e custos de memória

- [Buffers e afinidade](../research/cache_explore.py). Com 4.096 linhas por faixa e nove amostras, copiar em série e depois calcular custou 8,17 ms no i5 e 8,05 ms no Linux. Dois buffers alternados sobrepondo cópia e cálculo reduziram isso a 6,31 e 5,83 ms. As leituras diretas nos núcleos físicos disponíveis levaram apenas 2,73 e 3,21 ms. Reservar um núcleo sem copiar levou 3,12 e 4,19 ms. Faixas de 256 e 1.024 linhas também foram ensaiadas. A divisão das tarefas introduz agendamento adicional.
- [FFNs reais](../research/cache_ffn.py). Nos blocos 0, 1 e 16 do 32B, em 13 amostras com quatro threads no Linux, a FFN nativa levou 10,04, 9,72 e 11,28 ms. Reorganizar só `gate` e `up` levou 8,10, 7,73 e 9,36 ms, com igualdade binária. Os dois primeiros usaram `down` Q2_K, o último IQ2_XXS. No arquivo inteiro, as 64 projeções de cada um dos tipos `gate` e `up` são IQ2_XXS. O `down` usa IQ2_XXS em 56 e Q2_K em oito.
- Separar SiLU e multiplicação, medir com e sem as cópias Python de entrada e saída ou encadear o grafo inteiro não trouxe uma vitória consistente. O controle de cópia move as operações para fora do cronômetro, estimando um limite local. Dividir a FFN em faixas de 6, 12, 24 ou 54 blocos de 256, aplicando ativação e contribuição de saída por faixa, piorou as medianas nos seis blocos avaliados entre 14B e 32B. A ordem das somas mudou e introduziu pequenas diferenças numéricas.
- Com quatro entradas independentes, o custo por vetor da projeção 14B no i5 caiu de 1,780 para 0,546 ms, 3,26 vezes a vazão. No 32B, oito entradas reduziram 2,583 para 1,487 ms, com erro relativo de aproximadamente 1,32 × 10⁻⁷. No Ryzen Linux essas oito entradas pioraram 3,223 para 4,244 ms. Um único texto gerado em sequência não fornece oito próximos tokens conhecidos.
- A decomposição SVD sobre 512 × 5.120 coeficientes reais e 64 entradas gaussianas testou postos 16, 64, 128, 256 e 384. Mesmo em 384, o erro relativo das saídas foi 30,07% no 14B e 29,65% no 32B. Os fatores FP32 exigiram 5,87 e 12,8 vezes os bytes dos pesos originais. Esta aproximação foi descartada.

### Rede neural de seleção

O [seletor](../research/cache_learn.py) foi treinado com 110 combinações de máquina, quantidade de linhas e threads, usando só i5 e Linux. A rede de 3 entradas, 12 unidades ocultas e 3 saídas estima os custos relativos do GGML, dos índices expandidos e do dicionário. O programa salva e recarrega os parâmetros em um arquivo privado opcional. A avaliação separou oito larguras inéditas, 88 configurações e 13 medições por configuração. A seleção exige vantagem prevista superior a 5% para trocar o GGML.

| Política | Soma das medianas em ms | Acertos em 88 | Mais de 5% pior que GGML |
| --- | ---: | ---: | ---: |
| GGML sempre | 164,83 | 13 | 0 |
| Um método por CPU | 115,89 | 75 | 12 |
| Largura vizinha medida com as mesmas threads | 114,67 | 79 | 1 |
| Rede neural | 113,97 | 81 | 2 |
| Melhor opção conhecida após medir | 112,94 | 88 | 0 |

A redução de 30,85% sobre o GGML cai para cerca de 0,60% diante do vizinho mais próximo. Os valores somam medianas de projeções com pesos residentes, sem custo de treino, despacho ou expansão. O modelo de seleção não foi validado com CPUs inéditas nem usado para decidir a resposta de um usuário. Temperatura, contadores e rede foram observados separadamente. Não há evidência para migrar trabalho a cada falta de cache.

### Inferência completa e tempo de espera

Usamos o catálogo Qwen2.5 Instruct, contexto de 256 posições, cache KV FP32 e geração gulosa. A primeira pergunta foi “Por que chove?”. Foram 13 posições de entrada, 12 tokens forçados de saída e 11 intervalos medidos por resposta. O decodificador mascara dois terminadores. Um trecho coincidente não comprova qualidade geral. As taxas ativas incluem espera de rede, agendamento e sincronização. Só pausas explícitas para reduzir a temperatura ficam de fora. Não se deve projetar essas taxas para um serviço contínuo.

O [controle local e por SSH](../research/cache_decode.py) manteve quatro núcleos físicos no Linux. Na dupla o i5 recebeu 18 de 54 blocos no 14B e 41 de 108 no 32B. A referência por camada, o grafo encadeado, a entrada em lote de oito seguida de posições individuais e as duplas abaixo geraram os mesmos 12 IDs dentro de cada modelo.

| Modelo e configuração | Tokens/s ativos | Tokens/s com pausas na geração | Primeiro token ativo em s |
| --- | ---: | ---: | ---: |
| 14B local por camada | 3,078 | 3,078 | 4,66 |
| 14B local encadeado | 3,201 | 3,201 | 3,93 |
| 14B local encadeado com lote de entrada | 3,000 | 0,819 | 4,86 |
| 14B dupla SSH | 2,972 | 2,972 | 4,45 |
| 32B local por camada | 1,245 | 0,238 | 10,76 |
| 32B local encadeado | 1,202 | 0,191 | 10,28 |
| 32B local encadeado com lote de entrada | 1,244 | 0,198 | 12,09 |
| 32B dupla SSH | 1,509 | 0,346 | 8,51 |
| 32B dupla SSH, índices expandidos no Linux | 1,484 | 0,358 | 9,44 |

O SSH usou um fluxo binário autenticado sem abrir um serviço adicional. As duas execuções do 32B enviaram os mesmos 2.930.933.760 bytes de pesos. A preparação dos grafos e da distribuição levou 34,12 e 65,89 s. A segunda variante manteve cerca de 6,06 GB adicionais em pesos expandidos. Mapeamento, pressão de memória, aquecimento e estado dos arquivos também variaram. O ganho de uma camada isolada não se repetiu nessa dupla.

### Comparação direta com o terceiro computador

O [controle TLS](../research/cache_cluster.py) iniciou os dois Windows uma vez por modelo. Em cada posição a atenção e o KV ficam no Linux. A dupla divide a FFN entre i5 e Linux. O trio desloca uma faixa do Linux ao Windows Server. Cada auxiliar recebe um vetor, calcula sua parte e devolve um vetor. O vocabulário também é particionado. A dupla deixa o terceiro processo ocioso. Usamos 6 threads em W, 4 núcleos físicos em L e 9 threads em S sobre 8 processadores lógicos. As frações da FFN em ordem W, L e S foram 18, 24 e 12 blocos no 14B e 41, 40 e 27 no 32B.

Rodamos “Por que chove?” na dupla seguida do trio e “Por que neva?” no trio seguido da dupla. Cada linha agrega 22 intervalos divididos pelo tempo total correspondente, com p95 por posto mais próximo. A preparação de ambas as disposições levou 42,18 s no 14B e 76,10 s no 32B, excluída das taxas. O tempo até o primeiro token parte de um modelo aquecido. Pausas antes de começar o cronômetro e o tempo de outros modos não entram nas linhas.

| Modelo e participantes | Tokens/s ativos | Tokens/s com pausas | Primeiro token ativo médio em s | p95 ativo em ms |
| --- | ---: | ---: | ---: | ---: |
| 14B dupla | 3,022 | 1,291 | 3,93 | 409 |
| 14B trio | 3,373 | 3,373 | 3,53 | 339 |
| 32B dupla | 1,520 | 0,200 | 8,27 | 710 |
| 32B trio | 1,979 | 0,600 | 6,36 | 595 |

O terceiro PC aumentou a taxa ativa agrupada em 11,6% no 14B e 30,2% no 32B. As quatro comparações entre dupla e trio coincidiram nos 12 IDs. O tempo médio de FFN por token caiu de 204,5 para 178,5 ms no 14B e de 485,2 para 337,5 ms no 32B. A espera residual dentro dessa etapa subiu de 11,6 para 43,1 ms e de 12,4 para 37,6 ms. O cálculo simultâneo compensou essa espera nas perguntas medidas.

Cada configuração teve só duas perguntas. No 14B, a vantagem ativa do trio sobre a dupla variou de cerca de 3% a 20%. No 32B, a dupla levou 8,30 e 69,83 s reais até o primeiro token, mesmo com tempos ativos de 8,30 e 8,23 s. A diferença entre taxas com pausas é muito sensível ao momento em que o coordenador esquenta. O laboratório acionava a pausa a partir de 71 °C observados e retomava a 56 °C ou menos. A leitura ocorre entre operações e permite picos acima do limiar. A medição local em quatro núcleos não foi intercalada com a rede. Não há controle que atribua diferenças apenas ao sistema operacional.

### Reorganização simultânea dos dois Ryzen no 32B

O segundo passo conservou a divisão de 41, 40 e 27 blocos e aplicou os novos índices em `gate` e `up` das 64 camadas, primeiro em L e depois também em S. O i5 continuou usando o GGML original. O segundo auxiliar usou os pesos que já havia recebido. Não houve nova transmissão das matrizes.

| Trio 32B | Chuva, ativos | Neve, ativos | Conjunto ativo | Conjunto com pausas na geração | p95 ativo por token | FFN média por token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GGML | 1,886 | 2,081 | 1,979 | 0,600 | 595 ms | 337,5 ms |
| Índices em L | 2,214 | 1,951 | 2,074 | 0,684 | 634 ms | 312,5 ms |
| Índices em L e S | 2,217 | 2,295 | 2,255 | 2,255 | 478 ms | 285,6 ms |

As colunas de taxa usam tokens/s. A modificação conjunta ganhou 14,0% sobre o mesmo trio e 48,4% sobre a dupla GGML em tempo ativo, mantendo os 24 identificadores das duas respostas do trio. O ganho de 81,2% sobre a referência isolada de 1,245 token/s é apenas indicativo. A referência usou uma pergunta, em outra rodada. A meta de 2,5 tokens/s sustentados continua aberta.

A preparação adicional durou 11,28 s em L e 1,49 s em S. As cópias expandidas exigiram aproximadamente mais 3,62 GB e 2,44 GB, respectivamente. A variante conjunta foi a última, sempre com pesos já carregados. Não houve espera térmica durante seus 22 intervalos de geração, mas a segunda pergunta esperou 38,99 s pelo primeiro token, dos quais 6,43 s ativos. A campanha TLS do 32B somou 247,89 s de pausas e pico observado de 77,25 °C no Linux. Repetir com a ordem dos três métodos sorteada é necessário para separar o ganho do estado térmico e da residência em memória. A economia ativa observada de cerca de 62 ms por intervalo levaria aproximadamente 206 intervalos para pagar 12,77 s de preparação se o ritmo se mantivesse. Isso é uma projeção.

### Cache do contexto em perguntas diferentes

O 14B processou perguntas sobre chuva, neve e granizo com a mesma instrução inicial. As duas últimas foram executadas aproveitando o prefixo e de novo desde a posição zero. Reutilizaram 29 das 37 posições. Os seis tokens de saída de cada repetição coincidiram. Os três assuntos começaram com a mesma sequência de seis tokens, por isso esse controle curto tem baixo poder para detectar erros de conteúdo. O teste seguinte altera a resposta correta.

| Pergunta | Primeiro token ativo sem reutilizar | Com reutilização | Razão |
| --- | ---: | ---: | ---: |
| Neve | 10,47 s | 2,19 s | 4,78× |
| Granizo | 10,05 s | 2,41 s | 4,16× |
| Média das esperas | 10,26 s | 2,30 s | 4,46× |

O mecanismo evita reprocessar posições idênticas no cache de chaves e valores da atenção. Não guarda a resposta nem controla diretamente o cache físico da CPU. As consultas com reaproveitamento precederam os respectivos controles. Na rodada de neve, o controle completo levou 33,01 s com pausas. O teste de granizo com reutilização esperou durante a geração. Medir somente o primeiro token deixa essa espera de fora.

### Dois problemas com resposta verificável

O [desafio reproduzível](../research/cache_challenge.py) representa cinco tarefas indivisíveis A a E em três PCs W, L e S. Cada tarefa deve ser atribuída a uma única máquina. As máquinas trabalham em paralelo e executam suas tarefas em série. Minimiza-se o maior tempo entre elas e, em caso de empate, a soma dos tempos. Os números são dados artificiais da pergunta em segundos. Não são medições dos computadores.

| Tarefa | W | L | S |
| --- | ---: | ---: | ---: |
| A | 6 | 8 | 10 |
| B | 4 | 9 | 7 |
| C | 8 | 4 | 6 |
| D | 9 | 4 | 7 |
| E | 12 | 10 | 5 no primeiro caso, 19 no segundo |

A enumeração independente de 3⁵ = 243 distribuições por cenário encontrou os seguintes resultados. Os modelos receberam apenas o enunciado.

- **Caso A.** `WWLLS=10`. W termina em 10 s, L em 8 s e S em 5 s.
- **Caso B.** `WWSSL=13`. W e L terminam em 10 s cada e S em 13 s. `LSSLW` também termina em 13 s, mas a soma é 37 s contra 33 s, perdendo o desempate.

O teste exige na primeira linha cinco letras dos PCs na ordem das tarefas e o prazo. A geração mantém 12 tokens, mesmo se a resposta começar a se repetir. O formato, o valor e a distribuição são avaliados separadamente na interpretação. O caso A tem 135 tokens de entrada. O B tem 136. Na primeira execução de B, o sistema mantém 128 posições idênticas de A e calcula as oito seguintes. A segunda execução de B começa na posição zero. O teste compara os 12 IDs gerados antes de aceitar a reutilização. Uma coincidência indica consistência nesse recorte e pode ocorrer mesmo quando a resposta está errada.

Nos dois desafios o trio usou dois núcleos físicos no Linux para conter o aquecimento, seis threads no i5 e nove no Windows Server. No 14B foram 20, 17 e 17 blocos de FFN em W, L e S. No 32B foram 41, 40 e 27, com índices expandidos nos dois Ryzen. A montagem inicial levou 81,42 s e 74,54 s, respectivamente, mais 5,57 s de reorganização no 32B. São ensaios de comportamento sob carga. As divisões e os núcleos diferem do controle de velocidade com perguntas curtas.

| Modelo e caso | Primeiro token ativo | Primeiro token com pausas | 12 tokens com pausas desde o início da entrada | Geração ativa em tokens/s |
| --- | ---: | ---: | ---: | ---: |
| 14B A | 45,26 s | 70,29 s | 74,09 s | 2,90 |
| 14B B com prefixo | 2,61 s | 2,61 s | 19,18 s | 2,72 |
| 14B B do zero | 45,14 s | 91,47 s | 95,52 s | 2,71 |
| 32B A | 97,70 s | 309,73 s | 317,60 s | 1,40 |
| 32B B com prefixo | 5,48 s | 18,75 s | 26,75 s | 1,37 |
| 32B B do zero | 105,11 s | 304,13 s | 312,03 s | 1,39 |

Em B, a razão entre os tempos ativos até o primeiro token foi 17,28× no 14B e 19,18× no 32B. No trecho de 12 tokens incluindo a entrada e excluindo as pausas, o 14B passou de 49,20 para 6,66 s e o 32B de 113,01 para 13,48 s. A maior economia veio de processar só oito posições. O ganho depende da extensão do prefixo idêntico e desaparece se a entrada muda desde o início. A sessão de desafios do 14B teve pico de 75,50 °C e 83,88 s de pausas. No 32B foram 80 °C e 424,32 s. A maior pressão térmica do controle longo amplifica a diferença de tempo de relógio.

O 14B respondeu `C=B=D=A=E=10` e `C=B=A=D=E=12`. O 32B respondeu `S=C-B-D-A-E=12` e `S=C-B-D-A-E=19`. Nenhuma primeira linha forneceu a atribuição pedida. Só o número do 14B no caso A coincidiu com o ótimo. Os dois modelos alteraram a resposta ao custo modificado. Com e sem reaproveitamento de contexto, cada modelo produziu os mesmos 12 IDs em B.

Isso elimina uma explicação específica da falha nesses exemplos. Refazer o prefixo não corrigiu a resposta. Ainda faltam controles com a mesma pergunta no motor local de referência, variação de instrução e geração livre até o terminador para investigar outras causas. O resultado de quatro saídas curtas não mede qualidade geral nem isola o efeito da quantização. Para decisões pequenas como esta, a enumeração fornece o resultado matemático e pode validar qualquer sugestão do modelo.

Na leitura do enunciado A do 32B, uma amostra de 90,07 s em Linux acompanhou apenas o processo do ensaio e contagens globais de CPU. Foram dois eventos de falta de página maior e 143.360 bytes de leitura atribuída ao processo. Em 28 intervalos de um segundo acima de uma CPU ocupada pelo processo, a mediana foi 1,90 CPU. Em 57 intervalos abaixo de 0,05 CPU, a mediana foi zero. O sensor variou de 54,38 a 76,13 °C. As esperas térmicas registradas pelo laboratório dominaram o tempo nesse trecho. Essa observação não exclui outras fontes de espera no restante do teste nem diagnostica o sistema físico de refrigeração.

### Decisão técnica

Priorizar o reaproveitamento de prefixos idênticos dentro da mesma sessão. Associar cada cache ao modelo, à sequência exata de IDs, à configuração da inferência e à autorização da conversa. Invalidar após a primeira diferença. Confirmar o ganho dos índices de quatro bits em corridas longas com ordem alternada e reservar memória antes de convertê-los. Manter o caminho GGML para o i5 com seis threads. Decidir a distribuição por tempo de resposta completo e memória disponível. Deixar a rede de seleção em avaliação até que supere consistentemente a consulta simples por largura. A divisão dinâmica por faltas de cache, uma rotina integralmente fundida em registradores e um controlador treinado com temperatura e rede ainda não foram demonstrados.

### Validação e encerramento da campanha

Passaram 43 testes Python no Windows local, incluindo os 10 testes de cache. Estes 10 também passaram no Linux e no Windows Server. A conferência de 1.431 registros históricos terminou sem divergência de saída no controle interno do arquivo. Essa conferência não reexecutou os modelos. As permissões temporárias da conexão TLS foram retiradas após a autenticação dos dois auxiliares, com estado do firewall conferido contra a leitura prévia. Os processos de teste terminaram e a sessão WinRM foi fechada. Mantivemos os dois GGUF originais no Linux.

## Chat Qwen 32B no Windows

Em 30/12/2026, integramos o Qwen2.5-32B-Instruct IQ2_XXS ao [chat experimental](../research/chat_desktop.py). O modelo original de 9.028.250.496 bytes permanece no Linux. Antes de distribuir os pesos, o coordenador confere o tamanho e o SHA-256 do arquivo. A interface fica neste PC e abre desconectada. O programa é separado do executável 0.9. O [guia de preparação](../research/README.md#interactive-qwen-32b-lab-on-windows) descreve as dependências.

### Escolha do perfil

O perfil inicial é **3 PCs · Otimizado**. A escolha vem dos dois ensaios curtos anteriores, com **2,255 tokens/s** na geração com índices completos nos dois Ryzen. Esse valor exclui a leitura da pergunta e o carregamento. As conversas desta etapa geraram apenas um token de texto por resposta. Elas permitem medir a espera, mas não estimar a taxa sustentada de geração.

| Participante | Trio | Dupla |
| --- | --- | --- |
| Windows local, i5 | 41 blocos da FFN, GGML, 6 threads | 41 blocos, GGML, 6 threads |
| Linux, Ryzen | 40 blocos, 4 núcleos físicos, índices conforme a RAM | 67 blocos, 4 núcleos físicos, GGML |
| Windows Server, Ryzen | 27 blocos, índices nas 64 camadas, 9 threads em 8 lógicos | Ausente |

Em cada uma das 64 camadas dividimos os 108 blocos da FFN de uma única resposta. O Linux conserva a atenção e o cache de contexto. Dividimos também a projeção de saída. Para conversar, reabilitamos os identificadores de fim de resposta que a comparação de comprimento fixo suprime. A geração escolhe o token de maior pontuação. O histórico fica em memória, sem gravação automática em arquivo. O cache reaproveita somente o prefixo idêntico dos IDs efetivamente calculados na sessão. Interromper uma resposta invalida o prefixo calculado. **Nova conversa** limpa o histórico lógico.

O orçamento de 256 tokens inclui histórico, marcadores de papéis, pergunta e reserva de resposta de 16 a 192 tokens, com 96 iniciais. A interface avisa quando descarta turnos antigos inteiros e pede para encurtar uma mensagem que não cabe sozinha. A sessão libera os participantes após 15 minutos sem comandos enquanto aguarda a próxima pergunta. Uma resposta em andamento pode durar mais.

### Conexão e proteção dos participantes

- **Conectar** no trio exige confirmar a conexão temporária e autorizar o Windows Server na janela local de credenciais. Após corrigir o carregamento do módulo de segurança no Windows PowerShell 5.1, o WinRM iniciou e encerrou o auxiliar temporário. A senha não integra o perfil do aplicativo. Os binários e o perfil privado ficam em `.somar/chat`, fora do controle de versão.
- O trio permite TCP 49327 na interface selecionada do Linux apenas para os dois endereços Windows durante o estabelecimento do TLS. A autorização foi removida antes da leitura do modelo. A dupla usa um túnel SSH com endereços de loopback e dispensa essa alteração. Ao final, o estado do UFW coincidiu com a leitura prévia, sem escuta na porta nem diretórios temporários da sessão no Linux. O auxiliar do Windows Server confirmou a limpeza. Uma interrupção abrupta da máquina durante a conexão exige conferir o firewall.
- O i5 exige 4.090 MiB disponíveis, o Windows Server 6.250 MiB e o Linux 5.800 MiB no trio ou 7.400 MiB na dupla. A cada 34 MiB adicionais acima da base do trio, habilita-se mais uma camada com índices no Linux, até 64. A versão final usa a menor disponibilidade entre as leituras anterior e posterior à verificação do modelo. São margens experimentais, sujeitas à carga concorrente.
- O primeiro trio encontrou outro modelo em uso no Linux. Durante o ensaio, o uso global da swap passou de cerca de 2,2 GiB para perto dos 4 GiB disponíveis, mesmo com a swap do processo de inferência desativada. O limite individual não impede que outros processos sejam paginados. Para reduzir a pressão, limitamos a memória do grupo ao menor valor entre 10.240 MiB e a disponibilidade inicial menos 1.400 MiB. O programa agora solicita ao sistema que libere páginas já verificadas ou repassadas e interrompe a sessão se a RAM disponível cair abaixo de 1.150 MiB ou a swap livre diminuir mais de 320 MiB. Esse segundo alerta tem alcance limitado se o sistema já começa com pouca swap livre.
- **Revalidação parcial**. Aplicamos as novas proteções depois de encerrar o trio. A dupla completou as duas perguntas com elas. O trio ainda precisa ser repetido com a nova política. Após a dupla, havia 8.766 MiB de RAM disponível e 3.927 de 4.095 MiB de swap em uso. Não paramos os serviços existentes nem esvaziamos a swap. A proteção térmica do Linux solicita pausa a partir de 71 °C e retoma a 56 °C. O sensor chegou a 79,5 °C em uma verificação da dupla. O limiar entre verificações não é um teto físico.

### Tempos observados no chat

Teste pelo mesmo controlador que o botão utiliza, com reserva de oito tokens no roteiro. Do início da conexão até ficar pronto, o trio levou 197 s incluindo a autorização humana, e a dupla levou 96 s. Os tempos abaixo começam depois do carregamento. As pausas estão incluídas no total.

| Configuração e pergunta | IDs lidos / reutilizados | Primeiro token | Total | Pausa térmica | Resposta |
| --- | ---: | ---: | ---: | ---: | --- |
| Trio, pergunta inicial | 25 / 0 | 32,96 s | 33,74 s | 0 s | 5 |
| Trio, continuação curta | 47 / 26 | 10,55 s | 11,03 s | 0 s | 4 |
| Dupla, pergunta inicial | 25 / 0 | 109,38 s | 110,10 s | 73,11 s | 5 |
| Dupla, continuação explícita | 51 / 26 | 67,65 s | 68,31 s | 52,34 s | 7 |

Ambos acertaram “Quanto é 2 + 3? Responda apenas com o número.”. Descontando apenas as pausas registradas, foram 33,74 s no trio e 36,99 s na dupla. Da diferença de 76,36 s percebida na primeira pergunta, 73,11 s correspondem às pausas da dupla. Somando a inicialização ao primeiro turno, a dupla terminou antes nesse ensaio. Para conversas de vários turnos, a preparação é compartilhada. É preciso comparar sessões mais longas com ordem alternada e condições térmicas semelhantes.

O trio respondeu **4** a “E mais 2? Apenas o número.”. Esperávamos **7**. A dupla respondeu **7** a “Some 2 ao resultado anterior. Responda só com o número.”. Houve reutilização de 26 IDs em ambos. A instrução também mudou, portanto não podemos atribuir o erro ao número de PCs, ao cache ou à quantização. Para isolar a causa, repetir as duas formulações em ambos os perfis, sem e com reaproveitamento, comparando os IDs com uma execução local de referência.

A revisão final passou em 52 testes Python no Windows, incluindo os casos nativos e a simulação de falha parcial de autorização do firewall. Um teste separado da interface simulou envio, exibição incremental, pausa, limpeza e encerramento. A verificação dos 1.431 registros históricos encontrou zero divergências internas. As verificações automatizadas não repetem a inferência física nos três computadores.

## Matrix 1.0.0-rc1

Em 30/12/2026, o protótipo passou a ter [instalador por usuário](../research/mesh_setup.iss), inicializador em C, chat de mesa e painel HTTP restrito ao loopback. A versão é experimental e separada do Studio 0.9. Não há instalação permanente nos servidores. Os auxiliares começam sob demanda. A interface, a preparação dos grafos, o transporte e parte do controle continuam em Python. O [executor em C](../research/step.c) percorre 64 camadas, chama GGML diretamente e combina as contribuições em FP32. O transporte usa callbacks. A variante Assembly substitui somente a soma vetorial. Os perfis antigos com coordenação Linux mantêm o motor anterior.

### Protocolo e comparação

Executamos Qwen2.5-32B-Instruct IQ2_XXS sem GPU. Em cada comparação, “Por que chove?” e “Por que neva?” usaram 13 IDs de entrada e oito de saída. Inverteu-se a ordem das variantes na segunda pergunta. Cada taxa divide 14 intervalos pelo tempo acumulado de geração posterior ao primeiro token. O tempo total médio inclui a leitura do prompt e a geração, excluindo inicialização e cópia de pesos. Oito tokens produzem trechos de texto e não respostas completas. Os testes são curtos, sequenciais, com outros serviços ativos e sem isolamento do efeito de temperatura, frequência ou carga de fundo.

| Coordenador e divisão dos 108 blocos FFN | Variante | Tokens/s | Primeiro token médio | Total médio |
| --- | --- | ---: | ---: | ---: |
| i5, W18 S90 | Controle GGML | 0,636 | 20,21 s | 31,22 s |
| i5, W18 S90 | Transições em C | 0,664 | 19,12 s | 29,67 s |
| Server, W48 S60 | Controle GGML | 0,877 | 18,59 s | 26,56 s |
| Server, W48 S60 | Transições em C | 0,910 | 14,37 s | 22,06 s |
| Server, W32 S76 | Transições em C, 4 threads no Server | 0,707 | 18,62 s | 28,53 s |
| Server, W32 S76 | Laço em C, 9 threads no Server | 1,158 | 12,47 s | 18,52 s |
| Server, W32 S76, 9 threads fixas | Controle GGML | 1,216 | 10,78 s | 16,54 s |
| Server, W32 S76, 9 threads fixas | Laço em C | 1,247 | 9,98 s | 15,59 s |
| Server, W32 S76, 9 threads fixas | Laço em C e soma em Assembly | 1,260 | 9,94 s | 15,50 s |

O controle também usa multiplicações nativas GGML. A mudança de 0,707 para 1,158 alterou a largura da CPU e o laço conjuntamente. Com nove threads fixas, o ganho observado de C sobre o controle foi de 2,5% na geração. A soma em Assembly acrescentou 1,1% na taxa agregada e perdeu do C em uma das duas perguntas. Todos os 16 IDs das duas perguntas coincidiram nesse ensaio. A mediana de quatro projeções FFN em duas ordens no Server foi de 27,15 / 18,43 / 10,14 / 9,54 / 8,98 ms para 2 / 4 / 6 / 8 / 9 threads no recorte de 76 blocos. O perfil com Server coordenando recalibra antes do chat. Nove threads compartilham oito processadores lógicos.

O [microteste](../research/mesh_asm.py) mediu 21 pares de 4.000 somas de 5.120 valores por variante, em ordem alternada. Os resultados finais de cada par coincidiram bit a bit. No i5, C e Assembly levaram respectivamente 787 e 801 ns para duas contribuições, 1.060 e 1.024 ns para três. No Ryzen Linux foram 693 e 661 ns para duas, 847 e 851 ns para três. A maior economia extrapolada no i5 foi de 0,0023 ms por token. Essa magnitude não explica a variação da inferência completa. Mantivemos C como padrão.

### O Linux como participante opcional

Com o i5 coordenando, o terceiro computador assumiu 18 dos 90 blocos do Server. A geração foi de 0,683 para 0,774 token/s, enquanto o tempo médio até oito tokens subiu de 29,56 para 30,10 s. O Linux chegou a 56,25 °C. A continuação sobre neve mudou.

Com o Server coordenando, a divisão W32 S76 pode passar a W32 S58 L18. O i5 transporta as ativações por SSH, soma a contribuição do Linux à sua e responde ao servidor. A reserva de pesos permite devolver os 18 blocos ao Server sem mover o contexto. O seletor considera a temperatura e a memória informadas pelo participante. Quando há intermediação pelo i5, a leitura térmica é do Linux e a de memória disponível é do i5. Suspende o uso do auxiliar a partir de 67 °C ou abaixo de 1.100 MiB. Retoma a até 56 °C e ao menos 1.400 MiB. Uma falha de transporte ainda pode encerrar a sessão.

- Antes de compactar o fragmento do Linux, a dupla registrou 1,262 token/s contra 0,810 do trio. Houve quatro trocas de divisão e 1.207 execuções no Linux. O pico observado foi de 50,75 °C. As trocas ocorreram sob variação de memória. Não houve comprovação de retirada por temperatura em carga real.
- A verificação do modelo inteiro e o acesso às colunas intercaladas pressionaram a memória do Linux. A swap global passou de aproximadamente 2,4 GiB a 3,5 GiB em uma das rodadas. Não alteramos serviços nem esvaziamos a swap. O caminho opcional ganhou um limite de 2.500 MiB no grupo de processos e um arquivo compacto de 1.276.280.160 bytes. A criação e abertura levaram 92,75 s e a segunda abertura, 2,15 s. Duas verificações percorreram as 64 camadas com vetor nulo.
- Após compactar, a dupla registrou **1,318 token/s e 16,83 s** e o trio **0,877 token/s e 22,23 s** até oito tokens. O Linux fez 2.560 operações, atingiu 50,5 °C e não registrou pausa. O trio terminou a primeira sequência com os mesmos IDs, mas produziu “Neve ocorre devido a um” em vez de “Neve ocorre devido à seguint” na segunda. A alteração na ordem das somas é uma hipótese. Essa amostra não isola a causa. O custo do intermediário SSH continua presente.

A rede com três PCs já chegou a 2,255 tokens/s em uma campanha anterior com outra rota, outros kernels e outro estado térmico. Não há evidência de superioridade geral de Windows ou Linux. As medições recentes favorecem os dois Windows para a conversa interativa neste arranjo. O modo automático utiliza os resultados locais gravados das duplas aprovadas e a memória disponível. A seleção é feita na conexão e não aprende continuamente com as conversas.

### Falhas e limites da instalação

O i5 como coordenador com apenas Linux de auxiliar sofreu pressão de memória. Interrompemos o ensaio. Também descartamos duas tentativas com o i5 recebendo 48 blocos após atingir a proteção de memória. O chat final usa 32 como auxiliar, seis threads no i5 e mapeamento de leitura no Windows. A partição temporária de 48 blocos deu lugar à de 32, reduzindo 1.129.185.280 bytes. A partição do i5 como coordenador ocupa 2.676.583.296 bytes. Os dois Windows usam somente seus caches depois de preparados. A primeira cópia do GGUF para o Server levou 103,16 s, com uma verificação posterior em 9,21 s. A leitura térmica dos Windows não estava disponível. Zero pausa registrada não comprova ausência de redução de frequência.

O Windows interrompeu a primeira tentativa de transmissão ao remover a autorização após a conexão. Com autorização específica, a regra temporária TCP 49328 permaneceu apenas durante cada sessão, restrita ao endereço do i5, IP do Server e executável efêmero. A preparação da conexão usa WinRM e autenticação na janela local. O pacote não contém pesos, chaves, endereços ou perfil do laboratório. A sessão do laboratório usou um canal WinRM já autenticado para os ensaios em sequência. O instalador é para Windows x64, sem assinatura digital. Os caminhos de produção, sensores dos dois Windows, a execução isolada completa neles, sessões longas e mais de três máquinas continuam sem validação nesta versão.

### Conferência do pacote instalado

O instalador por usuário SOMAR Matrix 1.0.0-rc1 x64 retornou 0 e o atalho abriu o runtime próprio na sessão interativa. O SHA-256 do pacote local é `8bd75eeeb3e00bcb6ae89e1dd9cc3cbb1d93f9aff13f57d2eba6f9ae597a7730`. Selecionamos o modo automático com tempos privados desta bancada. O perfil preferido foi o Server coordenando, com 32 blocos no i5 e 76 no Server. O Linux fica fora da inferência. O instalador genérico não inclui esses tempos nem configura PCs de terceiros automaticamente.

O controlador instalado recebeu duas perguntas reais pelo roteiro de teste e canal WinRM já autenticado. O fragmento local definitivo de 2.264.317.280 bytes foi conferido em 5,12 s e o GGUF remoto em 6,24 s. “Quanto é 2 + 3? Responda apenas com o número.” retornou 5 em 19,97 s. “Some 2 ao resultado anterior. Responda só com o número.” retornou 7 em 19,19 s, com 26 de 51 IDs reaproveitados. Esses turnos de um token verificam integração e continuidade. Os ensaios de taxa anteriores recortavam a mesma faixa de 32 blocos de um cache de 48. A mudança final para 32 blocos compactos e o mapeamento somente leitura foram verificados nessa conversa, sem repetir toda a matriz de desempenho.

Passaram 59 testes locais, sete deles repetidos no runtime instalado. No painel local testamos abertura, recusa de requisição sem autorização, troca de perfil, cancelamento e encerramento em navegador, com larguras de 1.240 e 375 pixels. A conversa real usou o controlador do aplicativo. Não automatizamos a digitação de senha nem a conversa completa pelo navegador.

O WinRM encerrou com zero regras e escutas de teste no Windows Server e sem pastas temporárias do auxiliar. O estado do UFW coincidiu com o anterior. No Linux restaram 8.346 MiB de RAM disponível e 3.572 de 4.095 MiB de swap usada. O sistema mantém as páginas conforme sua própria política. Não houve limpeza forçada.

## Matrix 1.0.0-rc2 · Conexão pelo chat

O indicador do i5 ficou visível por 461 s na captura do usuário. A partição local já havia sido lida. O OpenSSL do Git para Windows herdava a entrada do controlador, que também era lida pela thread de comandos do chat. O ensaio da rc1 usou uma sessão já autenticada sem reproduzir essa disputa pela entrada.

Reproduzimos a partida com o runtime instalado, mantendo o canal de comandos aberto. Em duas tentativas com a entrada compartilhada e uma com apenas a saída isolada, o processo atingiu o limite experimental de 4 s. Isolar apenas a entrada permitiu gerar o certificado em 0,37 s. Com entrada e saída isoladas e execução em lote, foram 0,42 s. As medições são da criação local do certificado, sem inferência.

Na rc2, o OpenSSL executa em lote com canais independentes e limite de 15 s. O chat informa a porcentagem da verificação local e distingue certificado, preparação do auxiliar e autorização. O cancelamento durante a verificação ou a janela de credenciais impede a abertura da sessão remota. A janela expira em cinco minutos. O canal seguro e as restrições da regra temporária foram mantidos.

O instalador x64 por usuário retornou 0. O perfil e os tempos privados foram preservados. Passaram os 63 testes do projeto e 11 deles foram repetidos no runtime instalado. Um teste local com a entrada do chat aberta preparou o certificado e o pacote em 2,16 s. SHA-256 do instalador sem assinatura digital `dfb4a2618b9a4b1d0dfb03544a64a1b1b7a78e791eb900394ffc30d0cef76b36`.

No ensaio com a partição real de 2.264.317.280 bytes, a verificação levou 5,17 s. Com o acesso remoto substituído por um programa local inerte, o controlador completou a preparação em 6,77 s. A leitura contínua dos eventos é necessária para reproduzir o comportamento do desktop. Um primeiro roteiro de teste que aguardava o fim do processo antes de consumir os eventos encheu o canal de saída e foi descartado. O cancelamento pelo canal real de comandos funcionou tanto a 10% da leitura quanto na criação do certificado, sem iniciar o PowerShell remoto.

Na tentativa pelo botão da interface instalada, o primeiro diálogo de confirmação permaneceu aberto por 314 s. O ensaio foi cancelado antes da autorização do Windows e da criação de qualquer sessão remota. A nova versão ainda precisa de validação até a primeira resposta em dois PCs. As medições locais deste ajuste não demonstram mudança na taxa de geração.

## Matrix 1.1.0-rc1 · 30/12/2026

Desktop e Studio mostram “Pensando...” até o primeiro texto visível. O marcador sai também em cancelamento, erro e encerramento. A seleção de contexto por sessão admite 256, 1.024 e 2.048 tokens. A biblioteca step requer ABI 2 e máscaras do mesmo tamanho do KV. Compilamos step.c com Zig 0.13.0, alvos x86_64-windows-gnu e x86_64-linux-gnu.2.31, opções -mavx2 -O3 -ffp-contract=off -fno-fast-math -shared -s.

O motor adaptativo calibra threads em cada participante, aquece as projeções FFN e conserva os gráficos e índices selecionados em RAM durante a sessão. Testa gate e up IQ2_XXS com índices AVX2 no laço nativo. Exige vantagem no ensaio de calibração, igualdade binária no vetor de controle de cada projeção mantida e margem de RAM. O número de projeções preparadas varia entre partidas. Os pesos originais são preservados. A comunicação tem uma operação de cada vez por participante, com tarefas concorrentes para envio e coleta. Em Trio · Server a conexão TLS vai direto do Windows Server ao Linux, com autorização temporária 49327 somente para o servidor durante a conexão. O i5 continua usando 49328 com o Server durante a sessão. O modo Automático continua limitado aos dois Windows. Os perfis antigos com coordenação Linux preservam sua própria lógica de seleção.

### Campanha com o Qwen2.5 32B IQ2_XXS

Foram 24 execuções independentes quanto à posição do KV, na mesma sessão aquecida. Duas perguntas de contagem de 30 tokens, com inícios em 1 e 2, ordem das quatro configurações invertida na segunda rodada e limites de 32, 64 e 128. O comando de laboratório usa mesh_trials.py com --independent e requer um auxiliar WinRM autorizado. O Server coordenou. Os pesos permaneceram preparados inclusive nos controles. A dupla ativa usou 32 blocos no i5 e 76 no Server, com Linux conectado em espera e zero cálculos nele. O trio usou 32, 58 e 18, respectivamente em i5, Server e Linux. O controle original usou GGML e o mesmo caminho direto, com envio síncrono. A campanha mede o efeito conjunto do ajuste matemático e do transporte assíncrono. Não reconstrói o programa da versão anterior. Houve outras atividades de desenvolvimento no PC e duas sequências por tamanho. A taxa divide o total de intervalos de geração pelo tempo de geração, sem o primeiro token. Os demais tempos são médias em segundos, incluindo leitura da pergunta nas três últimas colunas.

| Participantes ativos e motor | Tokens/s | Primeiro token | 32 | 64 | 128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dupla original | 1,150 | 25,96 | 51,50 | 81,84 | 136,77 |
| Dupla adaptativa | 1,181 | 24,81 | 49,42 | 78,34 | 133,79 |
| Trio original | 1,333 | 21,61 | 44,55 | 69,15 | 116,96 |
| Trio adaptativo | 1,414 | 20,69 | 41,84 | 65,80 | 110,70 |

O trio adaptativo gerou 19,7% mais tokens por segundo que a dupla adaptativa e 6,1% mais que o trio original. O primeiro teste curto da dupla perdeu taxa com a adaptação. A referência histórica de 2,255 tokens/s em trechos curtos e a meta de 2,5 sustentados não foram alcançadas. Cada motor com três participantes mobilizou 39.808 operações no Linux. Na calibração desta sessão o i5 usou 6 threads e nenhum índice, o Server 9 e 19 projeções preparadas entre as duas divisões, o Linux 8 e 26 projeções. Houve mínimos de 653 MiB disponíveis no Server e 882 no i5. A temperatura máxima amostrada no Linux foi 61 °C, sem pausa registrada.

Os 12 pares com o mesmo número de participantes tiveram saídas textuais idênticas entre motores. A segunda pergunta teve uma vírgula de diferença na introdução entre dupla e trio, afetando o ponto de corte. Corrigimos a pontuação automática para excluir a introdução e o último número possivelmente incompleto. A recontagem das respostas preservadas encontrou 420 de 420 inteiros completos em ordem. Há prefixos repetidos e duas tarefas simples. O teste não mede qualidade geral do modelo.

### Limites e validação

Após a campanha ampliamos a telemetria. As duas CPUs Windows ficaram sem leitura direta. O desktop identifica a zona ACPI separadamente, sem usá-la para controlar a temperatura da CPU. O monitor usa k10temp no Linux e consulta provedores WMI compatíveis de LibreHardwareMonitor ou OpenHardwareMonitor quando disponíveis nos Windows. Não instalamos drivers. Na dupla com janela de 2.048 e no trio com janela de 1.024, testamos posições de fronteira e uma pergunta curta que retornou 5 para 2 + 3. Não preenchemos as janelas com conversas integrais. Também verificamos posições 0 e 255 no trio coordenado pelo i5.

Passaram 76 testes locais e 24 deles no runtime instalado. O Studio foi testado em 1.240 e 375 pixels com sessão simulada. No fim não havia regras, escutas ou auxiliares de teste nos servidores. O instalador Windows x64 retornou 0, preservou os perfis privados e continua sem assinatura digital. SHA-256 do pacote `051f03cb7e7992c23cd5f6526cd78bca68fecb0b288d11cfdea031bd3690561a`.

### Ensaio separado da UHD 630

O driver Intel 31.0.101.2140 informou 23 unidades de cálculo ao OpenCL, SVM de granularidade fina em buffers e grupos de até 256 itens. Com a mesma matriz INT8 de 256 × 5.120, um núcleo com AVX2 gastou 257,9 µs para 256 chamadas Python/C e 49,1 µs com uma chamada em lote. São medianas de 21 repetições após quatro aquecimentos. O ganho inclui a remoção de chamadas Python/C. Na matriz de 4.096 × 5.120, três rodadas de 21 medições com pesos residentes e entradas variáveis deram 1,391–1,416 ms em um núcleo. Dividir as linhas ao meio entre esse núcleo e a UHD com grupos de 32 e buffers compartilhados deu 1,287–1,330 ms. Os resultados inteiros coincidiram. A GPU sozinha, com grupos de 32, levou cerca de 2,314 ms, dos quais 2,142 ms na execução medida pelo evento OpenCL. As diferenças de tempo incluem fila, sincronização e software do host. Não há evidência de bloqueio intencional ou ganho comprovado desta técnica no Qwen. O aplicativo continua em CPU distribuída.

## Matrix 1.1.0-rc2 · 30/12/2026

O marcador “Pensando...” permanece até o fim da geração no desktop e no Studio. O motor acumula os IDs na memória da sessão, decodifica o texto uma vez e o envia no evento final. As interfaces também retêm as prévias cumulativas de coordenadores anteriores. Ao atingir o limite configurado, exibem o texto gerado e o aviso de limite. Em caso de interrupção, erro ou desconexão, descartam as prévias.

Passaram 79 testes locais, dos quais 36 foram repetidos no ambiente instalado. Na janela de teste com 104 tokens simulados e comunicação entre processos, 169 verificações durante a espera confirmaram a ausência de texto parcial. Houve um único envio da resposta. O Studio foi conferido em 1.240 e 375 pixels com sessão simulada. O instalador retornou 0 e preservou o perfil e os tempos locais. Esta validação trata da apresentação da resposta. Não houve nova medição do Qwen 32B.

## Matrix 1.2.0-rc1 · 30/12/2026

Felipe definiu que cada ideia deve ser medida isoladamente, mantendo as outras variáveis fixas. Só combinar melhorias que tenham demonstrado vantagem individual. Conferir a configuração efetivamente executada, separar leitura do prompt de geração, inverter a ordem, registrar erros e preservar o controle. A exploração anterior a essa orientação misturou agrupamento e corte da atenção. Seus tempos de 30,42 s para 75 tokens e 226,79 s para 294 não são evidência isolada. A sequência exploratória foi interrompida e o auxiliar foi removido.

### Qwen2.5 32B IQ2_XXS em dois Windows

Server coordenador, 32 de 108 blocos FFN no i5, contexto de 1.024 tokens. Todas as medidas incluem o processamento da pergunta e a geração, sem a conexão inicial. Os modos são mutuamente exclusivos no desktop e no Studio.

| Mudança isolada | Entrada | Controle | Variante | Resultado |
| --- | ---: | ---: | ---: | --- |
| Lote 32, janela inteira | 75 | 74,06 s | 34,44 s | 6672, quatro tokens nas duas execuções |
| Lote 32, ordem invertida | 43 | 44,50 s | 44,50 s | 20, dois tokens nas duas execuções |
| Janela ativa, sem lote ou pesos expandidos | 43 | 39,71 e 43,85 s | 33,76 e 37,69 s | 20 nas quatro execuções, ordem ABBA |

O Lote 32 agrupa apenas posições conhecidas do prompt, por camada, com máscara causal e mensagens de até 32 vetores. Sobras usam 16, 8, 4 ou 1. A geração continua sequencial. O primeiro token da pergunta de 75 posições passou de 70,00 para 30,80 s. O resultado depende da carga. No laboratório de uma camada, a ordem aritmética do GGML alterou valores internos em ponto flutuante. Pequenas diferenças podem mudar a resposta. Manter o lote opcional.

Com 294 posições, o lote levou 269,59 s para responder 7351, 266,02 s até o primeiro token. O controle de 274,44 s foi de outra sessão, com oito threads e 12 camadas preparadas no servidor em vez de nove e 14. Comparação inconclusiva. A continuação acertou o setor 2 em 34,19 s e reutilizou 298 de 326 posições. Nos nove lotes completos, dos 256,98 s, atenção e normalização ocuparam 112,10 s, a FFN local 142,08 s e a espera residual pelos resultados do i5 0,26 s. Os 11,03 s de execução do i5 se sobrepõem à conta do Server. A espera residual não mede todo o tráfego. A temperatura interna das CPUs Windows ficou indisponível.

A Janela ativa compartilha o mesmo cache KV, ignora apenas as posições futuras mascaradas e amplia o cálculo conforme o texto cresce. Retorna à janela inteira se faltar RAM. As tentativas com cerca de 800 MiB livres ficaram em 1.024 posições e foram excluídas. Em uma sessão separada, sem cópia expandida dos pesos nas duas condições, os quatro tamanhos efetivos foram 1.024, 128, 128 e 1.024. A média caiu 14,5% numa única pergunta curta. O modo Adaptativo continua como padrão.

### CPU, GPU e memória compartilhada

Projeção gate real de 8.192 × 5.120 da primeira camada. Sete vetores após a atenção nas posições 0, 1, 7, 35, 250, 500 e 1.023 coincidiram com a CPU. Cronometragem aquecida sobre a última entrada, sem o preparo dos pesos. A GPU recebe a entrada Q8_K já quantizada. O grafo CPU inclui quantização.

- i5-8400, medianas de 31 repetições com 1, 2, 3, 4, 5, 6, 7, 8, 12 e 24 threads, respectivamente 4,254, 2,211, 1,523, 1,167, 0,973, 0,846, 0,860, 0,861, 0,877 e 0,927 ms. Repetição com seis, 0,843 ms.
- UHD 630, OpenCL 31.0.101.2140, grupos de 256. Quatro pares de 21 repetições alternados, mediana das medianas de 2,824 ms com transferências explícitas e 2,512 ms com buffers SVM. A memória compartilhada economizou 11,1% no teste da GPU.
- Com transferências explícitas fixas, 41 repetições por formato. Acesso espaçado 8,065 ms, contíguo 2,822 ms e compacto 4,886 ms. Compactar reduziu os pesos expandidos de 43.909.120 para 22.937.600 bytes. O original ocupa 10.813.440 bytes. O ensaio híbrido exploratório anterior não demonstrou ganho consistente contra seis núcleos. GPU apenas no laboratório. Driver, BIOS e kernel preservados.

Para reprodução, usar o controlador autorizado de ensaio com `research/mesh_trials.py`, separadamente com `--prefill` e `--attention-only`. Para a GPU local, usar as partições verificadas, NumPy e PyOpenCL com `SOMAR_CONTEXT=2048` e `research/igpu_lab.py --test` seguido de `threads`, `transfer` ou `weights`. Para comparar layouts, repetir `weights` com `--strided` ou `--packed` separadamente.

Instalador por usuário sem assinatura. Perfil e histórico de calibração preservados. As três sessões de cálculo liberaram o auxiliar e a regra temporária. A sessão de administração foi encerrada.

Validação da 1.2.0-rc1 no Windows. Passaram 93 testes do projeto e 50 deles no runtime instalado. As verificações de contexto incluíram 256, 1.024 e 2.048 posições. Os testes antigos de reserva e descarte de histórico passaram a usar o tamanho real da janela. Studio conferido em 1.240 e 375 pixels com sessão simulada. O instalador retornou 0, o atalho abriu a janela e os scripts instalados foram comparados com o código testado.

## 1.3.0-rc1 — Equilíbrio nos dois Windows

Ensaio de 30/12/2026 com o mesmo Qwen2.5 32B IQ2_XXS, contexto de 1.024, i5-8400 com seis threads e Ryzen 5 3400G. O modo opcional Equilíbrio usa o Server como coordenador. A primeira conexão compara a largura original com a quantidade de processadores lógicos em ordem ABBA. Exige saídas idênticas na sonda pública e vantagem superior a 3% nas duas ordens. Guarda tempos e identificação técnica por sete dias, por contexto, em dados locais do SOMAR. Não guarda conversas. O modo Adaptativo anterior continua disponível.

O i5 passa de 32 para 54 blocos FFN se houver memória e espaço para o complemento verificado de 1.558.576.480 bytes. A transferência experimental do complemento levou 29,04 s incluindo nova verificação do GGUF no Server. A projeção de saída mantém a divisão anterior e a atenção fica no Server. O agrupamento da soma em FP32 muda e pode alterar a resposta. Com pouca memória o perfil usa 32 blocos ou interrompe a sessão se a reserva cair demais. A janela ativa usa somente o trecho causal necessário, com reserva de contexto integral. O aplicativo mostra as threads e a divisão escolhida. Para reproduzir os controles, execute separadamente `research/mesh_compare.py --interactive` com o argumento `layers`, `fixed` ou `balanced` no ambiente Windows configurado. Cada execução abre uma sessão com a regra temporária do laboratório. A opção `--reverse` inverte as perguntas.

### Ensaios isolados

- Medianas por rodada em ms por passo. Nove threads no Server deram 926 e 938, oito deram 876 e 868, seis deram 880 e 1.162, quatro deram 1.619 nas duas. Janela ativa isolada com nove threads deu 738 e 743. Transporte assíncrono isolado deu 921 e 930. Antecipar páginas da próxima projeção Q em outra thread deu 886 e 905 contra 873 e 879.
- Sem janela ativa, nove threads, cortes FFN de 32, 40, 48 e 54 blocos no i5. Medianas de ida e volta em ms foram 920/935, 869/955, 943/826 e 888/887. O plano por camada alterou só a camada de índice 46. O resultado mudou de direção na volta. O perfil não adota o ajuste por camada. As previsões em alguns prefixos incompletos divergiram. Após os ensaios individuais, o combinado 54/54 com oito threads e janela de 128 deu 579 e 576 contra 876 e 909 na configuração original de nove threads e 32/76.
- Atenção dividida com três quartos dos grupos no i5 reduziu a mediana das medianas de 8,14 para 3,75 ms nas camadas 0, 31 e 63, com vetores de teste e erro absoluto máximo de 0,0000153. Nas 64 camadas com o mesmo caminho Python em cada condição, os passos foram de 901/884 para 943/943 ms. Descartada para este perfil. UHD 630 com 128 a 3.072 linhas da projeção gate e CPU com seis threads ficou sem vantagem consistente em duas varreduras. A reorganização AVX2 da gate e up melhorou as camadas 0 e 31 e piorou a 63. Compactar a projeção down também não ajudou de forma consistente.
- Especulação por cópia do prompt e verificação distribuída em quatro posições. Uma de três propostas aceita em cada repetição. Para 12 passos além do primeiro token, 12,03 e 12,23 s contra 10,79 e 11,02 s no controle, com os mesmos IDs. Mantida fora do chat.
- Especialização com cinco threads de cálculo do i5 fixadas nos cinco primeiros núcleos. A thread de comunicação compartilhando esses núcleos deu 950 e 1.094 ms por passo. Reservar o sexto deu 1.055 e 1.021 ms. Sem vantagem consistente.
- A mudança de uma palavra preservou 25 de 33 IDs de entrada. O cache KV já existente levou 7,93 s para atingir o primeiro token contra 33,92 s com recálculo. O primeiro ID coincidiu. Esse teste não mede a velocidade de geração de uma resposta nova.

### Comparação de tarefas

Medições com pesos aquecidos e sem a conexão inicial. O controle por camadas usa um grafo por estágio, 20 camadas no i5 e 44 no Server. O controle por matrizes mantém 32/76 blocos por camada, atenção integral e pesos originais. Os três usaram seis threads no i5 e oito no Server. Após falhas no aquecimento do controle por camadas, foram corrigidas a reserva da transposição de V e a retenção das páginas já enviadas ao i5. As tentativas interrompidas ficaram fora dos números.

| Ensaio | Camadas | Matrizes fixas | Equilíbrio |
| --- | ---: | ---: | ---: |
| Primeiro token, pergunta de 30 tokens | 40,65 s | 27,92 s | 16,94 s |
| Total até o limite de 32 tokens | 83,18 s | 58,12 s | 35,04 s |
| Geração após o primeiro token | 0,729 token/s | 1,027 token/s | 1,714 token/s |
| Pergunta de 43 tokens, resposta 20 | 60,84 s | 37,77 s | 27,37 s |

No teste livre da lista, as duas referências usaram os mesmos 32 IDs. Equilíbrio inseriu uma introdução e chegou apenas ao quarto número. Na repetição com as 31 entradas seguintes impostas pelo controle, o perfil fez 1,697 token/s e só divergiu na primeira previsão. O segundo ensaio livre exigiu os números de 1 a 10, inclusive a vírgula depois do 10, sem forçar as entradas. Por camadas e com a divisão fixa das matrizes, 30 tokens e respectivamente 81,05 s e 51,43 s. O Equilíbrio usou 52 tokens e 53,91 s. Reduziu em 33,5% o tempo de tarefa frente ao controle por camadas e demorou 4,8% a mais que a divisão fixa nessa única repetição. Para comparar utilidade, registrar também completude e qualidade.

Registro de validação. O primeiro preparo medido do Equilíbrio, após a conferência do modelo no Server, levou 31,49 s. Ao reutilizar a calibração, levou 6,15 s. A sessão por camadas transferiu 2.882.560.000 bytes e preparou os estágios em 36,51 s. Esses custos estão fora da tabela. Não houve leitura de temperatura interna das CPUs Windows. Ensaios em ordem alternada são curtos. Variações de frequência e carga podem influenciar. Não extrapolar para outras redes, contextos ou mais computadores.

Passaram 105 testes do projeto, 14 verificações adicionais com contexto de 2.048, 62 testes no runtime instalado e a seleção do perfil pelo botão nativo com início de conexão simulado. O ensaio de inferência usou a conexão real, acionada pelo laboratório. Instalação por usuário sem assinatura. Pacote SOMAR-Matrix-1.3.0-rc1-x64.exe, SHA-256 E9987BC291798A14BEB33CE9CB6669FAB630A1A8CFFD5D54A680F378EF7BA4B6. A sessão de administração terminou com 15 conexões de cálculo e 15 restaurações de firewall confirmadas, sem regra, porta em escuta ou diretório de teste remanescente no Server.

## AniSora em três CPUs — 31 de dezembro de 2026

**Decisão de pesquisa.** Manter o motor nativo como referência e a fila por núcleo como opção experimental. Continuar a dividir a mesma operação em três partes iguais. Para o vídeo de 14 segundos, exigir uma projeção inferior a uma hora antes de retomar a renderização longa. O ensaio foi cancelado sem concluir o vídeo. Estes dados pertencem ao laboratório de vídeo e ficam separados dos resultados do Qwen.

### Quanto a divisão acelerou uma operação

No AniSora-v3 Q4_K_M, uma operação da rede de avanço (FFN) combinou duas multiplicações de matrizes, adição de viés e ativação GELU. O Ryzen 5 3400G sozinho levou 4,6206 s. O Ryzen e dois Core i5-8400 levaram juntos 1,8548 s, incluindo a comunicação, com 720 posições distintas por máquina. O resultado foi idêntico byte a byte. Essa comparação isolada representa **2,49 vezes a velocidade e cerca de 60% menos tempo nessa operação**. A atenção e outras etapas continuaram concentradas no coordenador.

### Duas threads por núcleo e filas

Em um ensaio separado, reutilizamos 1.440 posições de uma FFN capturada durante a geração, 480 por PC. Cada i5 recebeu 80 posições por núcleo físico e o Ryzen recebeu 120. As duas threads de cada núcleo compartilham um processador lógico nos i5 e usam os dois disponíveis por núcleo no Ryzen. Os três computadores somaram 16 núcleos físicos e 32 threads de cálculo na configuração em pares.

Fizemos duas rodadas de 20 execuções, alternando a ordem dos cinco métodos. Excluímos o primeiro uso de cada método em cada rodada. A coluna final reúne as seis medições restantes por método.

| Método | Mediana da rodada 1 | Mediana da rodada 2 | Mediana conjunta |
| --- | ---: | ---: | ---: |
| Motor nativo | 1,1549 s | 0,9367 s | 1,0673 s |
| Duas threads ativas, gravação direta | 1,1668 s | 1,0584 s | 1,0630 s |
| Duas threads ativas, buffer temporário | 1,1904 s | 1,1509 s | 1,1707 s |
| Uma thread calcula ambos os blocos e a outra aguarda | 2,1564 s | 2,1401 s | 2,1483 s |
| Blocos menores com buffer reutilizado | 1,8057 s | 1,7391 s | 1,7701 s |

O motor nativo venceu nas duas rodadas consideradas separadamente. A vantagem de 0,4% da gravação direta na mediana conjunta está dentro da variação observada. Na parte local do Ryzen, a mediana caiu de 0,9783 s para 0,9004 s (cerca de 8%). Nos auxiliares, incluindo a comunicação entre eles, subiu de 0,4876 s para 0,6401 s. Esses tempos se sobrepõem. A medição não isola o custo de cada i5 nem o da rede.

Quatro verificações adicionais da fila com buffer reproduziram exatamente os 7.372.800 valores da referência em cada execução. Os blocos menores apresentaram divergências numéricas e ficaram restritos ao ensaio. Um buffer permite organizar acessos e reutilizar memória. A residência dos dados no cache e a escrita física na RAM ficam a cargo do hardware. Não medimos acertos de cache.

Na série anterior com a mesma captura, o controle nativo levou 1,1997 s, 250 threads por PC levaram 1,9539 s e 250 tarefas em fila levaram 2,8163 s. Agrupar essas tarefas levou 3,6546 s. As duas variantes sem agrupamento apresentaram pequenas diferenças numéricas. Comparar cada série com o próprio controle.

### Limite de tempo e próximos experimentos

O plano era produzir 224 quadros a 16 quadros/s em quatro tomadas de 256 × 144, com oito etapas de amostragem por tomada. A primeira etapa levou 337,18 s. Repetir esse tempo por 32 etapas daria cerca de três horas só de amostragem. Preparo e decodificação levaram a uma projeção aproximada de quatro horas no total. O primeiro ciclo inclui custos iniciais e a execução foi interrompida. Para caber em uma hora, cada etapa precisaria consumir **menos de 112,5 s em média**, descontando ainda o tempo das demais fases.

Quarenta FFNs a aproximadamente 1,7 s sugerem 68 s, ou 20% da primeira etapa. Essa conta é uma estimativa. Ainda falta medir a parcela da atenção, transferências, sincronização e outras operações. Não atribuir os 80% restantes integralmente à atenção.

1. Medir cada fase separadamente, incluindo preparação, espera, tráfego, atenção, FFN e conversão do vídeo. Separar a primeira passagem das seguintes.
2. Distribuir a atenção entre os três computadores, verificando a saída contra o controle local.
3. Testar a divisão da codificação e da decodificação pelo VAE, verificando continuidade entre regiões e quadros.
4. Comparar duas threads por núcleo apenas no Ryzen com o motor nativo nos i5, preservando um terço das posições por PC.

Alterar uma variável por vez. Combinar apenas ganhos confirmados individualmente. Manter resolução, semente, quadros e etapas iguais ao comparar velocidade. Registrar também qualidade visual e tempo total. Reavaliar a projeção assim que começar uma futura renderização.

### Reuso de memória e distribuição da atenção — 31 de dezembro de 2026

O laboratório passou a aceitar `--ffn-workspace` para aplicar soma e GELU no mesmo espaço de trabalho de cada executor. Com 720 posições, três intermediários de 37,97 MiB passam a ocupar uma área de 37,97 MiB por PC, fora o alinhamento. Trata-se de RAM reutilizada. A medição não quantifica tráfego ou acertos nos caches físicos. Em uma série completa com os três PCs e pesos da FFN do bloco 5, a mediana de seis repetições passou de 1,5675 s para 1,3009 s com a área única nos três PCs e duas threads fixadas por núcleo no Ryzen. O reuso sozinho levou 1,6276 s. A repetição com outra semente parou pela reserva de RAM.

O ensaio `--attention-trial` de `research/wan_attention.py` distribuiu 720 consultas por máquina. Cada uma acessou as 2.160 chaves e valores. A sequência incluiu Q, K, V, atenção densa em 40 cabeças, projeção de saída e FFN. Usamos os pesos reais do bloco 5, ativações sintéticas com semente 1024 e K/V em FP16 também no controle. O cálculo agrupado concatenou apenas Q e K, ambas Q4_K. V permaneceu em Q6_K. A troca de ativações e saídas somou 145.324.800 bytes por passagem antes dos cabeçalhos, excluindo a carga inicial dos pesos.

| Trecho medido em segundos | Tentativa 1 | Tentativa 2 |
| --- | ---: | ---: |
| Ryzen sozinho, duas referências | 7,7020 e 7,5002 | 7,4688 e 7,4308 |
| Três PCs, projeções separadas | 3,3230 | 3,3734 |
| Três PCs, Q e K agrupadas | 4,0172 | 3,4854 |
| Três PCs, somente otimizações da FFN | 3,7732 | 3,2795 |
| Três PCs, ambas as mudanças | — | 3,7164 |

**Dados de aquecimento.** As sete saídas distribuídas foram idênticas aos respectivos controles, com 11.059.200 valores por saída. As duas tentativas pararam ao cruzar a reserva de 1.300 MiB livres do i5. Após reduzir cópias, a verificação prévia impediu novo ensaio por falta de memória. A opção `--attention-confirm` ficou disponível para repetir a combinação. Não há mediana válida da série nem evidência de vantagem da fusão Q/K sobre a divisão simples. Recomenda-se manter a referência sem fusão.

Este trecho isolado omite normalizações, codificação de posição, conexões residuais, atenção cruzada, condicionamento temporal, vieses de projeção e VAE. A distribuição de atenção está no laboratório. Não foi validada numa renderização. Fatoração, esparsidade e reaproveitamento de diferenças entre etapas continuam pendentes de análise com ativações reais.

### Troca do i5 local por um Ryzen Linux

No ensaio seguinte, os dois Ryzen 5 3400G (Windows e Linux) e o i5-8400 do servidor Windows calcularam 720 posições cada. O PC local encaminhou mensagens entre SSH e SMB, com zero posições de inferência. O Linux executou oito threads com sensor de temperatura e reserva de memória. Usamos os mesmos pesos, semente, dimensões e combinação de Q/K, espaço de trabalho e afinidade do coordenador do ensaio anterior. As transferências por SSH mudaram o trajeto dos dados. Esta comparação não isola o efeito do sistema operacional.

Com as bibliotecas Linux originais do SOMAR, o primeiro cálculo divergiu do controle. A repetição com os binários Linux e Windows da revisão `75c49f8` do sd.cpp também divergiu. O Ryzen Windows sozinho levou 7,8889 s em uma execução de controle. Em três servidores, medimos 6,5664 s no aquecimento e 6,2643 s, 6,7435 s e 6,3069 s nas repetições. As quatro saídas foram rejeitadas pelo critério de igualdade byte a byte. Os tempos servem para investigar o custo de execução. Não há ganho de velocidade validado.

Na comparação das chaves e valores em FP16, ambas as parcelas Windows coincidiram com a referência. Ao recalcular a mesma parcela do Linux no coordenador, 2.867 valores de K e 1.975 de V diferiram entre 3.686.400 por matriz. Os erros relativos em norma L2 foram de 0,000676% e 0,000621%. Como toda consulta usa K e V de todos os participantes, as três saídas finais divergiram, com erros relativos de 0,316% a 0,319% na primeira comparação da repetição. A causa exata da diferença numérica e seu impacto visual permanecem em aberto. Não houve renderização. O próximo controle útil é comparar os acumuladores FP32 antes da conversão para FP16 nos dois sistemas.

O ensaio Linux usa `research/wan_linux.py` com as bibliotecas CPU Haswell do pacote Linux Ubuntu 24.04 de `master-1339-75c49f8` e o libgomp do SOMAR. A ponte não carrega o motor. Após o teste, o fechamento dos arquivos compartilhados foi ajustado para evitar que o auxiliar tente removê-los enquanto ainda estão abertos. Esse ajuste ainda não foi repetido no trio físico.

### AniSora em 14 segundos — 31 de dezembro de 2026

**O perfil rápido falhou na avaliação visual.** Não adotar o perfil rápido como padrão. Manter os 224 quadros nativos a 16 fps, oito etapas e VAE completo como referência de comparação. Verificar fluidez e integridade das poses antes de rodar um vídeo longo. Interromper candidatos com previsão acima de uma hora. Alvo de pesquisa de 30 a 43 minutos. Os planos de 16 e 24 fps com 57 e 85 quadros por tomada passaram apenas pela verificação de memória.

O teste rápido em 256 × 144 terminou em 42min47s do início da inferência à montagem. Foram quatro tomadas de 29 quadros, descartando o primeiro de cada uma, três etapas Euler, guia inicial e final, TAEHV e 8 fps. As tomadas 1, 4 e 3 levaram 821,7, 872,3 e 842,9 s no Ryzen Windows. A tomada 2 levou 1.436,9 s no Ryzen Linux com coleta de amostras, 59 pausas térmicas e pico de 85,375 °C. A divisão foi por cena. A saída original de 112 quadros já tinha poses quase estáticas, borrões e deformações de rosto e mão. A cópia interpolada por movimento em 24 fps contém 336 quadros de reprodução. Não há teste que atribua o defeito a uma única causa.

Em `research/wan_basis.py`, 12 amostras de 128 posições das FFNs 0, 5, 19 e 39 da cena 2 exigiram entre 116 e 128 direções para reconstruir a saída linear com até 1% de erro relativo em norma de Frobenius, mesmo escolhendo as direções a partir da saída. Ao usar 64 direções da entrada, o erro nas diferenças temporais ficou entre 21,1% e 54,6%. Nenhuma aproximação foi aplicada aos vídeos.

Em ensaio separado, o i5 local com seis threads recebeu ativações e devolveu resultados via SMB. Repetimos 128 entradas reais até preencher a geometria de 2.160 ou 3.168 posições, com pesos do bloco 5 já em RAM, blocos de 720 posições e área de trabalho reutilizada. Quatro repetições por modo e tamanho, ordem alternada. Sobrepor leitura, cálculo e escrita reduziu a mediana de 2,117 para 1,737 s e de 3,226 para 2,481 s, respectivamente. Os 16 arquivos coincidiram com a referência local. `--stream-rows 720` está disponível no auxiliar direto AniSora e passou pela verificação do protocolo nos dois tamanhos. Ganho fim a fim pendente. Não comparar estes tempos com inferência completa.

### Agendamento sem alteração da saída — 31 de dezembro de 2026

A meta é preservar a qualidade. Em `research/wan_dispatch.py`, a rede com oito unidades ocultas prevê custos de agendamento. Os cálculos da FFN permanecem integrais. Ensaio com os pesos reais do bloco 5 em RAM, entradas sintéticas, i5 com seis threads e arquivos em SMB. A medição inclui leitura, cálculo e escrita do lado do auxiliar. Exclui preparação, carga dos pesos e verificação. As 143 saídas coincidiram byte a byte com o controle local.

Semente 7357, 80 medições de treino em oito tamanhos e 45 de avaliação em três tamanhos distintos. Soma das medianas nos três tamanhos em segundos — serial 6,065, blocos fixos de 720 posições 4,507, vizinho mais próximo 4,502 e rede 4,468. A rede escolheu 720 para 2.160 e 3.168 posições. Para 576, tanto a regra do vizinho quanto a rede escolheram 240. Em 18 medições extras com sementes 917, 1204, 2219, 5167, 6154 e 3211, blocos de 240 venceram os de 720 nas seis comparações, com medianas de 0,454 e 0,552 s. Manter a rede em avaliação offline. Não extrapolar esse ganho para o vídeo.

### AniSora, previsão temporal e GPU integrada — 31 de dezembro de 2026

Ensaios exploratórios podem reduzir a qualidade para medir custos. Manter o caminho de cálculo completo no renderizador. Medir alternativas separadamente, inclusive o custo de verificar os resultados. A aceitação de um erro na matriz ainda exige comparação visual em cenas independentes.

**Coleta de referência.** AniSora v3 Q4_K_M em um Ryzen 5 3400G, sem distribuição. Uma tomada guiada a 256 × 144, 8 etapas, VAE completo, 9 quadros internos, 8 exibidos a 16 fps. Tempo do motor de 1.042,8 s incluindo 905,15 s de amostragem e 62,45 s de decodificação. As 320 FFNs foram fundidas. Os quadros decodificados eram distintos. Há manchas verdes e vermelhas e uma transição brusca mesmo sem aproximações novas. Referência de custo, sem aprovação visual.

**Previsão.** Captura de 48 das 432 posições nos blocos 0, 5, 19 e 39 em cada etapa. Das 1.536 linhas Q8_K, nenhuma repetição exata na mesma camada. Nenhum dos 26.880 pares de blocos consecutivos coincidiu. Para avaliar previsão de um passo, usamos os cinco primeiros passos para ajuste com posições pares e os três últimos com posições ímpares para avaliação. O histórico inclui quatro saídas reais anteriores, sem realimentação de estimativas. Foram 288 casos por saída e nenhum acerto com erro relativo L2 de até 1%. São dados da mesma tomada.

| Método | Erro mediano na primeira multiplicação | Erro mediano na saída da FFN |
|---|---:|---:|
| Última saída | 16,28% | 18,64% |
| Ajuste linear no tempo | 18,07% | 19,39% |
| Quadrático | 24,87% | 20,11% |
| Diferenças de ordem 1 / 2 / 3 | 19,70 / 33,11 / 67,95% | 15,77 / 26,00 / 49,92% |
| Kalman | 16,00% | 18,18% |
| Regressão treinada | 18,18% | 18,04% |
| Rede neural pequena | 17,84% | 18,05% |
| Projeção da entrada atual no histórico | 13,15% | 13,41% |
| Escolha por 64 colunas | 13,42% | 12,68% |
| Ajuste pelas 64 colunas | 13,72% | 11,59% |

Os dois últimos métodos avaliam só as colunas ocultas. Obter diretamente 64 canais da saída final da FFN não é barato, então esse caso serve apenas para diagnóstico. O erro mediano da projeção pela entrada na primeira operação foi 3,60% no bloco 0 e 20,51% no 39.

**Reutilização com verificação.** Reexecução das oito entradas reais do bloco 5, 48 posições por vez, primeira projeção de 5.120 para 13.824. Pesos preparados, entradas capturadas fixas. Medianas após aquecimento, ordem alternada, sete repetições no i5 com seis threads GGML quantizado e cinco na UHD 630 com OpenCL FP32. Inclui decisões, cópias de entrada e saída na GPU, cálculo das 64 colunas e recálculo das linhas rejeitadas. Com limite de 10%, comparar só com a etapa anterior aceitou 161 linhas e 120 violaram o limite nas colunas ocultas. Guardar a referência da última atualização completa de cada linha reduziu para 91 aceitas e 3 violações. O erro relativo global caiu de 10,64% para 3,38%.

| Limite na amostra | i5 em ms | UHD 630 em ms | Erro L2 global |
|---|---:|---:|---:|
| Integral | 141,657 | 457,941 | 0% |
| 5% | 147,133 | 478,119 | 0,53% |
| 10% | 133,692 | 392,322 | 3,38% |
| 15% | 113,023 | 352,406 | 6,23% |
| 20% | 103,451 | 302,748 | 9,28% |
| 30% | 79,787 | 250,110 | 16,32% |

Em uma experiência separada, reutilizar a FFN inteira pelo mesmo sinal no i5 reduziu a mediana de 273,785 para 247,585 ms a 10% e 156,715 ms a 30%, com erro global de 5,08% e 23,87%. A 10%, 47 das 91 linhas aceitas excederam 10% na saída final. Cinco medições por modo. Completar sobras menores que oito com linhas repetidas preservou o caminho numérico do GGML. Todas as linhas recalculadas nesse ensaio corresponderam à referência. O sinal da primeira multiplicação é insuficiente para validar a saída final.

**Organização da GPU.** Intel UHD 630, driver 31.0.101.2140. No último lote de 48 posições, uma implementação OpenCL simples levou 843,53 ms. Agrupar 4 e 8 posições levou 179,692 e 98,766 ms. Reorganizar os pesos por faixas de 64 colunas e agrupar oito entradas levou 56,779 ms, com saídas FP32 iguais entre as implementações da GPU. A comparação útil é com a versão já agrupada. O ponto de partida simples tem acesso à memória ineficiente. Em outro lote, o i5 fez 40,58 ms com NumPy FP32 e cerca de 15 ms com GGML quantizado. Não se mediu uma biblioteca de GPU dedicada.

**Precisão na UHD 630.** Experimento separado com o mesmo código OpenCL parametrizado, pesos Q4_K e entradas Q8_K desquantizados previamente. Tempos em ms para oito lotes de 48 posições. Cinco repetições por modo após aquecimento, ordem alternada. Inclui conversão das entradas para FP16 quando aplicável e transferências por lote. Exclui preparação única dos pesos, compilação e leitura dos arquivos. Saída armazenada em FP32. O controle em FP32 desta família tem custo próprio, superior ao da rotina por faixas anterior. A diferença indicada é a norma do erro dividida pela norma da saída FP32 na GPU.

| Bloco | FP32 | Pesos e entradas FP16, soma FP32 | Erro misto | Soma também em FP16 | Erro FP16 |
|---|---:|---:|---:|---:|---:|
| 0 | 498,957 | 363,352 | 0,0070% | 256,400 | 0,7262% |
| 5 | 504,275 | 367,080 | 0,0138% | 258,005 | 0,8570% |
| 19 | 498,840 | 366,449 | 0,0184% | 257,837 | 0,8651% |
| 39 | 499,879 | 379,143 | 0,0171% | 269,187 | 0,8783% |

Redução da soma das medianas de 26,27% e 47,98%, respectivamente. No bloco 5, reduzir apenas os pesos deu 390,32 ms ante 498,74 ms. Acumular em FP16 em grupos de 256 ou 64 com soma final em FP32 exigiu 460,19 e 468,16 ms. Perdeu para a precisão mista em tempo e precisão.

**Combinação no bloco 5.** Após os ensaios isolados, a rotina de reexecução FP16 sem reaproveitamento levou 267,374 ms. Com limites de 10 / 15 / 20 / 30% no piloto, as medianas foram 245,205 / 216,693 / 180,999 / 156,665 ms. Erros globais contra FP32 de 3,36 / 6,31 / 9,31 / 16,25%. A última opção economizou mais 41,4% contra o controle FP16 da mesma rotina, reutilizou 249 de 384 linhas e permaneceu mais lenta que o controle quantizado do i5. O controle FP32 direto desta rodada levou 498,795 ms e o FP16 direto 257,434 ms. Nenhuma estimativa alimentou a geração. Erro L2 de uma camada não mede qualidade visual, e esses tempos não medem geração de vídeo ou distribuição entre computadores.

**Reprodução.** Para coletar dados privados, adicionar `--basis-dir DIRETORIO_NOVO --forecast-trace` ao modo solo com AniSora, uma tomada, fusão, sem área de trabalho compartilhada, oito passos e 9 quadros internos na geometria acima. Usar `--threshold 400`. Na raiz do repositório com NumPy e o motor fixado em 75c49f8, executar os comandos abaixo. A GPU requer PyOpenCL e o ensaio de precisão exige cl_khr_fp16. Cada ferramenta carrega os dados localmente. Repetir o último comando com 0, 19 e 39 em vez de 5 para os demais blocos. Para comparar precisões sem o teste de reaproveitamento, omitir `--reuse`. Omitir `--short` para incluir os modos de soma parcial.

```text
python -m research.wan_forecast TRACE --per-layer
python -m research.wan_replay TRACE MODELOS MOTOR --rounds 7
python -m research.wan_replay TRACE MODELOS MOTOR --gpu
python -m research.wan_replay_ffn TRACE MODELOS MOTOR
python -m research.wan_precision TRACE MODELOS MOTOR --layer 5 --short --reuse
```

**Decisão.** Deixar a previsão e as rotinas OpenCL em laboratório. Priorizar a comparação da precisão mista com a implementação otimizada do próprio dispositivo em uma GPU dedicada, antes de propor uma mudança no renderizador. Não extrapolar os percentuais para os 224 quadros, para GPUs dedicadas ou para outros modelos.

### Delta, esparsidade e previsão por grupos — 31 de dezembro de 2026

**Pergunta.** Podemos calcular só parte de uma FFN do AniSora e manter tempo e erro aceitáveis? Nova coleta de uma tomada de teste, semente 7357, 64 × 64, 9 quadros internos, 8 exibidos a 16 fps, 8 etapas Euler, VAE completo. A referência no Ryzen 5 3400G levou 452,2 s, incluindo 397,22 s de amostragem. As oito imagens são distintas, mas a tomada apresenta manchas coloridas, sem utilidade visual. A geometria de 48 posições permite capturar todas elas nos blocos 0, 5, 19 e 39. O conteúdo e as dimensões diferem da coleta anterior. Não comparar diretamente o custo de geração.

**Controles.** Reexecuções locais no i5-8400 com seis threads GGML e na Intel UHD 630 com OpenCL, separadamente. Cinco medições por configuração após aquecimento, alternando a ordem. Medianas em ms, erro relativo L2 percentual contra o controle do próprio dispositivo. O caminho misto da GPU usa GELU e segunda multiplicação próprias. A diferença do controle GPU para a captura CPU na segunda metade do bloco 5 foi de 1,109%. As entradas são sempre as do vídeo original, sem propagar resultados aproximados no gerador. Não houve nova renderização distribuída.

**Concentração.** Cada uma das 54 parcelas usa 256 linhas da primeira projeção, seus vieses, GELU e as colunas correspondentes da segunda. No i5, a soma das 54 contribuições reproduziu a saída completa em todas as amostras. Ordenando a posteriori pela soma dos quadrados das mudanças de cada contribuição, os 27 grupos de maior mudança explicaram, na mediana, 66,56%, 54,52%, 53,33% e 55,06% da energia dessas mudanças nos blocos 0, 5, 19 e 39. Foram necessários de 43 a 48 grupos para 90%. Essa métrica soma energias individuais e ignora cancelamentos entre grupos. Não equivale ao erro da saída.

**Reexecução dos quatro passos finais do bloco 5.** Seleção de 27 grupos pela variação das ativações após GELU nos quatro primeiros passos. Pesos já separados e histórico pronto. A previsão usa uma regressão regularizada da entrada atual sobre as quatro entradas anteriores do prefixo fixo. A seleção usa o prefixo capturado no Ryzen em ambos os dispositivos.

| Método | i5 em ms | Erro i5 | UHD 630 em ms | Erro GPU |
|---|---:|---:|---:|---:|
| Integral | 141,16 | 0% | 379,26 | 0% |
| Duas metades calculadas e somadas | 151,16 | 0,00001% | 394,70 | 0,00021% |
| Esparso, omitir a metade menos variável | 72,66 | 59,82% | 197,78 | 59,82% |
| Delta, manter a parte lenta na última referência | 73,61 | 45,02% | 197,74 | 45,01% |
| Prever a metade lenta e recalcular a outra | 81,29 | 36,73% | 200,56 | 36,69% |
| Prever tudo com a entrada atual | 8,59 | 59,06% | 8,14 | 59,00% |

Na coluna GPU, a previsão é feita no host. Prever tudo dispensa a GPU. A busca espacial por similaridade dentro de cada instante latente elevou o custo do i5 a 30,78 ms com 59,05% de erro. Calcular 14 ou 41 grupos e prever o restante deu 47,67% ou 23,86% de erro. A seleção individual dos neurônios na GPU, antes de formar blocos contíguos, baixou o erro de 36,69% para 23,42% com 202,82 ms. Reordenar os pesos e preparar o histórico custou cerca de 1,96 s extras. Recalcular todos os neurônios permutados teve 0,00020% de diferença para o controle. No bloco 0 o erro com previsão individual foi 10,24%.

**Oito passos incluindo atualizações.** Com uma divisão fixa em duas metades, recalculamos tudo nos índices 0, 1, 3, 5 e 7. Nos índices 2, 4 e 6, calculamos uma metade e estimamos a outra. O i5 passou de 457,75 para 417,28 ms no bloco 5, com erro de 12,41%. Debitar os 32,06 ms de preparação adicional dos pesos contra o modelo já residente reduziu a economia de 8,84% para 1,84%. A UHD passou de 756,25 para 647,19 ms com 12,39% de erro, mas preparar as duas partições a partir dos pesos compactados levou 997,17 ms adicionais. Esse débito representa o custo de mudar de um formato residente ao outro, sem contar carregamento inicial comum.

**Decisão pelo resíduo da entrada.** O teste adaptativo exige pelo menos duas observações integrais, impede previsões consecutivas, recalcula o último passo e recorre ao cálculo integral quando o erro ao reconstruir a entrada supera o limite. A 10%, só o bloco 0 aceitou previsões, nos índices 3 e 5. No i5 caiu de 297,60 para 237,69 ms com erro global de 3,27% e máximo por linha de 12,57%. Na UHD, de 808,42 para 623,01 ms com erro global de 3,19%. Houve variação relevante, inclusive nas medições de controle. No i5, somando as medianas dos quatro blocos, o tempo caiu de 1.383,26 para 1.338,25 ms. A mudança nas somas por rodada variou de 4,05% de piora a 10,81% de economia. A 5% nenhuma previsão foi aceita e o tempo aumentou 4,85%. A 15% a economia aparente foi 5,47%. Amostra exploratória da mesma tomada, sem ganho geral comprovado.

**Outros ensaios.** Treinando uma rede pequena no prefixo de cinco passos e posições pares, a previsão recursiva da FFN em posições ímpares do bloco 0 errou 7,45%, 21,32% e 44,49% ao antecipar um, dois e três passos. No bloco 5 os erros foram 30,07%, 52,10% e 68,20%. Isso mede a previsão local, sem executar um solucionador paralelo de difusão. Em outro ensaio, com entradas sintéticas de uma cabeça de atenção, 720 consultas, 2.160 chaves e dimensão 128, o softmax incremental em três partes passou de 14,32 para 13,44 ms na CPU local em sete medições. Cada matriz de escores ocupou 2,07 MB contra 6,22 MB e o erro relativo ficou abaixo de 0,00004%. Não houve tráfego em anel entre máquinas.

**Precisão adaptativa.** Em experimento separado, apenas a primeira projeção em OpenCL. Soma das medianas dos quatro blocos, oito passos por bloco. FP32 2.100,00 ms, FP16 com soma FP32 1.520,42 ms (27,60% de economia), FP16 inclusive na soma 1.065,75 ms (49,25%). Erro máximo entre os quatro erros globais de 0,02004% e 0,891%, respectivamente. Medir os três modos no passo inicial de cada bloco e escolher o mais rápido com erro de até 0,05% resultou em 20 escolhas de precisão mista em 20 rodadas. Com calibração o total foi 1.913,48 ms (8,88% de economia). O experimento exclui a carga e a preparação única de pesos. Nenhum desses tempos é de renderização.

**Reprodução.** Usar o procedimento de [captura](VIDEO.md) com 64 × 64, nove quadros, oito passos, apenas guia inicial e limiar 48. Para as reexecuções, fixar uma thread BLAS e repetir os comandos por bloco quando aplicável. As entradas de exemplo não reproduzem necessariamente os erros desta tomada.

```text
python -m research.wan_delta TRACE MODELOS MOTOR --layer 5 --diagnose
python -m research.wan_delta TRACE MODELOS MOTOR --counts 27 --trajectory
python -m research.wan_delta TRACE MODELOS MOTOR --counts 27 --gpu --neurons
python -m research.wan_delta TRACE MODELOS MOTOR --layer 0 --gated
python -m research.wan_forecast TRACE --rollout
python -m research.wan_online_attention
python -m research.wan_precision TRACE MODELOS MOTOR --layer 5 --short --calibrate-percent 0.05
```

**Decisão.** Preservar o cálculo integral como padrão. Manter a precisão mista como referência do laboratório de GPU. A velocidade de uma parcela preparada isoladamente não justifica ativar reutilização aproximada. Antes de adotá-la é preciso validar em tomadas independentes e medir propagação dos erros, custo total e qualidade visual.

### Pesos residentes e correção de baixo posto — 31 de dezembro de 2026

**Nova referência.** Repetimos a cena do peixe com a mesma imagem inicial e semente 7357, agora em 128 × 96 e oito etapas Euler, sem guia final. O Ryzen 5 3400G executou o AniSora integralmente em 585,6 s, com 510,79 s de amostragem, 20,46 s de decodificação e 320 FFNs fundidas. O arquivo tem oito quadros distintos a 16 fps, após omitir a imagem condicionante. O peixe ficou irreconhecível entre manchas e faixas coloridas. A degradação já existe no controle. Essa referência permite extrair entradas reais, mas não avaliar equivalência visual. Não distribuímos a geração nem medimos GPU dedicada.

**Onde vale evitar cópias.** Na UHD 630, com a FFN do bloco 5 já residente, selecionamos os mesmos 27 grupos de 256 neurônios pela variação após GELU nos primeiros quatro passos. Uma chamada processa 48 das 144 posições, nas duas projeções da parcela selecionada. Cada rodada prepara essa parcela uma vez e executa oito chamadas. As oito incluem a repetição do prefixo para validar a disposição dos pesos. A terceira série, com a integração concluída, deu os seguintes tempos em ms.

| Organização | Preparo | Oito chamadas | Total da rodada | Economia no total |
|---|---:|---:|---:|---:|
| Descompactar e copiar novamente pelo i5 | 473,60 | 386,39 | 859,85 | — |
| Reorganizar os dados na própria GPU | 30,74 | 391,25 | 420,91 | 51,05% |
| Ler diretamente por índice de grupo | 0,22 | 406,33 | 406,55 | 52,72% |

Cinco rodadas aquecidas em ordem alternada. A mediana dos totais pareados pode diferir da soma das medianas. As duas primeiras séries economizaram 53,85% e 53,46% com índices. As três rotinas retornaram os mesmos 1.966.080 valores por rodada. No teste separado de 6.912 neurônios individuais, reorganizar os pesos na GPU reduziu o total de 937,83 para 410,66 ms, com 56,21% de economia e todas as saídas iguais à preparação original. [Rodadas individuais](data/anisora-layout.csv).

**Limites do ganho.** A leitura indireta encareceu as multiplicações. A vantagem vem da preparação e diminui com o número de usos da mesma partição. No primeiro uso da terceira série, os preparos consumiram respectivamente 1.104, 1.137 e 537 ms na ordem de execução pelo host, índices e reorganização na GPU, incluindo efeitos de compilação e aquecimento compartilhado. As medições partem de pesos já residentes e excluem a carga do modelo. Uma GPU com pouca memória pode não comportar mais uma cópia da parcela.

**Controle contra a FFN integral.** Com núcleos OpenCL aquecidos, oito chamadas completas levaram 761,34 ms. Calcular e somar as duas metades fixas na mesma GPU levou 815,26 ms mais 1,90 ms de preparo por índices, com diferença L2 de 0,00018%. Prever uma metade nos passos 2, 4 e 6 e recalcular ambas nos demais levou 681,38 ms mais 1,90 ms. A economia líquida foi 10,25%, com erro global de 13,46% e máximo por posição de 59,15%. Na série independente com reorganização na GPU, a previsão economizou 6,30% contando preparo, com o mesmo erro. As entradas vieram sempre do controle. Não propagamos os erros pelo gerador.

**Nova representação.** A partir de quatro passos, selecionamos metade dos neurônios. Calculamos a parte escolhida e subtraímos sua contribuição da saída integral para recuperar o histórico da parte restante. Para prever o restante, comparamos uma regressão por posição com uma correção linear compartilhada, ancorada no último passo do prefixo. As diferenças de entrada formam uma matriz de 144 linhas (três diferenças por posição). Uma regressão regularizada produz dois fatores de posto máximo 144 para transformar a diferença de entrada em correção de saída. O termo adicional aproxima a saída dos neurônios omitidos. A não linearidade GELU continua na parte calculada.

| Bloco | Variação concentrada no prefixo | Variação nos passos seguintes | Erro por posição¹ | Erro com correção de baixo posto¹ |
|---|---:|---:|---:|---:|
| 0 | 97,14% | 86,46% | 10,08% | 9,95% |
| 5 | 89,69% | 81,27% | 19,11% | 18,47% |
| 19 | 77,35% | 69,00% | 33,56% | 34,14% |
| 39 | 89,81% | 72,16% | 15,48% | 15,48% |

¹ Ambos são erros relativos L2 globais da saída nos quatro passos finais frente ao controle integral da GPU. A primeira estimativa ajusta os coeficientes por posição. A concentração mede a soma dos quadrados das mudanças individuais após GELU. A avaliação inclui a transição do passo 3 para o 4. Não equivale à precisão da saída.

Também ranqueamos por variação ponderada pela norma quadrática das colunas da segunda projeção e por resíduo de previsão ao omitir um passo de calibração de cada vez. No bloco 5, a ponderação com correção reduziu o erro a 18,23%, mas custou 608,23 ms com preparo contra 369,36 ms integrais. A seleção por grupos no i5 com seis threads atingiu 29,23% de erro e 204,31 ms contra 138,16 ms integrais na regressão por posição sem ponderação. O controle GPU divergiu 1,037% da captura CPU no bloco 5. As granularidades e as operações aritméticas diferem.

**Decisão.** Nas 24 variantes aproximadas dessa nova representação, o tempo contando seleção, organização, histórico e ajuste superou o respectivo controle. O laboratório OpenCL passa a reorganizar parcelas na GPU por padrão, com `--indexed` para grupos sem cópia dos pesos e `--host-pack` para o controle antigo. O renderizador continua integral. Manter a previsão experimental até demonstrar melhoria de tempo e qualidade em uma sequência independente. [Dados e erros por variante](data/anisora-representation.csv) e [instruções para reprodução](VIDEO.md#reproduce-the-new-experiments).
