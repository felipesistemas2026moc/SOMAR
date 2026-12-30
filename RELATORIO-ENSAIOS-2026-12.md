# Trio IA · O que os dois computadores conseguiram entregar

**Campanha de 29 e 30 de dezembro de 2026 · Windows e Linux · motor da versão 0.6**

## Resumo para decisão

**Eu manteria três modos de operação.** Para muitas perguntas, uma cópia por computador e fila compartilhada. Para uma resposta longa, o modelo inteiro no PC que consegue sustentá-lo, com comparação contra o par se houver aquecimento ou pressão de memória. Para um modelo grande demais para a memória destinada à IA em um único PC, dividir as camadas por memória disponível e manter a saída no coordenador.

| Pergunta | Resultado desta campanha | Decisão |
|---|---|---|
| Somar memória serviu para alguma coisa? | O 14B Q4 em carga integral respondeu com 6 GiB de orçamento em cada lado. Os dois controles que tentaram concentrar os pesos falharam. | Sim, sob os limites descritos na seção 5. O Linux sem esse limite também executa o modelo sozinho. |
| Dois computadores respondem mais rápido? | No 14B e no 32B, a média para 128 tokens caiu 17,6% e 20,3% com o par durante a proteção térmica. Descontando as pausas, o primeiro ficou um pouco pior e o segundo quase empatou. | Medir a resposta inteira. Não prometer aceleração universal. |
| E se houver várias pessoas? | Nas mesmas 500 tarefas, 98,93 s no Windows, 87,43 s na divisão proporcional e 79,00 s com fila dinâmica. Em 1.000, a dinâmica levou 182,22 s ante 237,05 s com divisão fixa calibrada. | É o melhor argumento atual para usar os dois PCs quando ambos comportam o modelo. |
| Criar mais núcleos virtuais resolve? | No mesmo núcleo, de uma para doze threads a taxa caiu 20,2% no Intel e 24,6% no Ryzen. | Começar com uma por núcleo físico e ajustar a leitura e a geração separadamente. |
| Trocar Windows por Linux? | No mesmo Intel os dois ambientes ficaram próximos até seis threads. O Ubuntu foi virtualizado. | Manter os sistemas atuais. Não há teste nativo no mesmo hardware que justifique migrar. |
| O que vale desenvolver agora? | A escolha automática de grupos melhorou 17 das 18 divisões testadas na FFN. A previsão de duração por fase reduziu o erro nas entradas longas. | Levar as duas ideias a um teste integrado controlado. Ainda não estão ligadas ao painel. |

**Sinal mais importante para o uso contínuo.** O sensor de controle térmico do Ryzen registrou um pico de 97,5 °C. A partir da identificação, o laboratório usou proteção temporária e reduziu o número de núcleos em testes prolongados. As medições com pausa incluem esse tempo. Antes de manter a máquina em carga contínua, recomendo revisar a refrigeração e repetir o controle. A proteção temporária da bancada não fica ativa no programa depois dos ensaios.

**Leitura rápida** · [1. Método](#1-o-que-foi-comparado) · [2. CPUs e sistemas](#2-processadores-sistemas-e-núcleos) · [3. GPU e cache](#3-gpu-integrada-cache-e-qualidade) · [4. Fila](#4-quando-existem-várias-pessoas-na-fila) · [5. Modelos grandes](#5-uma-resposta-em-dois-pcs)

**Experimentos** · [6. Rede e FFN](#6-comunicação-agrupamento-e-matrizes) · [7. Estágios](#7-sobrepor-duas-perguntas-na-mesma-cópia) · [8. Agrupamento](#8-uma-melhoria-comprovada-em-uma-operação) · [9. Aprendizado](#9-aprendizado-persistente-e-telemetria) · [10. Decisões e pendências](#10-decisão-de-engenharia-e-limites)

## 1. O que foi comparado

**Bancada.** O PC com Windows 10 tem um Core i5-8400, seis núcleos, seis processadores lógicos, 12 GB em módulos de 8 e 4 GB e uma Intel UHD 630. O servidor Ubuntu 24.04 tem um Ryzen 5 3400G, quatro núcleos, oito processadores lógicos e 16 GB instalados, com aproximadamente 13,5 GiB visíveis. A porta do Linux negociou 100 Mb/s. A do Windows negociou 1 Gb/s. O limite do caminho continua sendo o elo mais lento.

**O que significa repetir desde a 0.1.** A [retrospectiva](ANALISE-EXPERIMENTOS.md) mantém os resultados anteriores. Nesta campanha as hipóteses das versões antigas foram reavaliadas com o motor da 0.6, llama.cpp b13801, para reduzir diferenças de implementação. Não foi uma corrida entre todos os executáveis antigos. Testes de máquina única com auxiliares virtuais não contam como computadores independentes.

| Pergunta original | Novo controle |
|---|---|
| 0.1 a 0.3 · criar participantes e combinar CPU e GPU | Threads no mesmo núcleo, núcleos físicos, SMT, duas instâncias no mesmo chip, CPU e Vulkan direto e por RPC |
| 0.4 · combinar máquinas diferentes e somar memória | Mesmo Intel com dois ambientes, modelos grandes com e sem auxiliar e orçamento de memória por grupo |
| 0.5 · reduzir espera e evitar tráfego | Prefixos concorrentes, blocos, mensagens em trânsito, comparação por fase e por comprimento |
| 0.6 · decidir como distribuir | Filas maiores, estágios, cortes de matriz, repetição de previsões, aprendizagem e validação separada |

**Como ler os números.** A taxa completa divide os tokens gerados pelo tempo desde o pedido até o fim, com a leitura da entrada. A taxa de geração vem do relógio do motor após o processamento do prompt. TTFT é o tempo até o primeiro evento de texto ou token no cliente do ensaio. O p95 é o tempo até o qual 95% da amostra terminou. Para filas que chegam juntas, conta inclusive a espera por uma vaga. A carga inicial dos pesos fica separada. Uma resposta de tamanho forçado mede trabalho computacional. A avaliação de conteúdo usa perguntas com parada natural limitada.

**Controle de variação.** Cada configuração da grade recebeu uma entrada de aquecimento, três entradas de 41 tokens com 16 de saída, depois uma segunda passagem em ordem inversa. Foram 82 inicializações medidas no Windows e 122 no Linux, 612 respostas ao todo. Os rótulos incluem controles repetidos. Agrupando configurações idênticas, há 38 configurações Windows e 56 Linux. CPU Haswell selecionada pelo motor, lote e microlote 128, contexto 1.024, temperatura de amostragem zero e semente 42. O SHA-256 do 0,5B foi igual nos dois PCs. Carga inicial, geração e leitura não foram somadas de novo. As medianas de fases distintas podem vir de perguntas diferentes.

**Interferências.** O Linux manteve a atividade preexistente. Durante a primeira varredura e parte das filas houve download dos arquivos seguintes, no mesmo enlace. O ensaio curto de comunicação com duas camadas remotas do 0,5B coincidiu com parte do teste de prefixos no Linux. Por isso os tempos de prefixo são mais informativos pela ordem de grandeza e pelos tokens realmente reprocessados. Não se inferem diferenças de poucos pontos percentuais como vantagem definitiva. Nenhum resultado equivale a um teste controlado de sistemas operacionais instalados diretamente em hardware idêntico.

## 2. Processadores, sistemas e núcleos

### O que acontece quando acrescentamos uma única thread

Cada célula traz **taxa completa / apenas geração**, em tokens/s do 0,5B. Nas duas primeiras colunas os processos podiam usar um processador lógico de cada núcleo físico. Na última, podiam usar os oito IDs do Ryzen. A opção de usar todos os IDs dá liberdade ao escalonador e não garante uma disposição fixa.

| Threads | Intel, 6 IDs | Ryzen, 4 IDs | Ryzen, 8 IDs |
|---:|---:|---:|---:|
| 1 | 12,09 / 24,52 | 8,02 / 18,05 | — |
| 2 | 21,21 / 40,69 | 15,10 / 32,38 | — |
| 3 | 27,22 / 47,84 | 19,95 / 43,30 | — |
| 4 | 30,66 / 51,12 | **24,46 / 52,68** | 24,10 / 51,43 |
| 5 | 32,56 / 51,53 | 17,45 / 35,00 | 21,55 / 50,05 |
| 6 | **33,64 / 51,26** | 18,20 / 34,84 | 22,93 / 49,94 |
| 7 | 28,35 / 45,47 | 17,35 / 32,76 | 23,33 / 46,82 |
| 8 | 28,50 / 44,55 | 17,97 / 32,40 | 22,24 / 45,08 |
| 9 | 29,18 / 44,22 | 17,66 / 31,74 | 18,42 / 33,21 |
| 10 | 28,48 / 42,21 | 16,73 / 29,89 | 18,01 / 30,70 |
| 11 | 29,95 / 42,91 | 16,61 / 26,96 | — |
| 12 | 29,10 / 41,18 | 17,20 / 28,57 | 17,60 / 29,26 |
| 16 | 24,49 / 36,23 | 14,95 / 22,65 | 16,26 / 25,69 |
| 24 | 22,45 / 29,10 | 12,10 / 16,84 | — |
| 32 | 20,22 / 25,69 | 10,54 / 13,79 | — |
| 48 | 15,78 / 18,95 | 8,41 / 10,42 | — |
| 64 | 13,19 / 15,41 | 6,88 / 8,33 | — |

A sétima thread no Intel custou 15,7% na taxa completa. A quinta thread no Ryzen, restrita a quatro IDs, custou 28,7%. Liberar os irmãos SMT recuperou parte do desempenho. Nas quatro threads distribuídas por apenas dois núcleos com SMT, a taxa foi 16,33. A boa leitura de buffers observada antes nessa configuração não se converteu em vantagem de inferência.

| Threads presas ao mesmo e único ID | 1 | 2 | 3 | 4 | 6 | 8 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Intel, taxa completa | 11,44 | 11,11 | 11,10 | 10,53 | 9,96 | 9,51 | 9,13 |
| Ryzen, taxa completa | 8,06 | 7,84 | 7,55 | 7,00 | 6,73 | 6,38 | 6,08 |

**Por que o resultado piora.** O Intel gastou 2,73 segundos de CPU acumulados por consulta com seis threads e 5,96 com 64. O Ryzen passou de 2,53 com quatro para 6,50 com 64. O mesmo trabalho demorou mais e consumiu mais tempo total de CPU. Isso é compatível com disputa pelo tempo de execução, espera de outras threads e trabalho de coordenação. Não foi possível isolar quanto veio de memória, escalonamento ou falhas de cache. O Linux recusou o acesso de usuário aos contadores de hardware do perf. Mantivemos a política do sistema. Nenhuma dessas threads cria capacidade física extra.

### Windows e Linux no mesmo Intel

O Ubuntu temporário via WSL2 recebeu o mesmo GGUF, conferido por hash, em seu disco virtual. O teste alternou os ambientes e inverteu a ordem dos tamanhos. Foram dez consultas por combinação, 160 ao todo. A conexão com o cliente cruza a virtualização no WSL2. A coluna de geração ajuda a separar esse custo.

| Threads | Taxa completa Windows | Taxa completa WSL2 | Geração Windows | Geração WSL2 |
|---:|---:|---:|---:|---:|
| 1 | 11,96 | 12,20 | 24,46 | 24,16 |
| 2 | 20,78 | 21,03 | 40,03 | 38,68 |
| 3 | 26,93 | 27,19 | 46,85 | 45,89 |
| 4 | 30,42 | 30,34 | 51,13 | 49,52 |
| 5 | 32,41 | 31,63 | 51,99 | 48,93 |
| 6 | 33,09 | 32,33 | 51,05 | 47,97 |
| 7 | 27,11 | 11,54 | 44,24 | 13,42 |
| 8 | 28,10 | 10,35 | 44,65 | 11,84 |

**Interpretação.** Até seis threads a diferença de taxa completa ficou abaixo de 3% em módulo. Acima disso, o ambiente virtualizado perdeu muito mais. O custo de escalonar mais tarefas do que CPUs disponíveis é uma hipótese compatível. Para atribuí-lo especificamente ao Linux seria necessário repetir em instalação nativa no mesmo equipamento. A [importação de uma distribuição WSL](https://learn.microsoft.com/en-us/windows/wsl/use-custom-distro) usou a [base Ubuntu 24.04](https://cdimage.ubuntu.com/ubuntu-base/releases/24.04/release/). A distribuição de laboratório já foi retirada.

**O que explica a diferença entre os computadores físicos.** Na grade com seis e quatro threads, o Intel processou a entrada a 226,42 tokens/s e o Ryzen a 112,04. Na geração deram 51,26 e 52,68. Assim, para este modelo o Intel ganha principalmente quando há muita entrada para pouca saída. Trocar de sistema operacional só por causa dessa diferença não é uma decisão sustentada pelos dados. A RAM, a refrigeração, a carga de fundo e a CPU também mudam entre os PCs.

## 3. GPU integrada, cache e qualidade

### Separando GPU e comunicação

No Windows, três solicitações de oito tokens após aquecimento em cada modo. O RPC foi feito na própria máquina, sem atravessar o cabo.

| Execução | Primeiro evento, ms | Geração, tokens/s | Taxa completa |
|---|---:|---:|---:|
| CPU inicial | 189 | 51,14 | 24,62 |
| CPU por RPC | 203 | 45,07 | 22,32 |
| 12 camadas solicitadas na UHD e restante na CPU | 501 | 25,79 | 10,36 |
| UHD via Vulkan direto | 629 | 19,74 | 8,10 |
| UHD por RPC | 626 | 19,41 | 8,07 |
| CPU final | 195 | 45,78 | 22,95 |

O RPC introduziu custo na CPU, mas retirar essa comunicação da GPU mudou pouco o resultado. A UHD e a CPU compartilham recursos de memória. Os custos do backend Vulkan, da quantização e de mover dados são hipóteses que esta comparação não decompõe. A indicação é usar CPU para esse GGUF nessa máquina. Não há base para estender a conclusão a uma GPU dedicada. Em cada caminho com Vulkan, duas de três sequências coincidiram integralmente com as da CPU.

### Cache de prefixos

Cada documento A tinha 319 tokens na consulta original. Apresentamos A, repetimos A, trocamos o final, consultamos B e voltamos a A. Depois alteramos o meio ou o começo. O quadro usa o primeiro ciclo de cada orçamento no Windows. Cada célula traz **tempo até a primeira saída em ms / tokens da entrada recalculados**.

| Orçamento | Repetir A | Alterar final | Voltar de B para A | Alterar meio | Alterar início |
|---|---:|---:|---:|---:|---:|
| Desligado | 1.377 / 319 | 1.386 / 320 | 1.442 / 319 | 1.494 / 323 | 1.404 / 321 |
| 1 MiB | 22 / 1 | 31 / 3 | 1.359 / 319 | 738 / 163 | 1.311 / 321 |
| 8 MiB | 22 / 1 | 30 / 3 | 29 / 2 | 737 / 163 | 1.338 / 321 |
| 64 MiB | 22 / 1 | 30 / 3 | 29 / 2 | 748 / 163 | 1.789 / 321 |

No Linux, a volta de B para A caiu de 2.700 ms com 1 MiB para 39 ms com 8 MiB na primeira passagem. Nas duas máquinas, os tokens da resposta à repetição e ao retorno a A coincidiram com os da primeira execução em todos os ciclos. No segundo ciclo de 64 MiB até a variante que começava diferente já estava armazenada. Por isso é essencial separar o primeiro acesso de uma repetição.

**Decisão.** Manter as instruções e o documento estáveis no começo e colocar as partes variáveis ao final quando o sentido permitir. Oito MiB bastaram para alternar estes dois textos curtos no 0,5B. O tamanho necessário varia com o modelo e o contexto. Esse mecanismo reaproveita cálculos anteriores. Não é o cache L3, o armazenamento de pesos do auxiliar nem um cache da resposta pronta.

### Precisão do cache KV, reorganização e antecipação

Foram 12 perguntas com gabarito por configuração e máquina, incluindo capitais, aritmética, extração de uma sequência e identificação de conceitos. A comparação ignora caixa, espaços externos e ponto final. A saída para no fim natural ou em 12 tokens. As taxas vêm de uma carga separada de três saídas de 48 tokens por tipo. O teste repetitivo usa uma sequência curta de cores. A coluna normal usa uma solicitação aberta sobre biblioteca. Não se trata de uma avaliação geral de português.

| Modo | Acertos Intel / Ryzen | Normal Intel / Ryzen | Repetição Intel / Ryzen |
|---|---:|---:|---:|
| F16 automático | 7 / 7 | 40,61 / 37,57 | 34,72 / 28,48 |
| Solicitar reorganização de pesos | 7 / 7 | 36,91 / 36,98 | 35,59 / 26,78 |
| F16, Flash Attention desligada | 6 / 7 | 39,04 / 36,71 | 31,39 / 27,24 |
| F16, Flash Attention ligada | 7 / 7 | 33,81 / 33,76 | 35,10 / 26,04 |
| KV Q8, Flash Attention ligada | 6 / 6 | 41,42 / 36,10 | 34,64 / 27,32 |
| KV Q4, Flash Attention ligada | **0 / 0** | 41,90 / 34,14 | 34,76 / 26,43 |
| N-gramas 4 e 8 | 7 / 7 | 46,05 / 34,73 | 52,81 / 27,44 |
| N-gramas 2 e 4 | 7 / 7 | 38,39 / 32,46 | 43,82 / 26,15 |

**Os erros foram de naturezas diferentes.** No Intel, F16 respondeu Porto para a capital de Portugal e 4 livros quando sobravam 9. Houve uma resposta sobre o oceano que terminou antes de nomeá-lo. Com Q8, a capital da França virou Bruxelas, embora a sequência de cores tenha sido resolvida. Com Q4, apareceram Rio de Janeiro para a capital do Brasil, repetições de letras e trechos da própria instrução. O gabarito estrito pode penalizar uma explicação adicional, mas as falhas observadas vão além da formatação.

Com F16 e Flash Attention ligada, o resultado permaneceu em 7/12 nos dois PCs. Portanto, ligar Flash Attention por si só não reproduziu o colapso visto com Q4. Essa primeira bateria variou as chaves e os valores juntos. A próxima comparação os separa. O GGUF de pesos Q4_K_M permaneceu igual. Usaria F16 como referência e exigiria uma bateria maior antes de liberar outra precisão. Solicitar reorganização também não demonstra que todos os tensores foram reorganizados.

**Por que os n-gramas ajudaram em um caso.** Na sequência repetitiva o Intel aceitou 96 de 96 tokens propostos com janela 4 e proposta 8. No Ryzen o motor não registrou propostas nesse estímulo. Nos textos normais registrou 34 de 54 no Intel e 33 de 53 no Ryzen. Aceitar previsões economiza trabalho somente se a validação e a busca custarem menos do que gerar diretamente. Nem os estímulos idênticos garantiram a mesma sequência numérica entre plataformas. Uma política adaptativa precisa acompanhar propostas, aceitação, tempo líquido e qualidade.

### Uma configuração por fase

No primeiro teste, a combinação de cinco threads para gerar e seis para ler no Intel pareceu superar seis e seis por uma margem grande em textos maiores. O tempo da primeira rodada coincidiu com o fim do teste virtualizado. Repetimos com espera ativa desligada, afinidade estrita, ordem invertida, seis entradas curtas e quatro longas por combinação. As entradas longas repetiam o parágrafo sete vezes e pediam 24 tokens. As colunas são taxas completas.

| Geração / leitura | Intel, curta | Intel, longa |
|---|---:|---:|
| 4 / 4 | 28,55 | 12,66 |
| 4 / 6 | 31,26 | 15,53 |
| 5 / 6 | 31,54 | 15,30 |
| 6 / 5 | 30,02 | 14,17 |
| 6 / 6 | 32,22 | 15,46 |
| 7 / 6 | 29,09 | 14,77 |

**Uma hipótese que mudou.** A grande vantagem de 5 / 6 desapareceu no controle. Aumentar a leitura de quatro para seis threads com a geração fixa em quatro elevou a taxa longa em 22,7%. Diminuir as threads de geração de seis para quatro mantendo a leitura em seis quase não mudou o tempo longo. Para dividir o PC com outro serviço, testar 4 / 6 é mais promissor que reduzir tudo para quatro. Isso libera capacidade durante parte do trabalho, sem garantir exclusividade de dois núcleos.

Na grade inicial, desligar a espera ativa mantendo as demais opções deu 34,32 no Intel e 24,39 no Ryzen. Fixar os trabalhadores deu 33,44 e 24,68. Reservar um núcleo, com afinidade estrita e sem espera ativa, levou a 29,64 e 19,93. A comparação da reserva inclui uma redução de threads. Ela não prova que reservar um núcleo exclusivamente para compressão será ruim sob tráfego intenso.

### Repetição no Ryzen após os downloads

| Geração / leitura | Taxa curta | Taxa longa |
|---|---:|---:|
| 2 / 2 | 15,96 | 5,77 |
| 2 / 3 | 18,55 | 7,26 |
| 2 / 4 | 18,69 | 8,12 |
| 3 / 2 | 15,77 | 4,93 |
| 3 / 3 | 21,90 | 8,26 |
| 4 / 2 | 17,96 | 6,11 |
| 4 / 4 | 26,66 | 10,43 |

Nas rajadas curtas com intervalo de resfriamento entre configurações, 4 / 4 foi a melhor combinação do Ryzen. Quando se prefere ocupar somente dois núcleos na geração, usar quatro na leitura elevou a taxa longa de 5,77 para 8,12. A primeira exploração com SMT tinha indicado até 9,44 com oito threads gerando e quatro lendo. Na repetição, bastaram quatro físicas para superar esse valor. O controle com dois núcleos para os modelos grandes é uma escolha de sustentação térmica, sem alegação de ser o máximo da máquina.

### Instruções vetoriais e memória

Usamos os módulos do próprio pacote em pastas temporárias isoladas, com apenas uma variante de CPU disponível por vez. O log confirmou as extensões que cada módulo anuncia. Oito consultas por módulo, seis threads no Intel e ordem invertida. O Windows estava livre do modelo grande, em ensaio local no Linux.

| Variante do backend | Entrada, tokens/s | Geração, tokens/s | Taxa completa | Sequências iguais ao Haswell |
|---|---:|---:|---:|---:|
| x64 básico | 28,34 | 21,68 | 7,47 | 6/8 |
| SSE4.2 | 37,65 | 26,35 | 9,66 | 6/8 |
| Sandy Bridge, AVX | 137,10 | 47,60 | 25,61 | 2/8 |
| Haswell, AVX2, FMA e outras extensões | 241,36 | 51,17 | 34,29 | 8/8 |

A passagem de AVX para o módulo Haswell melhorou bem mais a leitura do que a geração. A primeira fase tem mais operações independentes disponíveis. A segunda precisa aguardar o token anterior e pode ficar limitada também pelo movimento de pesos. Cada variante muda um conjunto de rotinas, portanto o ganho não pode ser atribuído a uma instrução isolada. O motor já escolhia Haswell. Não é uma aceleração adicional de 4,6 vezes que se possa prometer a quem já usa a seleção automática.

### Que parte do KV merece investigação?

Para isolar o problema, fizemos um teste adicional trocando uma precisão por vez e repetindo F16 no final. Mesmas perguntas, Flash Attention ligada, até 24 tokens por resposta. As chaves K ajudam a localizar informação relevante e os valores V carregam o conteúdo a combinar.

| Chaves K / valores V | Acertos no Intel | Acertos no Ryzen |
|---|---:|---:|
| F16 / F16 antes e depois | 7 / 12 nos dois controles | 7 / 12 nos dois controles |
| Q4 / F16 | 0 / 12 | 0 / 12 |
| F16 / Q4 | 5 / 12 | 4 / 12 |
| Q8 / F16 | 5 / 12 | 5 / 12 |
| F16 / Q8 | 6 / 12 | 7 / 12 |
| Q4 / Q8 | 0 / 12 | 0 / 12 |
| Q8 / Q4 | 5 / 12 | 5 / 12 |
| Q4 / Q4 | 0 / 12 | 0 / 12 |
| Q8 / Q8 | 6 / 12 | 6 / 12 |

A piora acompanha **K em Q4** em todas as combinações testadas nos dois PCs. É uma forma mais precisa de reproduzir o problema. Ainda é preciso distinguir sensibilidade numérica do modelo, implementação da quantização e caminho de cálculo usado pelo motor. Não há diagnóstico de defeito específico no llama.cpp.

## 4. Quando existem várias pessoas na fila

**Como foi medido.** Uma réplica independente do 0,5B em cada computador, com processamento contínuo em lote. O cliente no Windows acompanha cada conclusão do Linux por um canal SSH persistente. Lançamos as tarefas como uma fila pronta, com pedidos curtos e comprimentos de saída de 4, 6, 8, 12, 24 ou 32 tokens. Cada conjunto de 100 gera 1.080 tokens. As vagas ficam ocupadas até o término do pedido. A medição inclui a coordenação e o retorno de dados de controle. Não mede um serviço de produção com conexões externas. A calibração usa 40 trabalhos extras em cada PC e não entra na duração de uma fila já configurada.

**Políticas.** Igual fixa metade das perguntas em cada PC. Por vagas divide na proporção das vagas. Proporcional usa a velocidade de uma execução curta anterior. Dinâmica envia a próxima pergunta ao PC que liberar uma vaga. Longas primeiro faz isso após ordenar pelo comprimento verdadeiro de saída, conhecido neste ensaio. Em uso normal seria preciso estimar esse comprimento, podendo errar. Os valores abaixo são medianas de duas ordens de chegada para cada combinação de 100 perguntas.

| Vagas Windows + Linux | Igual | Por vagas | Proporcional | Dinâmica | Longas primeiro |
|---|---:|---:|---:|---:|---:|
| 8 + 8 | 19,69 s | 19,69 s | 13,63 s | 13,43 s | 12,62 s |
| 10 + 6 | 18,87 s | 14,90 s | 13,85 s | 13,81 s | 13,02 s |
| 12 + 4 | 19,37 s | 15,95 s | 14,08 s | 13,73 s | 12,68 s |

O controle Windows com 16 vagas terminou em 21,55 s. Com oito vagas deu 18,67 s em uma rodada. O Linux com oito vagas deu 36,80 s em uma rodada. A divisão 10 + 6 que funcionou bem no teste antigo de 16 perguntas não dominou a fila maior. **O benefício veio principalmente de distribuir o trabalho conforme a capacidade.** Escolher a proporção de vagas teve efeito menor do que trocar o dono de uma tarefa que ainda nem começou.

### Sustentação e aquecimento

| Tamanho e política | Tarefas no Windows | Total | p95 desde a fila | Tokens/s totais |
|---|---:|---:|---:|---:|
| 500, Windows 16 | 500 | 109,35 s | 104,70 s | 49,38 |
| 500, proporcional 8 + 8 | 343 | 92,30 s | 85,99 s | 58,50 |
| 500, dinâmica 8 + 8 | 382 | 104,46 s | 101,92 s | 51,69 |
| 1.000, dinâmica 8 + 8 | 777 | 182,22 s | 166,82 s | 59,27 |
| 1.000, proporcional 8 + 8 | 685 | 237,05 s | 209,49 s | 45,56 |

As duas filas de 1.000 tinham os mesmos pedidos e a mesma ordem. A dinâmica levou 23,1% menos tempo, com p95 42,67 s menor. Cada uma entregou 10.800 tokens, sem falta ou repetição de identificadores. Houve igualdade completa da sequência de IDs de saída em 843 dos 1.000 pedidos entre os métodos. É um teste de capacidade de processamento. Não podemos declarar equivalência de todas as respostas. A ordem no lote e o equipamento que calcula um pedido podem mudar o resultado.

A rodada de 500 favoreceu a política proporcional, enquanto a de 1.000 favoreceu a dinâmica. As condições de carga ajudam a explicar a diferença. Quando um PC fica mais lento depois da calibração, uma fila que já destinou os pedidos a ele fica presa às previsões antigas. Na fila dinâmica a outra máquina pode continuar retirando tarefas. A quantidade efetivamente encaminhada ao Windows cresceu de 68,5% para 77,7%. Uma compilação de laboratório com um único trabalhador no Windows coincidiu com parte da primeira fila dinâmica de 500. A primeira série também teve download no Linux. O monitor marcou cerca de 99 s de suspensão no Linux durante a fila dinâmica de 1.000 e 115 s durante a proporcional. As suspensões coincidem parcialmente com trabalho útil no Windows. Foram amostras únicas por política e tamanho.

**Achado térmico.** Nas séries iniciais de 100 tarefas o sensor k10temp, campo Tctl, atingiu 97,5 °C em uma amostra de calibração. O sinal baixou a cerca de 42 °C em repouso. A [AMD publica 95 °C de Tjmax para o Ryzen 5 3400G](https://www.amd.com/en/support/downloads/drivers.html/processors/ryzen/ryzen-3000-series/amd-ryzen-5-3400g.html). Segundo a [documentação do k10temp](https://docs.kernel.org/hwmon/k10temp.html), Tctl comanda a refrigeração e pode diferir da temperatura real do chip. Não havia Tdie separado nesse driver. O registro justifica prudência. Não comprova que houve dano ou redução automática de frequência. Não havia leitura equivalente confiável de temperatura do Intel.

Ao identificar o pico, passamos a observar o sensor aproximadamente a cada 0,25 s e a pausar somente os executáveis nativos do ensaio no Linux ao ler pelo menos 82 °C, retomando abaixo de 66 °C. Há atraso de amostragem. A maior leitura posterior registrada pelo monitor foi 88,25 °C. Os valores são escolhas da bancada para esta sessão. As pausas entram no tempo de parede. A proteção começou durante a primeira fila de 500 no par. Para a comparação grande, a CPU do Linux passou a usar apenas dois núcleos físicos. Não houve alteração de BIOS, curva de ventoinha, kernel, limites do sistema ou serviços de produção.

### Repetição sem downloads ou compilação

O segundo controle usou outra ordem de chegada, idêntica para os três caminhos, e dois núcleos físicos no Linux. O Windows manteve seis. Não usamos a velocidade do Ryzen com quatro núcleos para escolher a proporção. Cada calibração do novo grupo foi refeita com o hardware efetivamente disponível.

| 500 pedidos | No Windows | Total | p95 desde a fila | Tokens/s agregados | Pausa do Linux |
|---|---:|---:|---:|---:|---:|
| Windows, 16 vagas | 500 | 98,93 s | 95,20 s | 54,58 | — |
| Par, 8 + 8, proporcional | 409 | 87,43 s | 82,76 s | 61,77 | 10,52 s |
| Par, 8 + 8, dinâmica | 368 | **79,00 s** | **74,26 s** | **68,36** | 0 s |

A fila dinâmica terminou em **20,2% menos tempo** que o Windows sozinho, com **25,2% mais tokens por segundo**. A espera no p95 diminuiu 22,0%. As duas formas de distribuir ficaram à frente do Windows. A vantagem da dinâmica sobre a proporcional também inclui uma pausa na proporcional. Não se deve simplesmente subtrair 10,52 s do tempo da fila, pois o outro PC continuou trabalhando. As respostas da dinâmica coincidiram token a token com as do controle local em 410 de 500 casos. Na proporcional foram 416 de 500.

Com 100 tarefas nessa repetição, a dinâmica levou 16,58 s em 8 + 8 e 14,58 s em 10 + 6. Ordenar pelas longas primeiro deu 16,09 e 13,81 s, respectivamente. A inversão da melhor divisão de vagas reforça a utilidade de medir a carga atual. Para quem quer reduzir a espera individual, também é necessário verificar se ordenar por tamanho adia demais os pedidos curtos.

Somando as duas séries, conferimos **9.880 pedidos em 64 filas**, dos quais 480 foram de calibração, e **106.704 tokens de saída**. Conferimos a unicidade dos identificadores dentro de cada fila e o número de tokens recebidos em cada resposta. Essas são execuções de um conjunto sintético repetido, não 9.880 conversas inéditas com usuários.

### E se os computadores fossem iguais?

Fizemos um controle de concorrência no mesmo chip. Duas instâncias com três núcleos físicos cada no Windows levaram 18,34 e 18,85 s para 100 pedidos. No Linux, duas instâncias com dois núcleos cada levaram 55,91 e 77,75 s com pausas térmicas. Cada uma tinha oito vagas. Dividir a CPU em dois processos não duplica os canais de memória, o resfriamento ou a capacidade do processador.

Como referência idealizada, duplicar o Windows de oito vagas, mantendo seu ritmo de 18,67 s por 100 pedidos e repartindo trabalho perfeitamente, daria 9,34 s. Duplicar o Linux de oito vagas a 36,80 s daria 18,40 s. São divisões aritméticas que supõem duas máquinas independentes, ritmo constante, trabalho divisível e nenhuma sobrecarga. Não medimos um par idêntico e não podemos usar essa projeção para uma resposta que atravessa camadas em série.

## 5. Uma resposta em dois PCs

### Desenho da comparação

Executamos diretamente o motor distribuído b13801 fornecido com o Trio IA. Coordenador no Linux, dois núcleos físicos, espera ativa desligada, um fluxo, contexto 512, F16, lote e microlote 128, sem reaproveitar o prompt. O auxiliar Windows usou seis threads na CPU. O trecho remoto foi enviado via RPC em loopback encaminhado por SSH. A projeção de saída voltou à CPU Linux por um segundo RPC local. O registro do carregador permitiu conferir a alocação. Neste ensaio o caminho de RPC não passa pela compressão e pela camada TLS do painel. Isso limita as comparações com a 0.6 anterior.

As duas perguntas longas pediram um guia para organizar uma biblioteca e outro para preservar água. Com o molde de conversa, foram 56 e 61 tokens nos Qwen2.5 e 60 e 65 no Qwen3 com o encerramento da seção de raciocínio no molde. Fizemos um aquecimento curto por carga. Os comprimentos das saídas longas foram forçados para comparar a mesma quantidade de trabalho. O quadro mostra a média das duas perguntas. Cada coluna é um ponto da mesma geração contínua, sem reiniciar a inferência. Os pontos não são repetições independentes.

| Modelo e execução | 1º token | 16 | 32 | 48 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|
| 14B Q4, Linux | 18,65 | 25,50 | 38,17 | 45,52 | 52,87 | 99,06 |
| 14B Q4, 41 + 8 | 16,63 | 24,33 | 32,54 | 40,58 | 48,55 | 81,59 |
| 32B IQ2, Linux | 46,31 | 85,41 | 118,80 | 152,44 | 186,10 | 320,54 |
| 32B IQ2, 55 + 10 | 42,63 | 74,69 | 103,39 | 126,49 | 155,76 | 255,44 |
| 30B A3B IQ2, Linux | 18,95 | 31,66 | 45,18 | 58,66 | 72,11 | — |
| 30B A3B IQ2, 41 + 8 | 21,88 | 34,47 | 47,83 | 60,89 | 73,98 | — |

**Tempos em segundos, com pausas, depois da carga.** Os cortes incluem a etapa final no coordenador. Foram oito camadas do 14B, dez do 32B e oito do 30B no Windows. Para o 14B e o 32B executamos primeiro o Linux e depois o par. Para o 30B a ordem foi inversa.

| Saída completa | Pergunta | Linux, s | Par, s | Pausas Linux / par, s | Estimativa sem pausas Linux / par, s |
|---|---|---:|---:|---:|---:|
| 14B, 128 | Biblioteca | 87,74 | 81,05 | 10,61 / 0 | 77,13 / 81,05 |
| 14B, 128 | Água | 110,39 | 82,13 | 31,62 / 0 | 78,77 / 82,13 |
| 32B, 128 | Biblioteca | 314,53 | 238,19 | 83,98 / 10,54 | 230,55 / 227,65 |
| 32B, 128 | Água | 326,56 | 272,68 | 94,09 / 42,62 | 232,47 / 230,06 |
| 30B, 64 | Biblioteca | 72,21 | 76,98 | 0 / 0 | 72,21 / 76,98 |
| 30B, 64 | Água | 72,02 | 70,99 | 0 / 0 | 72,02 / 70,99 |

**Por que é importante separar as pausas.** O tempo observado é o que alguém esperou. A última coluna subtrai os intervalos do monitor em que os executáveis ficaram suspensos no Linux. Não recompõe a frequência que a CPU teria, não desfaz o efeito do resfriamento e pode incluir tempo de comunicação simultâneo no Windows. Trata-se de diagnóstico aproximado. Não é um ensaio independente com refrigeração melhor.

- No 14B, a economia média real foi de 17,47 s, cerca de **17,6%**. Sem as pausas, a projeção passa de 77,95 para 81,59 s. A estimativa de geração ativa foi de 2,14 para 1,96 tokens/s. O par começou antes e perdeu essa vantagem entre 32 e 48 tokens na média ajustada. Isso é compatível com o ponto de cruzamento calculado na retrospectiva.
- No 32B, a economia média real foi de 65,10 s, cerca de **20,3%**. A diferença descontando pausas encolhe para 2,65 s, cerca de 1,1%. As taxas de geração estimadas dessa forma são 0,685 e 0,682 tokens/s. O ponto de cruzamento projetado anteriormente não se repetiu até 128 tokens. O ganho veio principalmente de menos pausas, com uma vantagem pequena na entrada.
- No 30B, o par gerou a 1,21 contra 1,18 tokens/s, mas o carregamento tardio de dados durante a primeira pergunta mudou o resultado final. A diferença de 1,87 s na média favoreceu o Linux. Uma pergunta favoreceu cada modo.

**Controle de respostas.** Nos dois caminhos, os três modelos responderam Brasília, 42 e Lisboa às perguntas curtas sobre Brasil, 17 + 25 e Portugal. Os tokens dessas respostas coincidiram entre as máquinas. Nas saídas longas, os primeiros tokens diferentes apareceram nas posições 21 e 111 no 14B e 47 e 54 no 32B. No 30B houve coincidência integral, inclusive nas 128 posições dos dois textos longos somados. Amostragem gulosa reduz a variação, mas alterações na ordem do cálculo podem trocar a escolha quando vários tokens têm notas próximas. A amostra é insuficiente para garantir equivalência semântica ou uso profissional.

**Controle de ordem.** Após a rodada em dupla, voltamos ao 14B local e repetimos a saída com limite de 32. Os tempos foram 33,60 e 43,83 s, média de 38,71 s, contra 38,17 s no ponto equivalente das primeiras chamadas. No 32B local reaberto mais tarde, foram 124,49 e 124,28 s para 32 tokens, contra 118,80 s na primeira série e 103,39 s no par. A variação é suficiente para exigir novas rodadas antes de aceitar uma vantagem pequena.

### Carregamento e memória

| Modelo | Carga Linux / par | Pesos do trecho Windows | Pico de memória comprometida observado no grupo Windows |
|---|---:|---:|---:|
| 14B | 89,91 / 119,79 s | 1.312,62 MiB | 1.390 MiB |
| 32B | 58,47 / 113,10 s | 1.214,73 MiB | 1.300 MiB |
| 30B | 5,12 / 129,80 s | 1.344,63 MiB | 1.401 MiB |

Foram medições de inicialização com estados diferentes do cache do sistema. O 14B local recarregou depois em apenas 2,51 s. O 30B local rodou depois da versão distribuída e aproveitou os arquivos em cache. Os números não servem como estimativas universais de partida fria. A vantagem de geração desaparece facilmente quando é preciso reconstruir a sessão a cada pergunta.

No 14B e no 32B, após aquecimento, o processo coordenador não registrou novas leituras de armazenamento nem faltas maiores de página durante as quatro respostas longas de cada modelo. O 14B local chegou a cerca de 8.756 MiB residentes. O 32B local chegou a 8.836 MiB. Páginas mapeadas também podem constar da memória que o Linux considera recuperável. Por isso a memória disponível do sistema não permite concluir sozinha se o modelo cabe confortavelmente. O sistema já tinha swap em uso e continuou executando outros serviços.

### Especialistas e carregamento antecipado

Na primeira série, o 30B distribuído tinha 888 MiB residentes no processo principal logo após o carregador indicar prontidão. O primeiro texto após o aquecimento provocou 2.354 faltas maiores e 1.089.765.376 bytes lidos. No segundo, 437 faltas e 136.118.272 bytes. As consultas acessam conjuntos de pesos que podem diferir da pergunta de aquecimento. No controle local seguinte o processo já mostrava cerca de 7.893 MiB residentes e não registrou leituras durante as respostas. Essa diferença favoreceu o controle local. É a razão para a nova série com buffers de CPU alocados explicitamente.

Na repetição com carga explícita e ordem invertida, uma primeira tentativa de carregar o par foi interrompida pela proteção ao observar pressão de memória no Linux. Havia RAM disponível, mas o indicador de espera por memória em dez segundos atingiu 16,84%. O teste foi retomado após o indicador cair, com a proteção mantida. A tentativa interrompida não entra na média de resposta.

| Pesos carregados antecipadamente | Carga até pronto | Primeira resposta, 64 tokens | Segunda resposta, 64 tokens | Média após aquecimento |
|---|---:|---:|---:|---:|
| Linux | 42,34 s | 72,71 s | 71,89 s | 72,30 s |
| Linux + Windows | 145,99 s | 69,84 s | 70,00 s | 69,92 s |

Nenhuma das quatro respostas registrou pausa, leitura de armazenamento atribuída ao processo coordenador ou falta maior de página. As sequências foram idênticas às duas anteriores, tanto no Linux quanto no par. A vantagem mudou de lado, com cerca de **3,3% menos tempo** para a dupla quando os dois caminhos começaram com os pesos alocados. Isso equivale a 2,38 s por resposta, diante de 103,65 s extras para iniciar a sessão nesta série. Mantida essa diferença, seriam necessárias cerca de 44 respostas semelhantes só para compensar a diferença inicial. É uma conta ilustrativa, sem incluir a tentativa interrompida, o aquecimento ou possíveis mudanças no cache.

A ordem de execução, o estado inicial do armazenamento e a política de carga também mudaram. A investigação confirmou que uma única pergunta de aquecimento pode não trazer todos os dados que as próximas usarão. Ainda não há evidência suficiente para afirmar que o par sempre ganha com MoE. A melhor aplicação candidata é uma sessão longa com pesos já residentes.

### Orçamento de 6 GiB por máquina

**Pergunta operacional.** É possível manter a parte principal do modelo alocada quando o processo individual não pode reservar memória para os pesos? Para esse teste do Qwen2.5 14B Q4_K_M de 8.988.110.976 bytes, desativamos o mapeamento dos pesos sob demanda no motor. Essa escolha torna a alocação parte explícita do ensaio. Nenhum limite foi aplicado à máquina inteira.

| Cenário | Resultado observado |
|---|---|
| Linux isolado | O grupo temporário com MemoryMax de 6 GiB e MemorySwapMax zero foi encerrado por falta de memória. O diário do próprio grupo confirmou o evento. |
| Todas as 49 etapas do modelo pedidas ao auxiliar Windows | O processo de RPC em um Job Object de 6 GiB recusou um buffer de 8.544.198.656 bytes, cerca de 7,96 GiB. O coordenador Linux ainda abria o arquivo. Não foi uma instalação local independente do modelo inteiro no Windows. |
| 27 etapas Linux + 22 Windows | Carregou em 335,56 s. Após aquecimento, concluiu duas saídas de 16 tokens em 19,02 e 19,63 s. Respondeu Brasília em 7,96 s. |

A distribuição dos buffers foi 4.482,74 MiB na CPU Linux, 609,10 MiB na projeção de saída local e 3.474,20 MiB no Windows. O grupo Linux marcou pico de 6.144 MiB, incluindo cache de arquivo recuperável, e cerca de 6.142 MiB nas respostas. A soma da memória residente dos dois processos principais foi próxima de 5.263 MiB. O grupo Windows teve pico observado de 3.575 MiB de memória comprometida. O grupo Linux permaneceu com zero de swap e o processo coordenador não registrou leituras adicionais de armazenamento nem faltas maiores de página nessas respostas.

**Conclusão de capacidade.** O par executou a carga integral com os limites ativos, enquanto concentrar os pesos em qualquer dos dois destinos falhou neste modo. Isso demonstra utilidade para um orçamento de alocação. Os limites não têm contabilidade idêntica. O grupo Linux inclui páginas de arquivo e o Job Object limita memória comprometida, sem proibir paginação do Windows. No controle Windows a tentativa rejeitada aparece no contador de pico da reserva, embora o processo tivesse apenas 6 MiB residentes na amostra. Uma reserva rejeitada não é RAM efetivamente consumida.

Com o orçamento artificial retirado, o Linux executou o mesmo modelo sozinho. Não demonstramos ainda um modelo que exceda a capacidade física individual de ambos em todos os modos possíveis. Também não provamos que o par sustente contextos extensos com apenas 6 GiB por lado. O grupo Linux atingiu o limite e precisou recuperar páginas de arquivo. Eu manteria folga adicional em uso contínuo.

### Saída no coordenador e cache de pesos

Repetimos a divisão do 0,5B, com oito camadas no Windows. Ao incluir também a projeção de saída no Windows, a primeira pergunta levou 2,25 s para 16 tokens. Devolvendo a projeção ao Linux, ficou em 1,31 s e em 1,27 s na repetição. A taxa de geração passou de cerca de 10 para 29 tokens/s. Trazer a projeção de volta evita transportar a pontuação de todo o vocabulário entre os PCs. Em outra rodada, com 32 tokens, o Linux isolado levou 1,87 e 1,76 s, contra 1,96 e 1,76 s no par. A melhor opção entre as formas de dividir não necessariamente supera a execução individual.

O cache de arquivos do auxiliar foi habilitado em um diretório vazio e exclusivo. Nos oito blocos do 0,5B, a primeira carga levou 7,824 s e a segunda 7,832 s. Não apareceu arquivo persistido para esse trecho. A configuração sozinha não foi suficiente para repetir a economia de tráfego registrada na 0.6. O tamanho e a elegibilidade dos tensores precisam ser conferidos em cada GGUF.

No 14B, uma camada de 166,41 MiB no auxiliar produziu cinco arquivos elegíveis, com 167.178.240 bytes no total. Reiniciar o auxiliar com o mesmo cache reduziu a carga de 18,32 para 4,43 s, aproximadamente **75,8%**. A consulta equivalente, depois do aquecimento, levou 26,09 e 25,93 s e os IDs coincidiram. A economia apareceu na preparação da sessão. A variação do cache do sistema operacional também pode afetar o carregamento. O diretório de cache do ensaio foi temporário, separado dos modelos preservados.

### Antecipação por modelo menor

Usamos o mesmo 14B como verificador e o 0,5B como rascunho, com as duas perguntas abertas limitadas a 32 tokens. No teste remoto, o primeiro ensaio falhou ao tentar selecionar RPC0 antes de registrá-lo. Corrigimos a ordem dos argumentos no laboratório, verificamos a lista de dispositivos e confirmamos todas as 25 etapas do rascunho no auxiliar, com o verificador no Linux. Os 373,71 MiB do buffer RPC no Windows confirmam a participação da CPU remota. A palavra GPU no log é o nome usado pelo motor para o destino de descarregamento. O servidor RPC foi explicitamente iniciado com a CPU.

| Variante | Propostas aceitas / avaliadas | Tempo médio total | Estimativa média descontando as pausas |
|---|---:|---:|---:|
| Controle local repetido, sem rascunho | — | 38,71 s | 33,54 s |
| Rascunho local, até 1 | 25 / 35 | 46,22 s | 35,77 s |
| Rascunho local, até 3 | 38 / 68 | 56,03 s | 40,09 s |
| Rascunho no Windows, até 1 | 25 / 35 | 40,80 s | 40,80 s |

As duas sequências de 32 tokens de cada variante coincidiram com o controle. A taxa de aceitação foi boa com uma proposta, mas preparar o rascunho, verificar blocos e transferir dados consumiu a economia. O rascunho remoto superou o local no tempo de parede e perdeu para o controle sem rascunho. Essa implementação não demonstrou verificação e antecipação totalmente concorrentes. Eu manteria a opção desligada por padrão para essa combinação.

## 6. Comunicação, agrupamento e matrizes

### O que pode ser transmitido em paralelo

Eco binário com conteúdo pseudoaleatório verificável, mesma quantidade total de bytes e conexão persistente. Cada valor é a mediana de sete séries, cada uma com 64 trocas lógicas de ida e volta, depois de uma série de aquecimento. Os dados representam vetores de 5.120 elementos. O teste isola o transporte e não inclui as operações do modelo. O TLS adicional foi validado no túnel com certificado temporário próprio. Os endpoints ficaram em loopback.

| Formato e tamanho em cada direção | SSH em série | SSH, quatro em trânsito | SSH, pacotes de quatro | TLS sobre SSH, série | TLS, quatro em trânsito | TLS, pacotes de quatro |
|---|---:|---:|---:|---:|---:|---:|
| Q8_0, 5.440 bytes | 95,16 | 61,10 | 73,98 | 99,79 | 55,53 | 73,31 |
| FP16, 10.240 bytes | 153,13 | 112,46 | 126,41 | 157,27 | 98,55 | 128,03 |
| FP32, 20.480 bytes | 286,13 | 183,26 | 240,82 | 276,58 | 196,19 | 533,44 |

Tempos em milissegundos. Quatro mensagens em trânsito usam quatro pedidos independentes antes de ler as respostas. Agrupar empacota quatro vetores em uma única mensagem. Um pacote maior não foi sempre melhor. Na maior célula com TLS o tempo subiu para 533,44 ms. A sequência de 64 operações dependentes de uma só pergunta não pode enviar o vetor da próxima camada antes de calculá-lo. O ganho de manter dados em trânsito é mais aplicável a consultas independentes.

### Um atraso específico das mensagens pequenas

O eco inicial de 64 mensagens de 32 bytes levou cerca de 4,27 segundos com e sem TLS sobre o túnel local, muito mais do que vetores de vários KiB. Para investigar, medimos mais 13 tamanhos em três caminhos, com 17 idas e voltas por combinação. Cada carga incluía ainda um cabeçalho de quatro bytes. A tabela mostra a mediana por troca, em milissegundos, iniciada pelo cliente de teste no Windows.

| Dados | Canal binário da sessão SSH | Encaminhamento local SSH | Encaminhamento inverso SSH |
|---:|---:|---:|---:|
| 32 bytes | 0,428 | 66,642 | 0,380 |
| 64 | 0,434 | 66,481 | 0,379 |
| 128 | 0,426 | 66,026 | 0,386 |
| 256 | 0,467 | 0,480 | 0,404 |
| 1.024 | 0,657 | 0,662 | 0,626 |
| 5.440 | 1,494 | 1,515 | 1,490 |
| 20.480 | 4,302 | 4,398 | 4,383 |

O atraso de aproximadamente 66 ms foi reproduzido em uma configuração específica de encaminhamento e desapareceu entre 128 e 256 bytes. Não representa o tempo de propagação do cabo. Não medimos diretamente o temporizador, o agrupamento interno do OpenSSH ou as confirmações TCP que poderiam explicá-lo. Antes de alterar o protocolo, vale comparar o tráfego real de controle nos dois sentidos. A inferência grande usou encaminhamento inverso com as operações partindo do Linux, uma direção de aplicação diferente da desta sonda. Não atribuímos automaticamente a cada RPC do modelo esse atraso. Não houve alteração de firewall nem exposição direta do RPC na rede.

### Dividir a mesma operação entre os computadores

Usamos os pesos reais das projeções FFN, com vetores de entrada sintéticos. Cada linha compara a operação completa no Windows com as melhores medianas dos cortes examinados. Foram sete cortes na camada zero de cada modelo e três na camada 31 do 32B. Os cortes foram arredondados a múltiplos de 256. Cada combinação de corte e formato teve 25 amostras após preparação dos pesos. Os pesos foram enviados uma vez por camada e ficaram residentes durante os cortes. As taxas não incluem a atenção, o restante do bloco nem a carga inicial dos pesos.

| FFN, tempo em ms | Local antes | Local repetido¹ | FP32 no par | FP16 no par | Q8 no par | Fração Linux do melhor Q8 | Erro relativo Q8² |
|---|---:|---:|---:|---:|---:|---:|---:|
| 14B, camada 0 | 5,89 | 5,94 | 10,05 | 8,51 | 7,90 | 29,63% | 0,73% |
| 32B, camada 0 | 7,31 | 7,31 | 12,94 | 11,27 | 10,12 | 39,81% | 0,88% |
| 32B, camada 31 | 7,57 | 8,65 | 15,15 | 11,63 | 11,26 | 35,19% | 0,97% |

¹ Mediana dos controles completos executados novamente ao longo dos cortes. Cada formato pôde escolher o seu melhor corte. A comparação, portanto, favorece a alternativa distribuída.

² Norma da diferença dividida pela norma do resultado FP32 local da operação quantizada. O erro de FP32 dividido ficou abaixo de 0,000001 nesse vetor. Q8 e FP16 aqui são formatos experimentais com perda para ativações. Não correspondem à compressão reversível do painel, ao formato dos pesos nem à precisão do cache KV.

**O que retiramos do caminho crítico.** Para a camada zero do 32B, somar os vetores em Python levou 0,453 ms, contra 0,004 ms com a soma vetorizada por NumPy. Empacotar e desfazer Q8 no Windows levou cerca de 0,080 ms e o eco do vetor Q8 via canal binário SSH levou 1,48 ms. No melhor corte Q8, os cálculos isolados das partes Windows e Linux levaram 4,25 e 4,12 ms. No caminho completo, esperar a resposta antes de calcular localmente deu 10,56 ms. Enviar primeiro e calcular enquanto a resposta viaja deu 10,12 ms. Soma vetorizada e cortes próximos do equilíbrio foram úteis, mas ainda sobrou tempo de espera e coordenação suficiente para perder do controle de 7,31 ms. A diferença não identifica o custo exclusivo de uma biblioteca ou do cabo.

### O que mudou quando havia quatro entradas independentes

Na camada zero do 32B fizemos mais 15 ensaios de corte. Variamos quatro, cinco ou seis threads no Windows e pedimos espera passiva em duas variantes. No ensaio exploratório com seis threads em espera passiva e 39,81% da FFN no Linux, a mediana Q8 isolada foi 12,31 ms. Enviar quatro entradas antes de esperar as respostas reduziu o tempo por entrada a 5,18 ms. Esse primeiro ensaio repetia o mesmo vetor. Para conferir, utilizamos quatro vetores distintos e incluímos o lote nativo local de quatro em vez de comparar só com chamadas avulsas.

O reteste alternou em ordem aleatória quatro métodos em 23 ciclos por configuração. Os valores são medianas **por entrada** em milissegundos. Cada pacote remoto carregou um vetor, com quatro enviados antes de começar a colher os resultados.

| Threads Windows | Parcela Linux | Local individual | Local em lote de 4 | Par em fluxo Q8 | Par em fluxo FP16 | Vitórias de Q8 contra lote local |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 45,37% | 7,374 | 5,816 | 5,560 | 5,973 | 14/23 |
| 6 | 39,81% | 7,492 | 5,895 | **5,397** | 5,611 | 17/23 |
| 6 | 35,19% | 7,521 | 6,157 | 5,781 | 6,185 | 16/23 |
| 6 | 45,37% repetido | 7,548 | 6,059 | 6,469 | 6,263 | 8/23 |
| 5 | 45,37% | 8,321 | 7,145 | 6,009 | 6,077 | 18/23 |
| 5 | 39,81% | 8,727 | 7,526 | 6,343 | 6,431 | 19/23 |
| 5 | 35,19% | 8,831 | 7,744 | 6,621 | 6,876 | 21/23 |
| 5 | 45,37% repetido | 8,865 | 7,736 | 6,054 | 6,240 | 19/23 |

No melhor corte com seis threads, Q8 reduziu 8,4% do tempo por entrada em relação ao lote local da mesma série. O erro relativo frente à referência foi 0,90% com Q8 e 0,34% com FP16. O lote local coincidiu numericamente com a referência usada. A repetição do corte de 45,37% com seis threads inverteu o resultado. A variante de cinco threads também restringiu a afinidade e usou a política usual de espera, por isso não isola o efeito de reservar um núcleo.

**A nova possibilidade é paralelizar operações independentes já em espera.** Dividir uma única entrada não venceu. Manter quatro em trânsito permitiu aproveitar os intervalos entre envio e retorno e, em alguns cortes, superar o lote local. A precisão da resposta completa precisa ser validada antes de usar compressão com perda na rede. Não se deve multiplicar essa economia pelo número de camadas e anunciá-la como ganho de geração.

## 7. Sobrepor duas perguntas na mesma cópia

O [protótipo de dois estágios](gestor/pipeline_qwen.py) divide as 24 camadas do 0,5B. O Linux calcula o início e o Windows conclui cada passagem. Usamos dois conjuntos já fixados de tokens de entrada sobre as capitais do Brasil e da França, 32 tokens de saída por pergunta, dois caches de contexto separados em F32 e comparação com a sequência de referência de cada tamanho de bloco. O trecho remoto lê o mesmo GGUF do disco local. A inicialização não entra no tempo. Alternamos a ordem série e sobreposição. Os intervalos de resfriamento por segurança entre rodadas foram excluídos do cronômetro.

**Como ler o corte.** A linha 13 significa 13 camadas iniciais no Linux e 11 no Windows. A espera mede o tempo bloqueado no Windows ao receber a ativação. Inclui cálculo remoto pendente, transmissão e escalonamento. Não é só latência da rede. A primeira saída é a mediana dos dois tempos iniciais por rodada.

| Corte, bloco 8 | Repetições | Série, s | Sobreposto, s | Espera por dados no Windows, s | Primeira saída sobreposta, s |
|---:|---:|---:|---:|---:|---:|
| 9 | 5 | 2,206 | 1,418 | 0,137 | 0,362 |
| 11 | 5 | 2,173 | 1,233 | 0,152 | 0,341 |
| 13 | 5 | 2,164 | 1,159 | 0,179 | 0,330 |
| 15 | 5 | 2,054 | 1,127 | 0,265 | 0,353 |
| 17 | 5 | 2,032 | **1,092** | 0,340 | 0,390 |
| 18 | 3 | 1,923 | 1,107 | 0,395 | 0,408 |
| 19 | 3 | 1,930 | 1,146 | 0,476 | 0,414 |
| 20 | 3 | 1,984 | 1,201 | 0,592 | 0,439 |
| 22 | 3 | 1,895 | 1,292 | 0,775 | 0,470 |

No corte 13, o tempo bloqueado no Windows caiu de 1,210 s para 0,179 s com a sobreposição. A conta local ficou em torno de 0,96 a 0,99 s. **Há trabalho realmente sobreposto no protótipo.** Transferir algumas camadas a mais para o Linux reduziu o trabalho do Windows, até que as esperas começaram a dominar. Para começar a resposta antes, 13 foi mais atraente. Para terminar o conjunto, 17 apresentou a melhor mediana. Nas cinco repetições do corte 17, os tempos foram 1,351, 1,092, 1,087, 1,090 e 1,517 s. O corte 18 ficou entre 1,099 e 1,134 s em três repetições. Não há vencedor estável entre cortes vizinhos.

Repetir o corte 13 no final deu 1,164 s. Usar cinco threads no Windows e quatro no Linux deu 1,152 s. Usar seis no Windows e três no Linux deu 1,238 s. Reservar uma thread no Windows foi praticamente neutro no teste. Não foi implementada atribuição exclusiva de um núcleo ao compressor.

### O concorrente correto é o lote local

Comparamos com o motor nativo aceitando as mesmas entradas, cache F32, Flash Attention desligada, uma ou duas vagas e cinco rodadas. A referência muda quando muda a maneira de calcular a entrada. A comparação de IDs é exigente e não equivale a um gabarito de conhecimento.

| Caminho para duas respostas | Tempo mediano | Sequências completas iguais à referência indicada |
|---|---:|---|
| Protótipo local Windows, bloco 8 | 1,598 s | 10 de 10, bloco 8 |
| Nativo Windows, uma vaga, microlote 8 | 1,555 s | 10 de 10, bloco 8 |
| Nativo Windows, duas vagas, microlote 8 | 1,046 s | 0 de 10, bloco 8 |
| Nativo Windows, duas vagas, microlote 128 | **1,000 s** | 0 de 10 contra bloco 8, sem referência própria de 128 |
| Nativo Linux, duas vagas, microlote 128 | 1,555 s | 0 de 10 contra bloco 8 |
| Par sobreposto, corte 17, bloco 8 | 1,092 s | 10 de 10, bloco 8 |
| Nativo Windows, duas vagas, microlote 1 | 1,323 s | 10 de 10, bloco 1 |
| Par sobreposto, corte 13, bloco 1 | 1,263 s | 10 de 10, bloco 1 |
| Par sobreposto, corte 17, bloco 1 | 1,239 s | 6 de 6, bloco 1 |

Com bloco 1, o corte 17 reduziu a mediana em cerca de 6,4% frente ao nativo Windows com duas vagas. Os intervalos das repetições se sobrepõem. O melhor lote nativo livre de exigência de identidade continuou mais rápido que o melhor par observado. Os primeiros textos continuaram começando por Brasília e Paris nas configurações locais inspecionadas, mesmo com diferenças em tokens posteriores. O protótipo ainda está restrito a duas entradas curtas, contexto de 64 posições por pergunta e essa arquitetura específica. Não foi demonstrada a mesma sobreposição dentro do 14B, 32B ou MoE.

## 8. Uma melhoria comprovada em uma operação

### Por que medir os tamanhos vizinhos

Primeiro variamos o número de vetores na FFN da camada zero, com quatro núcleos físicos no Linux. Cada comparação repetiu nove vezes a mesma quantidade de entradas em chamadas individuais ou juntas, alternando a ordem. Os vetores são sintéticos, independentes, e os pesos vêm dos arquivos GGUF reais. Os tempos são medianas em milissegundos para o lote inteiro.

| Entradas | 14B separadas | 14B juntas | 32B separadas | 32B juntas |
|---:|---:|---:|---:|---:|
| 4 | 17,38 | 11,91 | 44,83 | 41,64 |
| 7 | 30,70 | 20,43 | 59,07 | 54,67 |
| 8 | 34,68 | 45,93 | 66,98 | 103,91 |
| 9 | 39,55 | 46,49 | 75,41 | 104,61 |
| 12 | 55,14 | 55,29 | 99,37 | 103,40 |
| 15 | 65,79 | 47,01 | 128,21 | 104,48 |
| 16 | 70,18 | 46,21 | 144,38 | 109,33 |
| 17 | 74,65 | 81,99 | 146,90 | 196,20 |
| 24 | 104,68 | 81,97 | 210,48 | 192,64 |

Também medimos 2, 3, 5, 6, 10 e 20 entradas. O salto de custo em 8 e 17 apareceu nos dois arquivos. No 32B apareceu também uma pequena diferença numérica a partir de oito. Isso sugere mudanças na rotina de multiplicação ou no preenchimento dos blocos. O acesso negado aos contadores de hardware e a falta de rastreamento interno dessa decisão impedem cravar a causa. O resultado prático independe de adivinhar qual rotina foi selecionada.

### Escolher grupos com os próprios tempos observados

O laboratório registrou o tempo de cada tamanho na camada zero. Para uma quantidade de entradas, avaliou os tamanhos medidos que cabiam, somando o custo de cada grupo ao menor custo já calculado para as entradas restantes. Para uma entrada isolada usou a mediana do tempo unitário das medições separadas. A função `agrupar_por_tempo` preserva o número de entradas. Usamos o mesmo algoritmo na repetição e verificamos que a implementação salva reproduziu os 24 planos. Nenhum tamanho de lote foi imposto ao painel.

No reteste, invertemos a ordem dos vetores e usamos uma parte diferente da sequência de dados. Houve nove comparações por caso. Para verificar generalização, aplicamos também o perfil da camada zero do 32B na camada 31, que não participou da escolha.

| Modelo e camada | Entradas | Escolha | Tempo original → escolhido | Redução de tempo |
|---|---:|---|---:|---:|
| 14B, 0 | 8 | 4 + 4 | 55,37 → 28,69 ms | 48,2% |
| 14B, 0 | 17 | 7 + 7 + 3 | 82,10 → 50,90 ms | 38,0% |
| 32B, 0 | 8 | 7 + 1 | 106,08 → 65,23 ms | 38,5% |
| 32B, 0 | 17 | 16 + 1 | 203,19 → 126,81 ms | 37,6% |
| 32B, 31 | 8 | 7 + 1 | 99,37 → 76,32 ms | 23,2% |
| 32B, 31 | 12 | 7 + 5 | 117,30 → 137,29 ms | **piora de 17,0%** |
| 32B, 31 | 17 | 16 + 1 | 185,41 → 110,29 ms | 40,5% |

**Resultado central.** Em seis dos 24 casos, o algoritmo manteve o lote único. Nas 18 mudanças, 17 reduziram o tempo mediano e uma aumentou. A redução mediana entre os seis casos alterados de cada perfil foi de 33,1% no 14B, 28,8% no 32B camada zero e 15,9% na camada 31. O maior erro relativo do resultado agrupado frente ao cálculo individual ficou abaixo de 0,000083 nos vetores testados. Isso não garante que a escolha do próximo token permaneça igual após dezenas de camadas.

A aplicação mais defensável é escolher tamanhos para entradas já disponíveis, testando cada variante contra o lote único na camada de destino. Se o agrupamento perder, voltar ao lote único. O ganho de uma projeção não se converte automaticamente em ganho igual da resposta completa. A mudança de lote pode afetar o cache, os tempos de fila, outras operações e a precisão.

## 9. Aprendizado persistente e telemetria

**Implementação.** O [laboratório de telemetria](gestor/laboratorio_telemetria.py) importa a grade, mantém um histórico por bancada e treina cinco redes pequenas com 12 unidades ocultas cada, em escala logarítmica. Os atributos distinguem núcleos físicos, IDs disponíveis, SMT, excesso de threads, fixação, espera e tamanhos das duas fases. Os registros incluem eventos em milissegundos, CPU, memória residente e disponível, leitura atribuída ao processo e, conforme o sistema, trocas de contexto ou pressão e faltas maiores. O aprendizado não usa texto de entrada, texto de saída, tokens, endereços ou credenciais. O programa ignora campos fora da lista permitida. A topologia considerada é específica destes PCs.

**Validação.** A primeira rodada forneceu o treino. A segunda, em ordem inversa, ficou separada para medir o resultado. As três consultas de cada configuração foram resumidas pela mediana, reunindo configurações idênticas. Uma estação dispõe de muito poucos exemplos independentes para justificar uma rede mais complexa. Os dados de validação pertencem às mesmas configurações em outro momento. Isto mede repetibilidade, sem demonstrar generalização para outros modelos ou CPUs.

| Máquina e objetivo | Melhor na validação | Escolha pelo histórico | Regressão regularizada | Rede de cinco membros |
|---|---:|---:|---:|---:|
| Intel, tokens/s completos | 34,38 | 33,77 | 33,77 | 33,77 |
| Intel, primeira saída em ms | 173,03 | 221,25 | 180,37 | 180,37 |
| Intel, geração em tokens/s | 52,76 | 50,29 | 52,76 | 51,52 |
| Ryzen, tokens/s completos | 24,94 | 23,35 | 24,18 | 24,09 |
| Ryzen, primeira saída em ms | 334,25 | 392,63 | 334,25 | 366,81 |
| Ryzen, geração em tokens/s | 54,09 | 47,01 | 51,13 | 52,56 |

A tabela mostra quanto **realmente entregou** a configuração que cada método escolheu. Para prever os valores de taxa completa de todas as configurações, o erro percentual absoluto médio do histórico, da regressão e da rede foi 5,18%, 8,10% e 7,02% no Intel. No Ryzen foi 5,12%, 9,54% e 8,40%. O histórico teve o menor erro médio. A rede escolheu uma boa configuração para geração no Ryzen, mas errou mais na média das configurações. Esses dois critérios medem coisas distintas.

**Comparação com a busca da 0.6.** Também reproduzimos as funções de [regressão bayesiana](gestor/busca.go) e da [rede original](gestor/aprendizado.go) em memória, sobre resultados já observados. Começamos sempre com uma thread por núcleo físico. Para cada orçamento de 6, 12 ou 18 medições, 200 permutações modificaram a ordem e o desempate dos candidatos. O programa escolheu a melhor configuração já vista na primeira rodada e recebeu a nota da segunda. As 200 permutações não são 200 novas inferências e as políticas determinísticas podem repetir a mesma seleção.

| Estratégia com orçamento de 12 | Intel, tokens/s completos | Ryzen, tokens/s completos |
|---|---:|---:|
| Referência fixa pelos núcleos físicos | 33,77 | 24,36 |
| Sorteio com a mesma primeira configuração | 33,77 | 23,88 |
| Bayesiana | 33,77 | 23,35 |
| Híbrida da 0.6 | 33,77 | 23,35 |
| Rede original forçada, com exploração | 33,77 | 22,79 |

Com seis tentativas, a busca híbrida manteve 24,36 no Ryzen. Com 18, continuou em 23,35. Gastar mais tentativas pode acabar selecionando uma medição excepcional da primeira rodada. **Recomendação** — começar com a referência física, repetir as duas melhores opções em ordem invertida e só promover uma mudança que sobreviva à repetição. Convém guardar contexto de temperatura e carga separadamente e descartar comparações que misturam regimes térmicos. Nesta versão, o modelo neural não toma decisões no painel nem altera os pesos do Qwen.

### Prever separadamente a entrada e a geração

Uma segunda bateria testou seis configurações no Intel e sete no Ryzen. Apenas uma das seis e três das sete, respectivamente, tinham exatamente a mesma combinação de flags e afinidade da grade. A rede treinada na taxa completa de consultas curtas ignorava o tamanho da pergunta. Mantivemos os pesos treinados e mudamos a maneira de combinar as previsões. O novo estimador usa a previsão do tempo até o primeiro token, multiplicada pela razão entre o comprimento atual e o de referência, e soma o tempo dos demais tokens com a previsão da taxa de geração. Não foi preciso treinar o Qwen.

| Erro absoluto percentual médio da duração | Taxa completa extrapolada | Previsão por fase |
|---|---:|---:|
| Intel, 41 de entrada e 16 de saída | 7,12% | 6,05% |
| Intel, 256 de entrada e 24 de saída | 49,76% | 2,88% |
| Ryzen, 41 de entrada e 16 de saída | 6,76% | 7,02% |
| Ryzen, 256 de entrada e 24 de saída | 62,71% | 11,93% |

A fórmula foi proposta após observar o erro do Intel em entradas longas. O controle do Ryzen foi obtido depois e também melhorou nas entradas longas. No Intel, a política de taxa única escolheria 7 / 6 para a entrada longa. A combinação por fase escolheu 6 / 6, medidos em 1.553 ms, perto dos 1.546 ms da melhor opção observada. No Ryzen as duas escolheram 4 / 4. A correção melhorou a estimativa do tempo de espera. Não acelerou diretamente as multiplicações do modelo.

A aproximação supõe entrada sem prefixo reaproveitado, conhece o comprimento de saída e trata como proporcional a parte fixa da primeira emissão. Em conversas reais o fim pode chegar antes, o cache reduz a entrada efetiva e a fila acrescenta espera. Ainda faltam contextos maiores, outras famílias de processadores e outras quantizações.

### Como reavaliar o histórico local

Na pasta oficial do Trio IA, com Python e NumPy instalados, os comandos abaixo reabrem o histórico da bancada, repetem o treinamento determinístico e atualizam os resultados locais. A rotina não baixa modelos nem inicia servidores. Os arquivos privados não são necessários para abrir o painel.

```powershell
$pasta = Join-Path $HOME 'TrioIA\Laboratorio\b13801-Qwen05-41x16-20261229'
$lote = 'Qwen2.5-0.5B-Q4_K_M-b13801-41x16-20261229'
python -B gestor/laboratorio_telemetria.py --pasta $pasta --lote $lote --host W --fisicos 6 --metrica tps
python -B gestor/laboratorio_telemetria.py --pasta $pasta --lote $lote --host L --fisicos 4 --metrica g
python -B gestor/laboratorio_telemetria.py --pasta $pasta --lote $lote --host W --fisicos 6 --estimar 256 24
python -B tests/test_telemetria.py
```

A reimportação da grade não duplicou as 612 amostras. As previsões após leitura dos oito arquivos de parâmetros foram conferidas. Os [sete testes](tests/test_telemetria.py) cobrem filtragem, dados inválidos, persistência, conflito de versões independência da validação, ordenação por tempo e agrupamento. Para integrar outro lote, usar uma pasta separada, um escritor por vez e ajustar o mapeamento de topologia se os irmãos SMT tiverem outra numeração.

## 10. Decisão de engenharia e limites

| Situação | Recomendação para este par | O que faria mudar de decisão |
|---|---|---|
| Uma pergunta e 0,5B | CPU do Windows, começar com seis threads para cada fase, cache F16 e módulo Haswell | Um novo modelo ou uma medição de qualidade e duração que justifique outra configuração |
| Várias perguntas e modelo que cabe nos dois | Uma réplica por PC, fila dinâmica e medição de espera. Começar testando 8 + 8 e 10 + 6 | Acompanhamento de p95, fila pendente e temperatura indicar outra divisão |
| Documentos repetidos | Prefixo estável, cache dimensionado para o conjunto de documentos | Taxa baixa de reaproveitamento ou memória insuficiente |
| Modelo grande com capacidade limitada | Dividir etapas por bytes dos pesos e preservar espaço para contexto, temporários e serviços | Medição de memória real durante o pior contexto de uso |
| Uma cópia dividida, múltiplos usuários | Continuar a pesquisa de estágios e microlotes | Superar consistentemente o lote nativo com os mesmos critérios de acerto |
| Escolher configurações | Referência física, previsão por fase, repetir as duas melhores opções e guardar o histórico local | Uma política nova vencer em cargas e máquinas que não formaram a base de treino |

### O que ficou sem demonstração

- Dois computadores idênticos, Linux instalado diretamente no Intel, Windows nativo no Ryzen, rede Gigabit, vinte PCs, GPU dedicada e nuvem real. Não há suporte experimental para extrapolar linearmente estes tempos.
- Um 32B Q4, 30B Q4 ou 100B que não caiba fisicamente nas máquinas isoladas. O 32B e o MoE medidos são IQ2_XXS. Quantidade de parâmetros e precisão dos pesos precisam ser lidas juntas.
- Roteamento de especialistas entre máquinas a cada token. O 30B executou a arquitetura MoE através da distribuição de camadas do motor. Não construímos outro roteador de especialistas.
- Efeito isolado de reconfigurar canais de RAM, cache L3, prefetch de hardware, páginas grandes, BIOS, kernel, overclock ou energia por token. Não fizemos mudanças físicas ou permanentes no sistema. A carga explícita de pesos e os lotes são alternativas de software testadas.
- Transferência do cache KV de uma consulta em andamento para outro computador, tolerância a perda de participante sob esta carga, qualidade de respostas extensas com julgamento humano, implantação de serviço público ou previsão de temperatura com sensores calibrados. A fila dinâmica decide onde começar a próxima tarefa. Não migra as que já começaram.
- Resultados com intervalos de confiança estreitos. Há muitas execuções curtas, mas só duas entradas longas por comparação grande. Elas usam os mesmos modelos, máquinas e rede. Os percentuais são descritivos. Não são garantias para outra sessão.
- Integração das novas políticas no executável. As mudanças duráveis desta etapa estão no laboratório de pesquisa, nos testes e na documentação. O painel distribuído e o pacote Linux continuam na 0.6. O modelo de regressão aprende a prever custos de execução. Não houve treinamento dos pesos do Qwen.

**Próxima validação de maior valor.** Repetir as mesmas perguntas de 128 tokens com temperatura estável e com quatro núcleos físicos disponíveis no Ryzen, alternando a ordem dos dois modos em dias diferentes. Registrar consumo na tomada se houver medidor. Depois, repetir somente mudando a rede. Para isolar o efeito de uma máquina igual, acrescentar um segundo exemplar de uma das configurações, mantendo o outro como controle. Em qualquer escala, contabilizar a carga inicial, os tokens corretos, o p95 e as interrupções.

### Modelos preservados e rastreabilidade

No Windows, o perfil do usuário contém o 0,5B em `TrioIA\Modelos`. No Linux, a pasta `~/TrioIA/Modelos` do usuário do laboratório contém os quatro arquivos. O tamanho e o SHA-256 foram verificados. A pasta do repositório não contém os arquivos de pesos. Os links indicam as revisões usadas.

| GGUF | Bytes | SHA-256 |
|---|---:|---|
| [qwen2.5-0.5b-instruct-q4_k_m.gguf](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | 491.400.032 | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` |
| [Qwen2.5-14B-Instruct-Q4_K_M.gguf](https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF/tree/05244aa5d871c661c80082a15d3bce44714d068d) | 8.988.110.976 | `e47ad95dad6ff848b431053b375adb5d39321290ea2c638682577dafca87c008` |
| [Qwen2.5-32B-Instruct-IQ2_XXS.gguf](https://huggingface.co/bartowski/Qwen2.5-32B-Instruct-GGUF/tree/2116cbb385b8ce3a4d28cf3bf1cd2039a55821a6) | 9.028.250.496 | `48f89b4e11bb844ac98062d32bbde6dec6cc4b7aca06afdcf22b807c6c0de4dd` |
| [Qwen_Qwen3-30B-A3B-IQ2_XXS.gguf](https://huggingface.co/bartowski/Qwen_Qwen3-30B-A3B-GGUF/tree/46f17e079cba70b04390bef39b57d2783e9fd015) | 8.146.266.784 | `b78f1e4bf6ce761ec692c263f1d978851e5c7588794d3d2724f8c74704432109` |

O diretório privado `TrioIA\Laboratorio\b13801-Qwen05-41x16-20261229` no perfil do Windows guarda a grade em `historico.json`, oito conjuntos de parâmetros e o resumo numérico `campanha.json`. Este último reúne as medições por caminho, com agregados das filas, sem prompts, respostas, tokens de conteúdo ou informações de acesso. Esses dados não foram publicados.

O [laboratório FFN](gestor/laboratorio_ffn.py) e o [protótipo de estágios](gestor/pipeline_qwen.py) já existentes foram usados com instrumentação de pesquisa temporária. As sondas criadas para esta campanha e a distribuição WSL temporária não são uma nova instalação. Os 59 testes do gestor e os sete testes Python do novo laboratório passaram. Essa validação funcional não substitui os ensaios de desempenho e qualidade.
