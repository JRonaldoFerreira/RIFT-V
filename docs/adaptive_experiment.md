# Adaptive RegisterFI — fluxo experimental recomendado

O arquivo principal é [`configs/adaptive_experiment.yaml`](../configs/adaptive_experiment.yaml). Ele reutiliza a SFI convencional existente, compara indivíduos e combinações no firmware atual e valida perfis congelados em imagens independentes. As perguntas são: as combinações superam o melhor indivíduo avaliado, o efeito permanece independente e qual o compromisso entre ASR, preservação e disponibilidade?

## Execução no CMD do Windows

Execute na raiz do checkout. O Python precisa das dependências do projeto, PlatformIO e Matplotlib. Instalação inicial, se necessária: `python -m pip install -e ".[firmware,report]"`. O MNIST oficial deve estar em `%USERPROFILE%\.keras\datasets\mnist.npz`; se estiver em outro local, configure `balanced_dataset.input_npz` no mesmo YAML. Não há download automático.

```bat
cd /d C:\Downloads\tinymlfi\framework_jose
set "PATH=%PATH%;C:\Users\ronal\.platformio\penv\Scripts"
python -m riftv.cli configs\adaptive_experiment.yaml --step prepare --step build --step flash
python -m riftv.cli configs\adaptive_experiment.yaml --step adaptive-run
```

O primeiro comando experimental audita os artefatos SFI, reserva as imagens independentes, prepara os headers, compila e grava. O segundo negocia o firmware, verifica os dois caminhos de injeção, avalia um par distribuído, executa uma pequena SFI temporal complementar, busca, congela, valida e gera o relatório. Não é necessária uma nova SFI integral. A preparação mantém a resolução original de um slot no pool; a sondagem temporal usa o mesmo binário adaptativo.

Para retomar uma interrupção, repita **o mesmo comando `adaptive-run`**, com o mesmo YAML, código, binário e datasets. O caminho padrão novo é `runs\adaptive_methodology_7_to_1`; as campanhas anteriores não são sobrescritas. O cache recupera avaliações concluídas; tentativas interrompidas continuam contabilizadas. Depois que a validação começa, a busca não pode voltar a otimizar. Cada nova sessão verifica novamente comunicação, identidade e os diagnósticos, inclusive a sondagem temporal. O serial é fechado mesmo em caso de erro.

O único comando adicional de manutenção regenera os produtos finais sem abrir a serial:

```bat
python -m riftv.cli configs\adaptive_experiment.yaml --step adaptive-report
```

Se usar `--run-dir`, ele indica a raiz do experimento, não sua subpasta `audit`. Os comandos antigos continuam disponíveis para compatibilidade com os respectivos YAMLs históricos; não fazem parte do fluxo recomendado.

Campanhas anteriores devem ser retomadas com sua versão original do Git. As mudanças de metodologia e código invalidam a identidade dos checkpoints antigos; o fluxo novo exige outro diretório e novas imagens independentes.

## Parâmetros e domínio padrão

Edite `adaptive.source_class`, `adaptive.target_class` e `adaptive.max_group_evaluations` no YAML. Os caminhos de saída e validação expandem `{source}` e `{target}` automaticamente. Para repetir um experimento após alterar decisões, orçamento ou código, escolha **novos caminhos de saída e de validação**, sem substituir os dados já examinados.

O padrão é 7 → 1, LeNet-5 INT8/MNIST, ESP32-C6/COM3, 400 imagens de desenvolvimento (40 por classe), pool estratificado de 25 indivíduos, busca `diverse` da V3 e referência aleatória com seed 1337. Cada estratégia pode pedir 90 configurações, incluindo os mesmos indivíduos. O cache físico é compartilhado; cache hits também gastam o orçamento lógico. A busca para pelo orçamento, não ao encontrar um resultado favorável. Os critérios de aplicação completa e recuperação foram mantidos.

`pool_policy: stratified` mantém o líder exploratório da SFI como referência candidata, reserva representantes de cada comportamento observado e de operadores ainda ausentes, até o limite do pool, e preenche o restante por contextos de operador/registrador/comportamento. Os comportamentos são ASR zero ou positiva e preservação alta (≥ 0,8) ou baixa. Isso impede que um estrato raro desapareça apenas por sua posição no sorteio. O ranking histórico não substitui nenhuma medição atual. `audit/sfi_source_manifest.json` documenta os estratos disponíveis e selecionados, quartis dos bits, coordenadas e exclusões. Cobertura parcial não autoriza generalizações a registradores não incluídos.

`combination_domain: mixed` e `same_operator_and_slot: false` definem a união de dois domínios já suportados pelo firmware: grupos de até quatro membros no mesmo operador/slot e pares transientes em operadores distintos. A restrição a pares permanece obrigatória para falhas interoperadores; nenhum grupo cruzado com três/quatro membros nem eventos em slots diferentes do mesmo operador é habilitado. Registradores estruturais continuam excluídos. O firmware precisa anunciar `inter_operator_pairs: 1` e `injection_state_version: 2`.

A cota inicial de pares da Diverse alterna os dois domínios. Propostas independentes por domínio preservam pares com componentes individuais fracos. As cotas de triplas/quádruplas e o preenchimento de orçamento continuam existentes. A referência aleatória amostra uniformemente a união; as contagens finais por domínio podem diferir e são reportadas. Comparar domínios não equivale a controlar o instante físico de interrupção entre operadores.

A SFI original e o pool de busca mantêm **um slot por operador**. A SFI temporal complementar compara as coordenadas originais com três slots em até três configurações representativas, usando quatro imagens golden-correct da origem e quatro controles. São até **96 inferências**, uma observação por imagem/coordenada; nenhuma modifica o pool ou escolhe perfis. `temporal_observations.jsonl`, `temporal_summary.csv` e `temporal_plan.json` ficam no diretório da sessão diagnóstica. Cada coordenada conserva `slot` e `slots`; 0/1 e 0/3 são instantes nominais diferentes. O centro 1/3 tem a mesma fração nominal que 0/1, mas permanece uma observação separada. Atrasos podem coincidir por arredondamento, limites do timer ou jitter. Não há alegação de resolução física de três instantes nem de ótimo temporal.

A busca usa ASR e preservação separadamente, com limites de disponibilidade/aplicação para orientar a exploração. A referência global de indivíduo e os representantes por cardinalidade usam a **maior ASR completa medida**, com preservação como desempate; o filtro de viabilidade não rebaixa a referência global.

`output_vector: true` exporta o tensor INT8 e sua quantização após Invoke, fora da ISR. `output_summary.csv` mostra distâncias, variação do maior valor da saída, margens e mudanças sem troca de classe nas duas fases. O maior valor só é probabilidade/confiança probabilística quando essa é a semântica da saída do modelo; não é aplicada outra softmax. A alteração do vetor de saída não prova alteração de ativações internas e não conta como sucesso direcionado. A ASR integral continua principal. O custo de captura/UART fica em `audit/output_overhead.json`.

Continuam desativados: comparação simultânea com Beam antigo, ablação de pool e referência exaustiva. Se habilitada no mesmo YAML com `exhaustive.domain: reduced_pool` e um `pool_size` explícito, **todas** as estratégias usam o mesmo domínio reduzido; o preflight só aceita a referência se couber integralmente em `exhaustive.max_group_evaluations`. Fora desse domínio não existe alegação de ótimo global.

## Auditoria e diagnóstico automáticos

A campanha `runs/registerfi_sfi_balanced_com3_search_validation_v2` fornece apenas propostas retrospectivas. O importador verifica hashes de modelo, dataset, firmware, configuração, CSV bruto/classificado, falhas selecionadas, população, golden e duplicatas. Os resultados da SFI não são reutilizados como ASR de validação do firmware atual.

O diagnóstico usa até três indivíduos representativos, uma imagem golden-correct da origem e um controle de desenvolvimento. Faz três repetições alternadas por imagem em cada caminho, estático individual e dinâmico: **36 inferências**. Acrescenta um par em operadores distintos nas mesmas imagens/repetições: **6 inferências**, exigindo bitmap completo. O total é **42 inferências com falha por sessão**, além das 96 temporais. Ao final, limpa o grupo e repete o golden de desenvolvimento, comparando classes e vetores para detectar estado residual.

Os dois caminhos usam o mesmo cálculo nominal de atraso, perfis, timer, duração transiente, arena e inicialização por inferência. A fronteira de escalonamento antes da alocação agora coincide com run_job convencional. A fila local do operador é limpa em begin/end/clear, inclusive se Invoke terminar sem after_op. O bitmap acumula membros entre operadores, permanece disponível após end para leitura e é zerado no próximo begin/clear.

`injection_equivalence.csv` e `repeatability_report.csv` separam identidade do build, atraso nominal, disponibilidade, aplicação e variabilidade dentro de cada caminho; vetores também são comparados. Predições variáveis dentro de um caminho ficam explícitas e não são rotuladas como bug. Discordância estável entre caminhos interrompe a seleção para investigação; essa amostra não prova se a causa é viés temporal ou implementação. Falha de identidade, aplicação incompleta, atraso nominal divergente ou golden residual também bloqueia o fluxo. `gate.json` guarda o motivo.

O diagnóstico usa o caminho estático individual no **mesmo binário adaptativo**; não reproduz o layout, otimização ou estado térmico do binário histórico. A divergência histórica de ASR não é atribuída a uma causa sem nova evidência física. Nenhuma imagem de validação participa dos diagnósticos, do golden de desenvolvimento ou da recuperação nessa fase. Ajustar a metodologia após examinar validação exige outro conjunto independente.

## Independência e congelamento

A preparação exclui IDs originais e hashes de pixels de todas as imagens de desenvolvimento, de datasets locais `models/*validation*.npz` e de caminhos adicionais em `adaptive.validation.previously_examined_npz`. Reserva, com seed fixa, 100 imagens da origem e 100 controles estratificados entre as demais classes. Dados históricos são apenas lidos. O novo NPZ e seu manifesto não são sobrescritos. Datasets examinados fora desse inventário devem ser declarados; a ferramenta não conhece exposições externas não registradas.

O firmware contém desenvolvimento e validação no mesmo binário, com intervalos separados de IDs. O golden independente só é executado após gravar `best_group.json`, `selection_frozen.json` e o bloqueio durável `evaluation_started.json`. O indivíduo global, o melhor grupo completo de cada cardinalidade por método e todos os seus componentes são congelados antes da validação. Grupos idênticos são medidos uma vez por fase. Nenhuma escolha de perfil usa ASR independente.

Antes da primeira inferência independente, um arquivo `.usage.json` junto ao novo NPZ vincula sua exposição ao experimento e à seleção congelada. A retomada mantém esse vínculo; outro diretório ou seleção exige novas imagens. Uma campanha iniciada também bloqueia nova preparação sobre seus artefatos. A geração do relatório verifica os locks, a identidade golden e as contagens recalculadas dos registros comprometidos.

## Produtos finais

```text
runs/adaptive_methodology_7_to_1/
  scientific_report.md
  summary.csv
  individual_vs_combination.csv
  independent_validation.csv
  domain_comparison.csv
  output_summary.csv
  experiment_manifest.json
  asr_by_flips.svg
  preservation_by_flips.svg
  search_vs_validation.svg
  asr_vs_preservation.svg
  cost_by_strategy.svg
  audit/
    config.yaml, manifest.json, experiment_plan.json
    sfi_source_manifest.json, sfi_ranking.*
    dataset_split.json, search_domain.json
    observations.jsonl, protocol.jsonl, checkpoint.json
    best_group.json, selection_frozen.json, evaluation_started.json
    validation_report.json, validation_evaluation_cache.json
    paired_statistics.json, workflow_state.json
    diagnostics/session_*/
```

O relatório principal mostra ASR integral, preservação, disponibilidade, aplicação completa, ganhos global/local, cobertura e custo. `summary.csv` diferencia grupos com exatamente k falhas da melhor configuração encontrada com até k falhas, escolhida na busca. `domain_comparison.csv` compara separadamente os melhores pares intraoperador/interoperador de cada método e inclui contagens de pares avaliados/válidos. Todos são congelados juntos antes da validação, incluindo seus componentes. `independent_validation.csv` inclui os componentes congelados para conferir os ganhos locais. Resultados incompletos permanecem explícitos e não viram sucesso ou evidência de superioridade.

ASR e preservação contam somente imagens golden-correct, mantendo crashes, timeouts e aplicação incompleta no denominador. ASR mede origem → alvo; preservação mede acertos nos controles. Disponibilidade é resposta válida / despachos; aplicação completa é bitmap completo / despachos. Ganho global compara com o indivíduo congelado de maior ASR na busca; ganho local compara com a maior ASR dos componentes da combinação na mesma fase.

O relatório responde explicitamente às cinco perguntas solicitadas, inclusive quando todos os ganhos são negativos ou nulos. Só descreve ganho como estatisticamente sustentado quando a comparação pareada independente tem pelo menos 10 imagens, McNemar exato bilateral com correção de Holm a 5% e diferença positiva. A família inclui comparações únicas contra o indivíduo global e contra todos os componentes; superioridade local sustentada exige superar todos os componentes. Resultados da busca são descritivos após seleção. Isso não prova sinergia causal ou generalização para outros dispositivos.

Os cinco gráficos são SVGs estáticos produzidos com Matplotlib. O manifesto identifica backend serial ou cliente simulado, firmware, modelo, datasets, código host, SFI, seleção congelada, cobertura e hashes dos registros brutos. O relatório pode ser regenerado apenas das evidências persistidas.

## Custo e limites

Com 25 candidatos e cardinalidades 2–4 alcançáveis, os dois orçamentos de 90 dão 180 avaliações lógicas, com no máximo 155 grupos físicos de desenvolvimento devido aos 25 indivíduos compartilhados: **62.000 inferências com falha** em 400 imagens. Há 300 pares na união; triplas e quádruplas dependem da composição estratificada e são contadas no preflight. Até oito combinações distintas selecionadas (dois tipos de pares, uma tripla e uma quádrupla por método) e seus componentes mais a referência global dão um limite conservador de 31 perfis únicos de validação: **6.200 inferências com falha** em 200 imagens. Adicionando 42 diagnósticas, 96 temporais e 1.000 golden (dois passes de desenvolvimento, um independente), o teto nominal é **69.338 inferências** na primeira sessão. A busca mantém seu orçamento anterior; o acréscimo é diagnóstico e de perfis de validação.

Sobreposição entre estratégias e componentes pode reduzir esse custo. Recuperações, warmups, novas sessões e avaliações interrompidas o aumentam; não há previsão confiável de duração física sem medição no dispositivo. O plano real fica em `audit/experiment_plan.json` antes de gravar. O relatório contabiliza todos os despachos registrados; custo físico por estratégia depende da ordem e do cache compartilhado.

O preflight offline desta revisão, sem serial, selecionou 25 dos 422 candidatos elegíveis da SFI histórica: cinco operadores, cinco registradores, 17 dos 25 contextos operador/registrador disponíveis e os quatro comportamentos observados. São 2 candidatos directed/disruptive, 1 directed/preserved, 12 zero_asr/disruptive e 10 zero_asr/preserved. O domínio tem 25 indivíduos, 59 pares intraoperador, 241 pares interoperador, 84 triplas e 76 quádruplas: 485 configurações. Essas contagens descrevem propostas retrospectivas, não resultados de injeção no firmware novo. Evidências: `validation/methodology_final_offline/`.

Nenhum resultado físico é inferido dos testes. A consistência temporal no ESP32-C6, a linkedição final e a execução independente real precisam ser verificadas com os comandos acima. Não foi iniciada SFI, gravação ou campanha longa durante esta alteração. A SFI temporal complementar será executada automaticamente quando o usuário iniciar adaptive-run. Campanhas e checkpoints antigos permanecem preservados; a modificação já existente em firmware/src/mnist_subset.h não faz parte desta entrega. O commit `3e47b801` recupera a interface V3 anterior e seus seis YAMLs; documentos detalhados anteriores estão em `docs/history/`.

## Verificações e arquivos desta revisão

A suíte completa teve **363 testes aprovados e 11 ignorados** (`validation/methodology_tests.xml`): cinco dependem de supervisor físico e seis de arquivos de modelo ausentes usados por testes antigos. Após o ajuste final de reserva dos comportamentos raros no pool, os **61 testes afetados passaram**, incluindo fluxo completo simulado, retomada, congelamento, vetores, sondagem temporal, variabilidade, segurança e hooks nativos (`validation/methodology_final_regression.xml`). Cinco unidades C++ foram compiladas para RISC-V, nos modos adaptativo e convencional, sem erros e sem linkedição/gravação (`validation/methodology_firmware/v3_firmware_objects.json`).

Arquivos de implementação/configuração/documentação alterados:

- `configs/adaptive_experiment.yaml`, `README.md`, `docs/adaptive_experiment.md`.
- `firmware/src/main_unified.cpp`, `firmware/src/register_fi.cc`.
- `riftv/config.py`, `riftv/adaptive_campaign.py`, `riftv/adaptive_comparison.py`, `riftv/adaptive_diagnostics.py`, `riftv/adaptive_protocol.py`, `riftv/adaptive_search.py`, `riftv/adaptive_sfi.py`, `riftv/adaptive_workflow.py`, `riftv/output_metrics.py`, `riftv/scientific_report.py`.
- `scripts/check_adaptive_v3_firmware.py` (opção de saída separada para preservar evidências anteriores).
- `tests/test_adaptive_methodology.py` (novo), `tests/test_adaptive_workflow.py`, `tests/test_registerfi_v3_native.py`.

As evidências novas ficam em `validation/methodology*`; nenhum YAML operacional adicional foi criado.
