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

O primeiro comando experimental audita os artefatos SFI, propõe os novos candidatos temporais, reserva as imagens independentes, prepara os headers, compila e grava. O segundo negocia o firmware, verifica os dois caminhos de injeção, avalia um par distribuído, mede todos os indivíduos (originais e novos slots), busca combinações, congela, valida e gera o relatório. Não é necessária uma nova SFI convencional integral: a avaliação temporal complementar acontece dentro da busca e do mesmo binário adaptativo.

Para retomar uma interrupção, repita **o mesmo comando `adaptive-run`**, com o mesmo YAML, código, binário e datasets. O caminho padrão novo é `runs\adaptive_guided_temporal_7_to_1`, com validação em `models/mnist_guided_temporal_validation_7_to_1.npz`; as campanhas anteriores não são sobrescritas. O cache recupera avaliações concluídas; tentativas interrompidas continuam contabilizadas. Depois que a validação começa, a busca não pode voltar a otimizar. Cada nova sessão verifica novamente comunicação, identidade e os diagnósticos. O serial é fechado mesmo em caso de erro.

O único comando adicional de manutenção regenera os produtos finais sem abrir a serial:

```bat
python -m riftv.cli configs\adaptive_experiment.yaml --step adaptive-report
```

Se usar `--run-dir`, ele indica a raiz do experimento, não sua subpasta `audit`. Os comandos antigos continuam disponíveis para compatibilidade com os respectivos YAMLs históricos; não fazem parte do fluxo recomendado.

Campanhas anteriores devem ser retomadas com sua versão original do Git. As mudanças de metodologia e código invalidam a identidade dos checkpoints antigos; o fluxo novo exige outro diretório e novas imagens independentes.

Uma atualização do diagnóstico pode reiniciar uma sessão que falhou nessa etapa antes de qualquer avaliação de busca. Isso exige configuração, firmware, datasets e referências golden idênticos, todos os diagnósticos anteriores reprovados e ausência de checkpoints, candidatos ou observações de busca. O manifesto anterior fica em `audit/diagnostics/pre_search_manifest_*.json`; a nova sessão recebe a identidade do código atual e refaz o diagnóstico.

No diagnóstico, crashes confirmados e timeouts com recuperação verificada são observações indisponíveis. Eles ficam registrados, sem virar predições ou divergências de atraso. A comparação exige ao menos um par concluído nos dois caminhos para cada imagem de origem/controle; o par distribuído também precisa de observações concluídas para essas imagens. Respostas concluídas com injeção parcial, ACK ausente, identidade divergente ou diferenças estáveis entre caminhos continuam interrompendo a busca. `gate.json` separa `completed_trials` e `unavailable_trials`.

## Parâmetros e domínio padrão

Edite `adaptive.source_class`, `adaptive.target_class` e `adaptive.max_group_evaluations` no YAML. Os caminhos de saída e validação expandem `{source}` e `{target}` automaticamente. Para repetir um experimento após alterar decisões, orçamento ou código, escolha **novos caminhos de saída e de validação**, sem substituir os dados já examinados.

O padrão é 7 → 1, LeNet-5 INT8/MNIST, ESP32-C6/COM3, 400 imagens de desenvolvimento (40 por classe), 25 sementes estratificadas da SFI mais até 24 novos indivíduos temporais, busca `diverse` da V3 e referência aleatória com seed 1337. Cada estratégia pode pedir 90 configurações, incluindo todos os indivíduos. O cache físico é compartilhado; cache hits também gastam o orçamento lógico. A busca para pelo orçamento, não ao encontrar um resultado favorável. Os critérios de aplicação completa e recuperação foram mantidos.

`pool_policy: stratified` aplica a estratificação às vagas de exploration, depois de reservar o prefixo do ranking para exploitation. Entre os candidatos restantes, mantém a primeira referência, reserva representantes de comportamentos observados e operadores ainda ausentes, até o limite da cota, e preenche por contextos de operador/registrador/comportamento. Os comportamentos continuam sendo ASR zero ou positiva e preservação alta (≥ 0,8) ou baixa. A cota pode impedir a cobertura de todos os estratos. O ranking histórico não substitui nenhuma medição atual. `audit/sfi_source_manifest.json` documenta os estratos disponíveis e selecionados, quartis dos bits, coordenadas e exclusões. Cobertura parcial não autoriza generalizações a registradores não incluídos.

### Cotas das sementes iniciais

`exploration_fraction` tem a mesma semântica nas duas políticas: fração solicitada de sementes iniciais para exploration, antes de qualquer expansão temporal. Aceita números finitos em `[0, 1]`; booleanos, texto, NaN e infinito são rejeitados. Não há novo parâmetro YAML. Com `N = candidate_pool_size`, a regra preservada do `legacy` é `exploration = math.ceil(N * exploration_fraction)` (produto numérico do Python, arredondado para cima) e `exploitation = N - exploration`. A soma solicitada é sempre N.

| N | Fração configurada | Exploration solicitada | Exploitation solicitada |
|---|---|---|---|
| 25 | 0.0 | 0 | 25 |
| 25 | 0.25 | 7 | 18 |
| 25 | 0.40 | 10 | 15 |
| 25 | 0.50 | 13 | 12 |
| 25 | 0.75 | 19 | 6 |
| 25 | 1.0 | 25 | 0 |

Por exemplo, `candidate_pool_size: 25`, `pool_policy: stratified` e `exploration_fraction: 0.40` solicitam 10 sementes de exploration e 15 de exploitation. A configuração principal explicita o valor padrão `0.25`; o exemplo `registerfi_adaptive.yaml` explicita a mesma regra em `legacy`, com 12 sementes.

Exploitation é o prefixo solicitado do ranking SFI existente. Em `legacy`, exploration mantém a escolha por contextos operador/registrador, o preenchimento histórico e, em datasets balanceados, a reserva de pares compatíveis. Em `stratified`, exploration usa `diverse_seed_rows()` apenas nos candidatos fora desse prefixo; a definição de estratos e o sorteio com `adaptive.seed` são preservados. Fração zero não chama uma seleção de uma semente implícita; fração um deixa o prefixo de exploitation vazio. Uma coordenada selecionada pela metodologia de exploration mantém essa categoria mesmo que também seja a primeira do ranking disponível. A mesma entrada, configuração e semente reproduzem a seleção; `legacy` já é determinístico sem depender da semente.

Quando faltam candidatos elegíveis, o pool fica menor, sem reposição nem duplicatas. Mantém-se a prioridade do prefixo de exploitation existente, sem recalcular as cotas sobre o tamanho reduzido. Por exemplo, solicitar 25 com fração `0.40` e dispor de 18 candidatos resulta em 15 de exploitation e 3 de exploration. A escassez é registrada em `deviations`; um pool vazio continua bloqueando a busca. Um pool reduzido não vazio mantém o tratamento histórico de disponibilidade, sujeito às validações posteriores de domínio e orçamento.

Há um conflito preexistente no `legacy` balanceado: o fallback que garante um par compatível pode substituir membros do prefixo de exploitation, inclusive com fração zero. Essa reserva foi mantida para preservar a metodologia; o manifesto agora registra as categorias realmente retidas, `quotas_met: false` e o motivo `legacy_balanced_compatible_pair_reservation`. Evita-se repetir uma coordenada do par no prefixo preservado. A reserva pode, portanto, impedir o cumprimento exato das cotas; ela não existe em `stratified`. Nenhuma estratégia de geração de combinações foi alterada.

O objeto `selection` do manifesto mantém os campos anteriores e acrescenta:

- `requested_pool_size` e `effective_pool_size`;
- `exploration_fraction` configurada e `effective_exploration_fraction` observada (null se o pool estiver vazio);
- `requested_exploration_seeds` e `requested_exploitation_seeds`, junto das contagens reais `exploration_seeds` e `exploitation_seeds`;
- `pool_policy`, `seed`, `rounding_rule`, `quotas_met`, `deviations` e `selected_seeds` (coordenada e categoria de cada semente).

`selected_faults`, `counts.candidate_selected` e `retained_seeds` continuam representando o mesmo pool efetivamente selecionado. `deviations` explica o arredondamento inteiro, a escassez de candidatos e a eventual substituição pela reserva de pares. Cumprir as cotas não implica que a fração observada seja idêntica à configurada: 7/25 = 0.28 é o resultado correto para `0.25` após arredondamento.

A inconsistência anterior ocorria em `import_sfi()`: depois de calcular as cotas com `ceil`, o ramo `stratified` descartava a seleção e chamava `diverse_seed_rows()` para o pool inteiro. O manifesto classificava uma única semente como exploitation (`int(bool(selected))`) e todas as demais como exploration, independentemente da configuração. Assim, um pool de 25 era registrado como 1 + 24. A validação também excluía o extremo `1.0`. Os manifestos e resultados históricos permanecem preservados; novas seleções podem mudar a composição do pool e exigem uma nova execução para novas conclusões experimentais.

Essa distribuição foi conferida nos quatro manifestos de `runs/adaptive_guided_temporal_{1_to_8,5_to_1,7_to_1,7_to_9}/audit/`: todos registram `0.25`, 1 exploitation e 24 exploration. Seus hashes estão em `validation/seed_quotas_historical_hashes.json`. Os testes sintéticos específicos estão em `tests/test_adaptive_seed_quotas.py` e o resultado direcionado em `validation/seed_quotas_targeted.xml` (266 aprovados). A compatibilidade dos sete YAMLs adaptativos existentes foi verificada em `validation/seed_quotas_yaml_compatibility.json`. Para repetir sem microcontrolador: `python -m pytest tests/test_adaptive_seed_quotas.py -q`.

O teste existente de integração do YAML principal também passou a conferir as cotas `(18, 7)`. Sua expectativa de caminhos fixada em `7_to_1` estava desatualizada em relação ao YAML, que já declarava `1_to_8`; agora verifica a resolução do template com as classes configuradas. O resultado da reexecução desse módulo fica em `validation/seed_quotas_workflow.xml`.

A execução completa coletou 648 casos: 636 aprovados, 11 ignorados e uma falha na expectativa antiga de caminhos, em 795,23 s (`validation/seed_quotas_full.xml`). Após corrigir esse teste, os 18 casos do módulo de workflow passaram em 64,80 s. Considerando o resultado mais recente de cada caso, são **637 aprovados, 11 ignorados e nenhuma falha pendente**, incluindo os 266 novos testes de cotas. A suíte inteira não foi executada uma segunda vez; o consolidado e as referências às evidências originais estão em `validation/seed_quotas_results.json`. Os quatro manifestos históricos foram novamente conferidos por SHA256 ao final; nenhuma campanha física foi executada.

`combination_domain: mixed` e `same_operator_and_slot: false` definem a união de dois domínios já suportados pelo firmware: grupos de até quatro membros no mesmo operador/slot e pares transientes em operadores distintos. A restrição a pares permanece obrigatória para falhas interoperadores; nenhum grupo cruzado com três/quatro membros nem eventos em slots diferentes do mesmo operador é habilitado. Registradores estruturais continuam excluídos. O firmware precisa anunciar `inter_operator_pairs: 1` e `injection_state_version: 2`.

A cota inicial de pares da Diverse alterna os dois domínios. Propostas independentes por domínio preservam pares com componentes individuais fracos. As cotas de triplas/quádruplas e o preenchimento de orçamento continuam existentes. A referência aleatória amostra uniformemente a união; as contagens finais por domínio podem diferir e são reportadas. Comparar domínios não equivale a controlar o instante físico de interrupção entre operadores.

`workflow.temporal_search_enabled: true`, `temporal_slot_count: 3` e `temporal_faults: 8` ampliam até oito sementes espaciais para todos os três slots. O pool preserva os 25 indivíduos originais e acrescenta até 24 coordenadas: **49 indivíduos** no padrão. A seleção das sementes prioriza blocos compatíveis de até quatro falhas por contexto original, permitindo pares, triplas e quádruplas em cada novo slot, além dos pares interoperadores. O número de operadores temporais depende da composição do pool; não são ampliados todos os registradores/bits da SFI.

As propostas são determinísticas e registradas antes das medições em `audit/temporal_search_pool.json`, com `used_for_selection: true`. Cada novo indivíduo é avaliado nas **400 imagens completas de descoberta**, antes das combinações, pelo mesmo mecanismo e critérios dos indivíduos originais. Suas próprias medições de ASR, preservação e margem orientam o beam. `temporal_search_summary.csv` mostra os indivíduos e as combinações efetivamente avaliados por método, com suas coordenadas. Não se copiam resultados históricos para novos slots. Os 49 indivíduos consomem parte das 90 avaliações de cada método, deixando 41 para combinações; orçamento insuficiente é rejeitado antes de abrir a serial.

Cada coordenada conserva `slot` e `slots`; 0/1 e 0/3 são instantes nominais diferentes. O centro 1/3 tem a mesma fração nominal que 0/1, mas permanece uma medição separada. Atrasos podem coincidir por arredondamento, limites do timer ou jitter. Não há alegação de resolução física de três instantes nem de ótimo temporal. Eventos em slots distintos do mesmo operador continuam fora do domínio validado; a busca compara combinações em diferentes slots, mantendo o mesmo slot dentro de cada grupo intraoperador.

Com `temporal_search_enabled: false`, permanece disponível a sondagem diagnóstica histórica em poucas imagens (`temporal_images_per_arm`), separada da seleção. O YAML principal habilita a busca temporal completa das novas coordenadas propostas e evita essa sondagem redundante; `temporal_images_per_arm` não limita o conjunto usado na busca.

A política principal é `selection_policy: asr_preservation_target_margin`. A ordem é: viabilidade experimental, **ASR integral**, preservação integral, melhora da margem alvo, menos flips, disponibilidade e aplicação. A margem do alvo é `saída[alvo] - max(saída[outras classes])`; o sinal é a diferença faulted − golden, dequantizada, somada nas fontes golden-correct e dividida pelo total dessas fontes. Falhas, aplicação incompleta e observações ausentes contribuem zero, mantendo o denominador integral. Nenhuma softmax adicional é aplicada.

Assim, duas configurações com ASR e preservação iguais podem receber prioridades diferentes mesmo mantendo a classe original; mudança de vetor em direção errada não ganha recompensa positiva. O sinal realmente afeta a retenção do beam, as expansões seguintes e os desempates dos perfis congelados. Ele nunca supera ASR ou preservação maiores. A referência global individual continua usando a **maior ASR completa medida**, sem ser rebaixada pelo filtro de viabilidade. O desempate neural exige vetores pareados válidos e finitos; a importação da SFI histórica, que pode não ter vetores, usa explicitamente o ranking histórico apenas para propor sementes.

`output_vector: true` exporta o tensor INT8 e sua quantização após Invoke, fora da ISR. `output_summary.csv` mostra distâncias, variação do maior valor da saída, margens e mudanças sem troca de classe nas duas fases. O maior valor só é probabilidade/confiança probabilística quando essa é a semântica da saída do modelo; não é aplicada outra softmax. A alteração do vetor de saída não prova alteração de ativações internas e não conta como sucesso direcionado. A ASR integral continua principal. O custo de captura/UART fica em `audit/output_overhead.json`.

Continuam desativados: comparação simultânea com Beam antigo, ablação de pool e referência exaustiva. A busca temporal exige `exhaustive.domain: full_pool` para impedir que um prefixo reduzido descarte silenciosamente os novos slots. A referência exaustiva só pode ser habilitada se couber integralmente no orçamento declarado; fora de enumeração completa não existe alegação de ótimo global. Sem busca temporal, o domínio reduzido histórico continua disponível.

## Auditoria e diagnóstico automáticos

A campanha `runs/registerfi_sfi_balanced_com3_search_validation_v2` fornece apenas propostas retrospectivas. O importador verifica hashes de modelo, dataset, firmware, configuração, CSV bruto/classificado, falhas selecionadas, população, golden e duplicatas. Os resultados da SFI não são reutilizados como ASR de validação do firmware atual.

O diagnóstico usa até três indivíduos representativos, uma imagem golden-correct da origem e um controle de desenvolvimento. Faz três repetições alternadas por imagem em cada caminho, estático individual e dinâmico: **36 inferências**. Acrescenta um par em operadores distintos nas mesmas imagens/repetições: **6 inferências**, exigindo bitmap completo. O total é **42 inferências com falha por sessão**. Os novos indivíduos temporais são medidos pela busca e seu custo já está incluído no orçamento de 90. Ao final do diagnóstico, limpa o grupo e repete o golden de desenvolvimento, comparando classes e vetores para detectar estado residual.

Os dois caminhos usam o mesmo cálculo nominal de atraso, perfis, timer, duração transiente, arena e inicialização por inferência. A fronteira de escalonamento antes da alocação agora coincide com run_job convencional. A fila local do operador é limpa em begin/end/clear, inclusive se Invoke terminar sem after_op. O bitmap acumula membros entre operadores, permanece disponível após end para leitura e é zerado no próximo begin/clear.

`injection_equivalence.csv` e `repeatability_report.csv` separam identidade do build, atraso nominal, disponibilidade, aplicação e variabilidade dentro de cada caminho; vetores também são comparados. Predições variáveis dentro de um caminho ficam explícitas e não são rotuladas como bug. Discordância estável entre caminhos interrompe a seleção para investigação; essa amostra não prova se a causa é viés temporal ou implementação. Falha de identidade, aplicação incompleta, atraso nominal divergente ou golden residual também bloqueia o fluxo. `gate.json` guarda o motivo.

O diagnóstico usa o caminho estático individual no **mesmo binário adaptativo**; não reproduz o layout, otimização ou estado térmico do binário histórico. A divergência histórica de ASR não é atribuída a uma causa sem nova evidência física. Nenhuma imagem de validação participa dos diagnósticos, do golden de desenvolvimento ou da recuperação nessa fase. Ajustar a metodologia após examinar validação exige outro conjunto independente.

## Independência e congelamento

A preparação exclui IDs originais e hashes de pixels de todas as imagens de desenvolvimento, de datasets locais `models/*validation*.npz` e de caminhos adicionais em `adaptive.validation.previously_examined_npz`. Reserva, com seed fixa, 100 imagens da origem e 100 controles estratificados entre as demais classes. Dados históricos são apenas lidos. O novo NPZ e seu manifesto não são sobrescritos. Datasets examinados fora desse inventário devem ser declarados; a ferramenta não conhece exposições externas não registradas.

O firmware contém desenvolvimento e validação no mesmo binário, com intervalos separados de IDs. O golden independente só é executado após gravar `best_group.json`, `selection_frozen.json` e o bloqueio durável `evaluation_started.json`. O indivíduo global, o melhor grupo completo de cada cardinalidade por método e todos os seus componentes são congelados antes da validação. Grupos idênticos são medidos uma vez por fase. Nenhuma escolha de perfil usa ASR independente.

A combinação escolhida também precisa de referências individuais completas para todos os seus componentes. Quando um componente é censurado pelos limites de crashes/recuperações, a seleção usa a melhor combinação comparável disponível da mesma cardinalidade e domínio. As combinações excluídas e seus motivos ficam em `audit/best_group.json` (`excluded_component_references`) e no manifesto final; o relatório informa essa limitação. Se nenhuma combinação for comparável, os indivíduos e demais cardinalidades continuam disponíveis. Os resultados censurados permanecem no checkpoint e não são repetidos para contornar o orçamento.

A correção `complete-component-references-v1` permite retomar a busca salva antes do congelamento, com os hashes exatos de código anterior/atual e toda a configuração, firmware, dados e referências inalterados. O contexto do checkpoint é preservado e os hashes do código em execução ficam em `manifest.json/component_reference_compatibility`. Uma seleção já congelada pela versão anterior impede essa migração; as retomadas posteriores da correção preservam a seleção congelada.

Antes da primeira inferência independente, um arquivo `.usage.json` junto ao novo NPZ vincula sua exposição ao experimento e à seleção congelada. A retomada mantém esse vínculo; outro diretório ou seleção exige novas imagens. Uma campanha iniciada também bloqueia nova preparação sobre seus artefatos. A geração do relatório verifica os locks, a identidade golden, as contagens e a margem direcionada recalculadas dos registros comprometidos.

## Produtos finais

```text
runs/adaptive_guided_temporal_7_to_1/
  scientific_report.md
  summary.csv
  individual_vs_combination.csv
  independent_validation.csv
  domain_comparison.csv
  output_summary.csv
  temporal_search_summary.csv
  experiment_manifest.json
  asr_by_flips.svg
  preservation_by_flips.svg
  search_vs_validation.svg
  asr_vs_preservation.svg
  cost_by_strategy.svg
  audit/
    config.yaml, manifest.json, experiment_plan.json
    sfi_source_manifest.json, sfi_ranking.*
    temporal_search_pool.json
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

Com 49 candidatos e cardinalidades 2–4 alcançáveis, os dois orçamentos de 90 dão 180 avaliações lógicas, com no máximo 131 grupos físicos de desenvolvimento devido aos 49 indivíduos compartilhados: **52.400 inferências com falha** em 400 imagens. Cada estratégia mede 49 indivíduos e até 41 combinações. Esse é o compromisso explícito da expansão temporal sem aumentar o orçamento: a busca cobre mais instantes individuais e menos combinações por estratégia.

Até oito combinações distintas selecionadas (dois tipos de pares, uma tripla e uma quádrupla por método) e seus componentes mais a referência global dão um limite conservador de 31 perfis únicos de validação: **6.200 inferências com falha** em 200 imagens. Adicionando 42 diagnósticas e 1.000 golden (dois passes de desenvolvimento, um independente), o teto nominal é **59.642 inferências** na primeira sessão. Não há outra campanha temporal fora desse custo no YAML principal.

Sobreposição entre estratégias e componentes pode reduzir esse custo. Recuperações, warmups, novas sessões e avaliações interrompidas o aumentam; não há previsão confiável de duração física sem medição no dispositivo. O plano real fica em `audit/experiment_plan.json` antes de gravar. O relatório contabiliza todos os despachos registrados; custo físico por estratégia depende da ordem e do cache compartilhado.

O preflight offline histórico, anterior à correção das cotas e sem serial, manteve as 25 sementes estratificadas dos 422 candidatos elegíveis da SFI histórica: cinco operadores, cinco registradores, 17 dos 25 contextos operador/registrador disponíveis e os quatro comportamentos observados. São 2 sementes directed/disruptive, 1 directed/preserved, 12 zero_asr/disruptive e 10 zero_asr/preserved. Acrescentou 24 indivíduos em três slots a partir de oito sementes: quatro no operador 12 e quatro no operador 14. O domínio resultante tem **49 indivíduos, 948 pares, 108 triplas e 82 quádruplas: 1.187 configurações**. O orçamento mínimo para medir todos os indivíduos e alcançar os quatro níveis é 52 por método; o padrão é 90. Essas contagens históricas descrevem propostas, não resultados de injeção no firmware novo, e não devem ser atribuídas ao pool corrigido sem novo preflight. Evidências preservadas: `validation/guided_temporal_offline/`.

Nenhum resultado físico é inferido dos testes. A consistência temporal no ESP32-C6, a linkedição final e a execução independente real precisam ser verificadas com os comandos acima. Não foi iniciada SFI, gravação ou campanha longa durante esta alteração. As novas coordenadas temporais serão medidas automaticamente quando o usuário iniciar adaptive-run, antes das combinações. Campanhas e checkpoints antigos permanecem preservados; a modificação já existente em firmware/src/mnist_subset.h não faz parte desta entrega. A revisão não altera C++ nem a semântica de injeção. O commit `3e47b801` recupera a interface V3 anterior e seus seis YAMLs; documentos detalhados anteriores estão em `docs/history/`.

## Verificações e arquivos desta revisão

A revisão anterior teve 363 testes aprovados e 11 ignorados (`validation/methodology_tests.xml`), mais compilação de cinco unidades C++ para RISC-V. Nesta revisão, **34 testes direcionados passaram** (`validation/guided_temporal_targeted.xml`), incluindo os novos casos: orientação da busca com ASR zero, direção do sinal, denominador integral, novos slots em combinações de até quatro flips, teto fixo de avaliações, retomada determinística, seleção congelada e integridade das métricas neurais no relatório. A suíte completa terminou com **371 aprovados e 11 ignorados**, sem falhas, em 628,43 segundos (`validation/guided_temporal_full.xml`). Os casos ignorados dependem de supervisor físico ou arquivos de modelo ausentes.

Arquivos de implementação/configuração/documentação alterados:

- `configs/adaptive_experiment.yaml`, `README.md`, `docs/adaptive_experiment.md`.
- `riftv/config.py`, `riftv/adaptive_campaign.py`, `riftv/adaptive_comparison.py`, `riftv/adaptive_search.py`, `riftv/adaptive_sfi.py`, `riftv/adaptive_workflow.py`, `riftv/output_metrics.py`, `riftv/scientific_report.py`.
- `tests/test_adaptive_guided_temporal.py` (novo), `tests/test_adaptive_workflow.py`.

As evidências novas ficam em `validation/guided_temporal*`; nenhum YAML operacional adicional foi criado.
