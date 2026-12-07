# Adaptive RegisterFI — fluxo experimental recomendado

O arquivo principal é [`configs/adaptive_experiment.yaml`](../configs/adaptive_experiment.yaml). Ele reutiliza a SFI convencional existente, compara indivíduos e combinações no firmware atual e valida perfis congelados em imagens independentes. As perguntas são: as combinações superam o melhor indivíduo avaliado, o efeito permanece independente e qual o compromisso entre ASR, preservação e disponibilidade?

## Execução no CMD do Windows

Execute na raiz do checkout. O Python precisa das dependências do projeto, PlatformIO e Matplotlib. Instalação inicial, se necessária: `python -m pip install -e ".[firmware,report]"`. O MNIST oficial deve estar em `%USERPROFILE%\.keras\datasets\mnist.npz`; se estiver em outro local, configure `balanced_dataset.input_npz` no mesmo YAML. Não há download automático.

```bat
cd /d C:\Downloads\tinymlfi\framework_jose
set "PATH=C:\Users\ronal\.platformio\penv\Scripts;%PATH%"
python -m riftv.cli configs\adaptive_experiment.yaml --step prepare --step build --step flash
python -m riftv.cli configs\adaptive_experiment.yaml --step adaptive-run
```

O primeiro comando experimental audita os artefatos SFI, reserva as imagens independentes, prepara os headers, compila e grava. O segundo negocia o firmware, executa o diagnóstico mínimo, busca, congela, valida e gera o relatório. Nenhum dos comandos inicia nova SFI convencional. A preparação apenas gera as estruturas necessárias do firmware adaptativo.

Para retomar uma interrupção, repita **o mesmo comando `adaptive-run`**, com o mesmo YAML, código, binário e datasets. O caminho padrão é fixo: `runs\adaptive_final_7_to_1`. O cache recupera avaliações concluídas; tentativas interrompidas continuam contabilizadas. Depois que a validação começa, a busca não pode voltar a otimizar. Cada nova sessão verifica novamente comunicação, identidade e diagnóstico. O serial é fechado mesmo em caso de erro.

O único comando adicional de manutenção regenera os produtos finais sem abrir a serial:

```bat
python -m riftv.cli configs\adaptive_experiment.yaml --step adaptive-report
```

Se usar `--run-dir`, ele indica a raiz do experimento, não sua subpasta `audit`. Os comandos antigos continuam disponíveis para compatibilidade com os respectivos YAMLs históricos; não fazem parte do fluxo recomendado.

Campanhas anteriores devem ser retomadas com sua versão original do Git. As mudanças de metodologia e código invalidam a identidade dos checkpoints antigos; o fluxo novo exige outro diretório e novas imagens independentes.

## Parâmetros e domínio padrão

Edite `adaptive.source_class`, `adaptive.target_class` e `adaptive.max_group_evaluations` no YAML. Os caminhos de saída e validação expandem `{source}` e `{target}` automaticamente. Para repetir um experimento após alterar decisões, orçamento ou código, escolha **novos caminhos de saída e de validação**, sem substituir os dados já examinados.

O padrão é 7 → 1, LeNet-5 INT8/MNIST, ESP32-C6/COM3, 400 imagens de desenvolvimento (40 por classe), pool SFI de 25 indivíduos, grupos de 1 a 4 falhas no mesmo operador e slot, busca `diverse` da V3 e referência aleatória com seed 1337. Cada estratégia pode pedir 90 configurações, incluindo os mesmos indivíduos. O cache físico é compartilhado; cache hits também gastam o orçamento lógico. A busca para pelo orçamento, não ao encontrar um resultado favorável. Os critérios de aplicação completa e recuperação foram mantidos.

A SFI original tem **um slot por operador**. O fluxo exige a mesma resolução. Não há conclusão sobre granularidade temporal mais fina, todos os registradores ou todo o espaço combinatório. A busca usa ASR e preservação separadamente, com limites de disponibilidade/aplicação para orientar a exploração. A referência global de indivíduo e os representantes por cardinalidade usam a **maior ASR completa medida**, com preservação como desempate; o filtro de viabilidade não rebaixa a referência global.

Não são ativados no padrão: comparação simultânea entre Beam antigo e Diverse, domínio interoperador, ablação de pool ou vetores INT8 na UART. A infraestrutura V3 continua no código interno. A referência exaustiva fica desativada. Se habilitada no mesmo YAML com `exhaustive.domain: reduced_pool` e um `pool_size` explícito, **todas** as estratégias usam o mesmo domínio reduzido; o preflight só aceita a referência se couber integralmente em `exhaustive.max_group_evaluations`. Fora desse domínio não existe alegação de ótimo global.

## Auditoria e diagnóstico automáticos

A campanha `runs/registerfi_sfi_balanced_com3_search_validation_v2` fornece apenas propostas retrospectivas. O importador verifica hashes de modelo, dataset, firmware, configuração, CSV bruto/classificado, falhas selecionadas, população, golden e duplicatas. Os resultados da SFI não são reutilizados como ASR de validação do firmware atual.

O diagnóstico usa o primeiro indivíduo do pool SFI, uma imagem golden-correct da origem e um controle de desenvolvimento. Faz três repetições por imagem em cada caminho, estático individual e dinâmico: **12 inferências com falha por sessão**. Exige identidade, resposta válida, aplicação completa, reconhecimento do job e concordância de predição entre caminhos/repetições. Depois limpa o grupo e repete o golden de desenvolvimento para detectar estado residual.

O diagnóstico é uma verificação limitada de consistência, não prova de equivalência temporal. Discordância pode indicar variabilidade temporal; o fluxo interrompe antes da seleção e registra o motivo em `audit/diagnostics/session_*/gate.json`. Nenhuma imagem de validação participa do diagnóstico, do golden de desenvolvimento ou da recuperação nessa fase. Ajustar a metodologia após examinar validação exige outro conjunto independente.

## Independência e congelamento

A preparação exclui IDs originais e hashes de pixels de todas as imagens de desenvolvimento, de datasets locais `models/*validation*.npz` e de caminhos adicionais em `adaptive.validation.previously_examined_npz`. Reserva, com seed fixa, 100 imagens da origem e 100 controles estratificados entre as demais classes. Dados históricos são apenas lidos. O novo NPZ e seu manifesto não são sobrescritos. Datasets examinados fora desse inventário devem ser declarados; a ferramenta não conhece exposições externas não registradas.

O firmware contém desenvolvimento e validação no mesmo binário, com intervalos separados de IDs. O golden independente só é executado após gravar `best_group.json`, `selection_frozen.json` e o bloqueio durável `evaluation_started.json`. O indivíduo global, o melhor grupo completo de cada cardinalidade por método e todos os seus componentes são congelados antes da validação. Grupos idênticos são medidos uma vez por fase. Nenhuma escolha de perfil usa ASR independente.

Antes da primeira inferência independente, um arquivo `.usage.json` junto ao novo NPZ vincula sua exposição ao experimento e à seleção congelada. A retomada mantém esse vínculo; outro diretório ou seleção exige novas imagens. Uma campanha iniciada também bloqueia nova preparação sobre seus artefatos. A geração do relatório verifica os locks, a identidade golden e as contagens recalculadas dos registros comprometidos.

## Produtos finais

```text
runs/adaptive_final_7_to_1/
  scientific_report.md
  summary.csv
  individual_vs_combination.csv
  independent_validation.csv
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

O relatório principal mostra somente ASR integral, preservação, disponibilidade, aplicação completa, ganhos global/local e custo, com numeradores e denominadores. `summary.csv` diferencia grupos com exatamente k falhas da melhor configuração encontrada com até k falhas, escolhida na busca. `independent_validation.csv` inclui os componentes congelados para conferir os ganhos locais. Resultados incompletos permanecem explícitos e não viram sucesso ou evidência de superioridade.

ASR e preservação contam somente imagens golden-correct, mantendo crashes, timeouts e aplicação incompleta no denominador. ASR mede origem → alvo; preservação mede acertos nos controles. Disponibilidade é resposta válida / despachos; aplicação completa é bitmap completo / despachos. Ganho global compara com o indivíduo congelado de maior ASR na busca; ganho local compara com a maior ASR dos componentes da combinação na mesma fase.

O relatório responde explicitamente às cinco perguntas solicitadas, inclusive quando todos os ganhos são negativos ou nulos. Só descreve ganho como estatisticamente sustentado quando a comparação pareada independente tem pelo menos 10 imagens, McNemar exato bilateral com correção de Holm a 5% e diferença positiva. A família inclui comparações únicas contra o indivíduo global e contra todos os componentes; superioridade local sustentada exige superar todos os componentes. Resultados da busca são descritivos após seleção. Isso não prova sinergia causal ou generalização para outros dispositivos.

Os cinco gráficos são SVGs estáticos produzidos com Matplotlib. O manifesto identifica backend serial ou cliente simulado, firmware, modelo, datasets, código host, SFI, seleção congelada, cobertura e hashes dos registros brutos. O relatório pode ser regenerado apenas das evidências persistidas.

## Custo e limites

Para o pool auditado de 25 indivíduos no padrão 7 → 1, há 25 singles, 140 pares, 680 triplas e 2.380 quádruplas: 3.225 configurações válidas. Os dois orçamentos de 90 dão 180 avaliações lógicas, com no máximo 155 grupos físicos de desenvolvimento devido aos 25 indivíduos compartilhados: **62.000 inferências com falha** em 400 imagens. Até seis combinações selecionadas e seus componentes mais a referência global dão um limite conservador de 25 perfis únicos de validação: **5.000 inferências com falha** em 200 imagens. Adicionando 12 diagnósticas e 1.000 golden (dois passes de desenvolvimento, um independente), o teto nominal é **68.012 inferências** na primeira sessão.

Sobreposição entre estratégias e componentes pode reduzir esse custo. Recuperações, warmups, novas sessões e avaliações interrompidas o aumentam; não há previsão confiável de duração física sem medição no dispositivo. O plano real fica em `audit/experiment_plan.json` antes de gravar. O relatório contabiliza todos os despachos registrados; custo físico por estratégia depende da ordem e do cache compartilhado.

Nenhum resultado físico da consolidação é inferido dos testes. A consistência temporal no ESP32-C6, a compilação/linkedição final e a execução independente real precisam ser verificadas com os comandos acima. Nenhuma nova SFI, gravação ou campanha longa foi iniciada durante esta alteração. Campanhas e checkpoints antigos permanecem preservados. O commit `3e47b801` recupera a interface V3 anterior e seus seis YAMLs; documentos detalhados anteriores estão em `docs/history/`.
