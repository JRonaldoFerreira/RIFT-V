# RIFT-V: descoberta integral e validação independente

Atualização de 04/12/2026, protocolo `search-validation-v2`.

## Resultado e diagnóstico

O holdout intermediário foi removido do protocolo operacional. Todas as 400
imagens balanceadas, 40 por classe, entram na SFI, na descoberta das transições,
no ranking e na busca. A avaliação final aplica grupos previamente congelados
somente a um segundo conjunto independente, por padrão 100 imagens da origem
e 100 controles. As métricas continuam usando denominadores golden-correct.

As dependências antigas estavam em `split_images`, `AdaptiveConfig`, nas quotas
30/10 do manifesto balanceado, na importação SFI, no congelamento, em
`AdaptiveCampaign.evaluate`, cache/progresso por fase e relatórios científicos e
pareados. A descoberta de transições e a geração de YAMLs também copiavam a
divisão antiga. Essas dependências foram atualizadas em conjunto.

Havia ainda um ponto de exposição antecipada: o golden percorria todas as
imagens compiladas antes da busca. O protocolo agora anuncia `scoped_golden`,
valida o intervalo solicitado e mantém esse intervalo nas recuperações. A busca
executa golden somente na descoberta. `adaptive-evaluate` verifica as identidades,
registra o bloqueio durável e só então inicia o golden independente.

## Arquivos alterados por esta atualização

| Área | Arquivos |
|---|---|
| Dados e configuração | `riftv/adaptive_sfi.py`, `adaptive_validation.py`, `balanced_dataset.py`, `config.py` |
| Orquestração e relatórios | `riftv/adaptive_campaign.py`, `adaptive_protocol.py`, `paired_comparison.py`, `transition_discovery.py`, `cli.py`, `experiment.py` |
| Firmware | `firmware/src/adaptive_protocol.h`, `adaptive_protocol.cc`, `main_unified.cpp` |
| YAMLs | Os seis `configs/registerfi_adaptive*.yaml` e `configs/registerfi_sfi_balanced_com3.yaml` |
| Testes | `tests/conftest.py`, testes de campanha, SFI, progresso, firmware, resiliência, validação independente e descoberta balanceada; novo `test_search_validation_protocol.py` |
| Documentação | `README.md`, documentação de validação independente, descoberta balanceada, algoritmos multinível, progresso e resiliência; identificação do guia COM3 antigo como histórico |

O repositório já tinha alterações locais quando o trabalho começou. Elas foram
mantidas. Em particular, `riftv/uart.py` e as alterações anteriores em
`tests/test_adaptive_storage.py` não foram reescritas por esta atualização.
Os algoritmos em `adaptive_search.py` e as fórmulas em `targeted_metrics.py`
permanecem sem alterações.

## Dados, congelamento e identidade

Foram preparados e verificados, sem hardware:

- `models/mnist_balanced_discovery_v2.npz`: 400 imagens, distribuição 40 por classe.
- `models/mnist_balanced_discovery_v2_validation_source_1.npz`: 100 imagens da
  origem padrão e 100 controles, sem IDs ou conteúdo compartilhados com descoberta.
- Manifestos associados com origem MNIST test, processamento, seed, IDs e hashes.

A seed original é mantida. Um novo nome de arquivo não torna imagens já
examinadas independentes de decisões anteriores; se resultados de validação
orientarem novas decisões, a confirmação exige novas imagens independentes.
Conjuntos compartilhados entre transições não são replicações independentes.

`dataset_split.json` agora conserva somente a definição de descoberta, distribuição,
IDs e hashes. O nome do arquivo foi mantido para integração. Não há partição
oculta. Um limite explícito `search_image_ids` é aceito apenas como subconjunto
de desenvolvimento em dados não balanceados; o perfil balanceado exige todos os IDs.

`best_group.json` congela os métodos, tamanhos e componentes selecionados na busca.
`selection_frozen.json` registra seu hash. `evaluation_started.json` bloqueia
busca e piloto antes da primeira inferência independente, inclusive em caso de
interrupção. O golden independente persiste em `validation_golden.json`; o cache
final também registra sua identidade. Grupos iguais compartilham resultados.

O contexto mantém hashes de YAML, modelo, datasets/manifestos, firmware e código
host, IDs de busca, origem SFI e política de seleção. A leitura de checkpoints
não recebeu uma exceção para esta mudança científica.

## Relatórios e execução

As novas saídas `metrics_by_phase.csv`, `scientific_report.json/txt`,
`paired_comparison.json` e gráficos comparam somente Search e Validation.
Incluem numeradores, denominadores, tamanho do grupo, disponibilidade, aplicação
integral, completude e parada antecipada. Avaliações censuradas não recebem uma
ASR completa. Diferenças entre busca e validação são descritivas.

O [guia de execução](../../docs/adaptive_independent_validation.md) contém YAML,
migração e todos os comandos PowerShell, desde preparação e planejamento até
SFI, análise das transições, busca e validação. Os novos YAMLs usam caminhos
exclusivos com `v2`. Os [comandos em arquivo](commands.ps1) passaram pelo parser
do PowerShell, sem executar suas operacoes de hardware. Para escolher 3 → 4, gere o YAML após analisar a SFI e prepare
o NPZ independente dessa origem antes de compilar o firmware adaptativo.

## Verificação

**Resultado final: 262 testes aprovados, 11 ignorados, nenhuma falha.**
Os ignorados correspondem a cinco cenarios que exigem hardware e seis com modelos
opcionais ausentes. O log registra 39 avisos de orcamentos nao restritivos nos
dominios sinteticos dos testes.

Os resultados definitivos da suíte completa estão em [pytest_full.log](pytest_full.log)
e [pytest_full.xml](pytest_full.xml). A rodada focada anterior passou com
**63 testes aprovados**, incluindo parser nativo nas capacidades 1, 2, 3, 4, 5 e 32.

A execucao simulada completa produziu 6.000 observacoes de busca e 1.400 de
validacao, com os grupos congelados intactos e sem artefatos de holdout.

Uma execução simulada completa de 400 imagens, grupos até quatro membros e
validação de 100+100 está registrada em [simulation_400.log](simulation_400.log).
O [relatorio cientifico simulado](simulation_400/test_full_400_image_search_fre0/full_campaign/scientific_report.txt) pode ser inspecionado diretamente.
Seus datasets, firmware simulado, SFI simulada e relatórios ficam em
`simulation_400/`. Resultados desse diretório são sintéticos e não representam
eficácia física na ESP32-C6. O resumo verificável está em
[verification_summary.json](verification_summary.json).

O compilador RISC-V disponível passou na verificação de sintaxe do
`main_unified.cpp` nos modos convencional e adaptativo, usando headers e
dependências locais em cache. Logs: [adaptativo](firmware_adaptive_syntax.log) e
[convencional](firmware_conventional_syntax.log). Isso não constitui nova linkedição
integral do firmware. O CLI e os seis YAMLs também foram verificados.

## Preservação e limitações

Não foi executada campanha SFI longa, acesso serial ou flash. Nenhum resultado
histórico em `runs/` ou `analysis_runs/` foi migrado ou reescrito. A conferência
dos hashes de 25 artefatos de datasets anteriores está em
[datasets_verified.json](datasets_verified.json).

As opções antigas `holdout_fraction`, `holdout_image_ids` e
`balanced_dataset.search_per_class` são rejeitadas com migração explícita.
Manifestos balanceados com holdout e diretórios antigos são recusados antes
de escrever novos artefatos. Relatórios antigos podem ser lidos por
`compare-experiments` separadamente; misturar protocolos é rejeitado.

Mudanças de dataset, ordem das imagens, modelo ou processamento exigem
`prepare`, `build` e `flash`. Firmware anterior sem golden limitado também
precisa ser recompilado e gravado. O build adaptativo incorpora 400+200 imagens;
o tamanho final e a aplicação física dos bits precisam ser confirmados na placa.
Busca e validação usam o mesmo binário adaptativo, sem recompilação por grupo.

Uma SFI balanceada real ainda precisa ser executada antes de produzir recomendações
empíricas e iniciar os novos experimentos. Resultados anteriores não foram
apresentados como resultados do novo protocolo.
