# Busca e validacao independente: protocolo search-validation-v2

> Documento histórico. O fluxo recomendado atual está em [Adaptive RegisterFI consolidado](../adaptive_experiment.md).

## Desenho experimental e datasets

SFI balanceada -> descoberta das 90 transicoes no host -> selecao manual ou
recomendada de X -> Y -> busca combinatoria -> congelamento -> validacao independente.

| Fase | Dados e finalidade |
|---|---|
| Search / Discovery | Todas as imagens do NPZ; desenvolvimento, ranking e otimizacao |
| Validation | Imagens novas, utilizadas somente apos congelamento; generalizacao |

O perfil `configs/registerfi_sfi_balanced_com3.yaml` prepara
`models/mnist_balanced_discovery_v2.npz`: 400 imagens MNIST test, exatamente
40 por classe. Todos os 400 IDs de firmware (0..399) participam da descoberta
e da busca. Para 3 -> 4, sao 40 imagens de origem e ate 360 controles; os
denominadores excluem as imagens incorretas no golden. Outros tamanhos sao
aceitos; `images_per_class` define a quota de cada classe no perfil balanceado.

A validacao padrao e um NPZ separado, com 100 novas imagens da origem e 100
controles estratificados pelas outras classes. Para 400 imagens de descoberta,
os IDs compilados da validacao sao 400..599. `test_indices` conserva os IDs
originais MNIST; nao confundir esses IDs com as posicoes no firmware. O manifesto
registra origem/particao, seed, hashes do pool, NPZ, imagens, modelo e processamento.
A preparacao exclui IDs e conteudo ja presentes na descoberta e duplicatas internas.
As mesmas verificacoes se repetem na execucao. Pools processados precisam usar
o mesmo sistema de IDs originais da descoberta.

```yaml
adaptive:
  enabled: true
  source_class: 3
  target_class: 4
  candidate_pool_size: 25
  max_group_size: 4
  beam_width: 4
  max_group_evaluations: 90
  validation:
    enabled: true
    subset_npz: ../models/mnist_balanced_discovery_v2_validation_source_3.npz
    source_samples: 100
    control_samples: 100
    seed: 1337
    stratify_controls: true
```

Em datasets nao balanceados, `search_image_ids` e um limite opcional, explicito,
somente de desenvolvimento; por padrao todos os IDs sao usados. Os excluidos nao
constituem avaliacao independente. O perfil balanceado exige todos os IDs e recusa
uma lista parcial. `dataset_split.json` conserva o nome para integracao, mas
agora registra somente search, protocolo, distribuicao, IDs originais e hashes;
nao cria uma divisao interna.

## Congelamento e ausencia de vazamento

`best_group.json` contem os grupos selecionados exclusivamente na busca:
beam, sementes aleatorias, referencia completa, best_single e, no perfil
balanceado, melhores tamanhos e componentes individuais medidos. Todos sao
selecionados previamente; a validacao nao escolhe retrospectivamente o vencedor.
`selection_frozen.json` registra o hash desse arquivo e o contexto.

O host verifica firmware, modelo e datasets antes do golden. O firmware precisa
anunciar `scoped_golden`: o golden inicial da busca usa apenas o prefixo de descoberta.
Com `golden_restore: 1`, recuperacoes restauram as referencias e os tempos ja medidos
desse mesmo intervalo; caso contrario, repetem o golden completo desse intervalo.
Firmware antigo sem `scoped_golden` e rejeitado quando
ha validacao compilada. As tabelas golden do firmware exigem referencia para
cada imagem antes de permitir sua execucao dinamica.

`adaptive-evaluate` exige validacao habilitada, verifica o congelamento, conecta,
reconfirma a identidade da descoberta e grava `evaluation_started.json` antes
da primeira inferencia de validacao, inclusive golden. O golden independente e
registrado em `validation_golden.json` e deve permanecer identico na retomada.
Somente grupos congelados sao aplicados aos IDs independentes. O cache
`validation_evaluation_cache.json` compartilha grupos iguais entre metodos.
Tentativas interrompidas permanecem nos logs; resultados confirmados sao
reutilizados. Avaliacoes censuradas por crashes mantem os denominadores e limites,
sem serem apresentadas como ASR completa. Nao e produzido novo relatorio de holdout.

O bloqueio impede busca e piloto posteriores dentro do mesmo experimento, mesmo
se a validacao for interrompida no golden. Examinar esses resultados para decidir
novas buscas e uma decisao exploratoria e requer novos dados independentes para
confirmacao. Transicoes com a mesma origem podem compartilhar a selecao de
validacao; seus resultados nao sao replicacoes independentes.

## Relatorios e identidade

`metrics_by_phase.csv`, `scientific_report.json/txt`, `paired_comparison.json`,
`paired_image_comparison.csv` e graficos separam somente search e validation.
ASR, preservacao, disponibilidade e aplicacao integral trazem numeradores e
denominadores; tamanho do grupo, completude e parada antecipada sao registrados.
A diferenca ASR search - validation e descritiva, sem teste automatico de significancia.
As comparacoes pareadas usam best_single previamente congelado e observacoes
confirmadas; pares indisponiveis ficam explicitamente contabilizados.

O contexto inclui protocolo, hash do YAML, modelo, datasets e manifestos, seed,
IDs de busca, origem SFI, politica de selecao, firmware, capacidades, golden de
descoberta e codigo host. Mudancas invalidam checkpoints; a excecao antiga para
um patch apenas de armazenamento nao autoriza migracao cientifica.

## Migracao e preservacao historica

As opcoes `holdout_fraction`, `holdout_image_ids` e
`balanced_dataset.search_per_class` sao rejeitadas com mensagem de migracao.
Nao sao ignoradas nem convertidas silenciosamente. Os novos YAMLs usam caminhos
com `v2`. Manifestos balanceados com split 30/10 sao recusados no novo perfil:
prepare outro arquivo, sem editar o manifesto anterior. Mesmo que os pixels
sejam iguais, o contexto de busca e diferente. Para retomar campanhas antigas,
use seus snapshots originais de codigo, configuracao e firmware.

Nenhum resultado em `runs/` ou `analysis_runs/`, nem NPZ/manifesto historico, e
reescrito pela migracao. `compare-experiments` le o protocolo antigo em separado
e recusa misturar protocolos diferentes no mesmo comparativo. Auditoria de uma
SFI antiga ainda e possivel; busca exige proveniencia completa e verificavel.

## Execucao real no Windows PowerShell

Revise porta COM3 e transporte USB nativo nos YAMLs; adapte a sua placa.
Todos os comandos abaixo sao para execucao explicita pelo pesquisador.
Nao ha campanha longa nem flash automatico nesta entrega.

```powershell
Set-Location C:\Downloads\tinymlfi\framework_jose
$pool = Join-Path $env:USERPROFILE '.keras\datasets\mnist.npz'
$sfiCfg = 'configs/registerfi_sfi_balanced_com3.yaml'
$sfiRun = 'runs/registerfi_sfi_balanced_com3_search_validation_v2'
$discoveryCfg = 'configs/registerfi_adaptive_balanced_com3.yaml'
$discoveryRun = 'runs/transition_discovery_balanced_com3_search_validation_v2'
$generated = 'configs/generated_search_validation_v2'

# 1. Somente host: preparar 400 imagens e revisar custo/capacidade.
python -m riftv.cli $sfiCfg --step balanced-dataset --step sfi-plan --mnist-pool $pool --run-dir $sfiRun

# 2. SFI convencional longa: executar apenas quando estiver pronto.
python -m riftv.cli $sfiCfg --step prepare --step build --step flash --run-dir $sfiRun
python -m riftv.cli $sfiCfg --step run --step analyze --run-dir $sfiRun

# 3. Host: auditar, descobrir transicoes e congelar a escolha X -> Y no YAML.
python -m riftv.cli $discoveryCfg --step adaptive-audit --step adaptive-transition-scan --run-dir $discoveryRun
python -m riftv.cli $discoveryCfg --step adaptive-transition-generate --transition 3:4 --generated-dir $generated --run-dir $discoveryRun

# 4. Preparar o conjunto independente antes de compilar o firmware adaptativo.
$cfg = Join-Path $generated 'adaptive_3_to_4.yaml'
$run = 'runs/adaptive_3_to_4_search_validation_v2'
python -m riftv.cli $cfg --step validation-dataset --mnist-pool $pool --run-dir $run
python -m riftv.cli $cfg --step prepare --step build --step flash --run-dir $run

# 5. Busca e congelamento; sem inferencias nas imagens independentes.
python -m riftv.cli $cfg --step adaptive-search --run-dir $run --adaptive-progress plain

# 6. Somente validacao independente; a mesma chamada retoma avaliacao interrompida.
python -m riftv.cli $cfg --step adaptive-evaluate --run-dir $run --adaptive-progress plain
```

Uma troca de dataset, ordem/rotulos ou modelo exige `prepare`, `build` e `flash`:
as imagens e identidades sao compiladas no binario. O novo suporte a golden
limitado tambem exige recompilar/gravar firmware antigo. Busca e validacao usam
o mesmo binario adaptativo; nao ha recompilacao por grupo nem entre essas fases.
O perfil usa 4 MB e `partitions_singleapp_4mb.csv`; confirme o tamanho real no
build antes de gravar. Validacao simulada nao comprova injecao fisica nem capacidade
de Flash do binario final na placa.
