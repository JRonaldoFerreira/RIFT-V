# SFI balanceada e descoberta de transições

> Documento histórico. O fluxo recomendado atual está em [Adaptive RegisterFI consolidado](../adaptive_experiment.md).

O perfil novo usa o mesmo LeNet-5 INT8, sem reexportação nem alteração da
quantização. A população direcionada contém `[a7, a0, a1, t0, t1, s7]`, com
falhas individuais transientes, um slot, amostragem estratificada por operador,
seed 1337, confiança nominal de 95% e margem nominal de 5 pontos percentuais
por estrato. Essa população condiciona as conclusões; a SFI geral permanece
disponível nos YAMLs anteriores.

## Dados e suporte

`configs/registerfi_sfi_balanced_com3.yaml` prepara
`models/mnist_balanced_discovery_v2.npz` a partir de `x_test/y_test` do MNIST
oficial. Usa o cache local `~/.keras/datasets/mnist.npz`, ou `--mnist-pool`.
Não faz download implícito. O manifesto registra o hash do arquivo de origem,
IDs originais, hashes de conteúdo e do NPZ, quotas, seed e IDs de descoberta.
O processamento é uint8 → float32/255 → padding zero de dois pixels → NHWC
32×32×1. O firmware continua quantizando a entrada conforme o modelo existente.

Cada classe tem 40 imagens, todas em search/discovery, sem reserva intermediaria. Os IDs de firmware são as
posições no NPZ; `test_indices` conserva os índices originais do MNIST test.
A auditoria verifica IDs e conteúdo, com rejeição de duplicatas. Uma repetição
com o mesmo destino verifica os artefatos existentes; não os substitui.

Somente imagens golden-correct entram nos denominadores direcionados. O mínimo
inicial é 20 imagens elegíveis da origem em search. Classes abaixo desse limite
ficam explicitamente indeterminadas. Para ampliar, copie os dois YAMLs, escolha
um **novo** NPZ e diretório de execução, e aumente somente `images_per_class` para todas as classes, por exemplo 50. Gere o conjunto e
execute uma nova SFI completa. Não misture resultados da seleção anterior.
Quarenta imagens por classe é um compromisso inicial de custo e suporte,
sem garantia universal de precisão estatística.

## Planejamento e capacidade

`sfi-plan` executa o mesmo gerador de população e amostrador da preparação,
sem gerar headers nem acessar a placa. Registra população, falhas selecionadas,
estratos, pares falha–imagem, tempo nominal, cenários de recuperação,
armazenamento de resultados e tamanho da partição. A referência local é a
campanha `runs/registerfi_sfi_seed_com3_20261202_211731`, cujos hashes de
modelo, dataset e binário são verificados.

No planejamento gerado para o perfil padrão:

| Item | Valor |
|---|---:|
| Falhas selecionadas | 645 |
| Imagens da SFI | 400 |
| Pares falha–imagem | 258.000 |
| Imagens + labels + IDs estáticos da SFI | 1.641.600 bytes |
| Imagens + labels + IDs com validação | 2.462.400 bytes |
| Binário estimado da SFI | 1.996.208 bytes |
| Binário estimado com validação | 2.817.008 bytes |
| Reserva adicional em cada estimativa | 262.144 bytes |
| Partição de aplicação | 4.128.768 bytes (`0x3f0000`) |
| Resultados estimados (JSONL + CSVs) | 464.400.000 bytes |

O tempo nominal derivado dos resultados anteriores é aproximadamente 6,3 h,
**excluindo recuperações**. Isso não é uma previsão de término. O firmware com
`golden_restore: 1` restaura as referências e os tempos medidos, com uma imagem de
aquecimento, sem repetir a passagem golden completa. Firmware antigo ou cache indisponível/rejeitado
usa o golden completo: nesse fallback, uma taxa de crash de 1% acrescentaria
1.032.000 inferências golden, além dos reboots, timeouts e comunicação.
`sfi_plan.json` mantém esses cenários conservadores e identifica a alternativa em cache.

A partição explícita `partitions_singleapp_4mb.csv` comporta as estimativas de
400 e 600 imagens. Por isso o protocolo de dados estáticos foi preservado.
O host verifica a partição antes do build, os headers instalados e a identidade
da preparação, depois confere o tamanho real do BIN e bloqueia flash de builds
ausentes, antigos ou grandes demais. Uma estimativa não substitui a linkedição.
Se quotas futuras não couberem, a execução é bloqueada; não há redução
automática. Processamento em lotes não foi necessário para o perfil atual e
não foi implementado nesta versão.

## Retomada da SFI

O perfil balanceado respeita `serial.crash_inference_threshold`: `0` exige
observação física de cada par; `1` infere as imagens restantes da mesma falha
após o primeiro crash; valores maiores exigem esse número de crashes
consecutivos. Uma execução sem crash reinicia a contagem. O perfil COM3 usa `1`
para reduzir o custo de recuperação das falhas que causam crash.
`sfi_checkpoint.json` registra identidade do modelo, dataset, YAML, binário,
ELF, população, código host, hash do prefixo do log e intervalos exatos dos
pares pendentes. `results.jsonl` é gravado com flush/fsync; o checkpoint é
atualizado a cada mil eventos e ao encerrar. A retomada reproduz o restante do
log após o último checkpoint e despacha apenas pares ainda não registrados.

Um registro final truncado é preservado em `interrupted_tail_*.bin` e o job
fica pendente. Um job executado cuja observação não chegou a ser persistida
pode ser repetido; isso não se torna uma observação independente. Resultados
inferidos ficam no CSV/JSONL com `inferred=true` quando o threshold é positivo,
contam separadamente em `inferred_pairs` e não voltam a ser despachados na retomada.
`physically_observed_pairs` e `observed_crashes` contam somente observações físicas;
`completed_pairs` soma pares físicos e inferidos. A sequência de crashes e a decisão
de inferir são recuperadas do log mesmo se a captura parar entre o crash e a
gravação das imagens restantes. O threshold fica congelado no checkpoint.
Com threshold `0`, inferências por hang fatal são arquivadas como eventos
`_inferred_result` e continuam pendentes.
Crashes observados são falhas, nunca sucessos. A mensagem boot agora acrescenta
o hash ELF também no firmware convencional, permitindo verificar a placa real.
Golden completo e consistente é medido no início da sessão. Após um crash, o host
envia `restore_golden` ao firmware compatível: predições por imagem e médias/amostras
dos operadores medidos, vinculadas ao hash do firmware. O firmware valida o conjunto
inteiro de operadores e o intervalo de imagens antes de aplicar o cache. O host exige
ACK com sequência, boot, firmware, intervalo e quantidade de perfis corretos antes de
despachar outra falha. A probabilidade golden original permanece no cache do host.
Uma inferência sem falha da primeira imagem desse intervalo aquece os kernels/caches
após o reboot e deve reproduzir sua predição original. Ela não recalibra os tempos
nem acrescenta observações à SFI. O evento `_golden_restored` registra a reutilização
e essa verificação, sem apresentá-la como uma nova passagem golden completa.
Firmware antigo ou restauração rejeitada usa uma nova passagem golden completa.

Isso fixa os tempos de injeção na calibração medida antes do crash; não constitui
uma nova verificação de estabilidade ou recalibração de temporização após cada reboot.
Uma nova sessão continua medindo seu golden completo. No adaptativo, o cache da busca
e o da validação independente têm intervalos separados; imagens não medidas não são liberadas.
O suporte exige recompilar e gravar o firmware atualizado. Havendo resultados, use
outro diretório de run para a nova versão; a identidade do experimento anterior é preservada.
Inferências não contam como sucessos nem tornam uma falha fisicamente completa
para a seleção de candidatos adaptativos; essa seleção continua exigindo as
observações físicas correspondentes.

Retome com `--step run`, **sem repetir prepare** no diretório iniciado. O fluxo
antigo mantém seu comportamento de captura. Checkpoints adaptativos produzidos
por versões anteriores têm código/metodologia diferentes e não são reetiquetados
como compatíveis por uma exceção de armazenamento. Seus artefatos são mantidos;
novos experimentos usam novos diretórios.

## Descoberta e seleção

`adaptive-transition-scan` audita uma única SFI e calcula todas as 90 transições
ordenadas no host. Não faz novas inferências. `3→4` e `4→3` são diferentes.
Usa todos os 400 IDs da descoberta nos resultados faulted e no golden.
A validacao independente nunca participa da selecao.

ASR integral é sucessos completos e fisicamente observados divididos por todas
as imagens elegíveis da origem. Crashes, aplicações parciais, ausências e
inferências sintetizadas não são sucessos. Registros ausentes não diminuem o
denominador. Disponibilidade, aplicação integral e preservação dos controles
ficam separadas. As distribuições descritivas incluem as falhas observadas;
a melhor ASR válida exige suporte, pares físicos completos, disponibilidade e
aplicação mínima de 80%, inclusive na origem. Falhas com ASR zero podem compor
o conjunto de candidatos.

Os limites configuráveis são:

| Dificuldade | Melhor ASR individual válida |
|---|---|
| difícil | `[0%,30%)` |
| intermediária | `[30%,80%]` |
| intermediária-alta | `(80%,90%)` |
| fácil | `[90%,100%]` |
| indeterminada | auditoria incompleta, suporte ou evidência insuficiente |

Recomendações priorizam intermediárias, depois intermediárias-altas, depois
difíceis, usando quantidade de pares compatíveis e suporte como desempate.
Exigem pelo menos dois candidatos viáveis no mesmo operador, slot e número de
slots. O maior ASR entre muitas falhas tem viés de seleção; intervalos de Wilson
são descritivos. Uma transição difícil pode não oferecer ganho combinatório.

Saídas: `transition_matrix.csv`, `transition_profiles.csv/json`,
`transition_individuals.csv`, `transition_recommendations.csv`,
`transition_discovery_manifest.json` e a auditoria em `sfi_audit/`.
O terminal mostra as 90 linhas, numeradores, denominadores e recomendações.
Manifestos e hashes impedem geração de configurações a partir de evidência
alterada ou incompatível.

Os modos são `manual`, `recommendation` (padrão) e `automatic`.
Recomendação aguarda uma escolha explícita via `--transition X:Y`.
Automático seleciona até `auto_count` transições e gera YAMLs; não inicia
hardware. A seleção manual aceita qualquer X≠Y em 0..9, incluindo transições
difíceis, e mostra o perfil antes da busca. Suporte insuficiente permanece
registrado e não contorna as restrições científicas da busca.

## Busca e validação

Os YAMLs gerados conservam os mesmos orçamentos, criterios e conjunto integral de descoberta,
apontam para a mesma SFI auditada e têm diretórios separados por transição.
Beam, random, referência exaustiva opcional, cache, UART e recuperação são os
existentes. A reserva de exploração mantém candidatos fracos e pares
compatíveis nos estratos. O desempate conserva ASR, preservação e menor grupo,
sob as restrições de disponibilidade e aplicação.

No perfil balanceado, o congelamento inclui os melhores grupos avaliados por
cardinalidade (1, 2, 3 e 4 quando disponíveis), vencedores dos métodos e seus
componentes individuais já medidos. Grupos idênticos compartilham uma única
avaliação física, mantendo os nomes/aliases dos métodos no relatório.
`adaptive-evaluate` avalia todos os congelados somente na validação independente; nenhum
resultado independente retorna à busca nem escolhe um novo vencedor.

Prepare `models/mnist_balanced_discovery_v2_validation_source_X.npz` para a
origem escolhida. Cada conjunto tem 100 novas imagens da origem e 100 controles
estratificados, antes da filtragem golden. IDs e hashes excluem toda a descoberta.
Os conjuntos anteriores e seus catalogos continuam historicos e nao sao sobrescritos.
Compartilhar imagens entre transicoes nao cria replicacoes independentes.

O firmware adaptativo incorpora 400+200 imagens antes da busca, preservando os
IDs 0..399 da descoberta. Assim search e validação independente usam o mesmo binário
adaptativo com golden limitado; apenas search é consultado na otimização. A SFI usa um binário
convencional próprio. Preparar imagens novas exige recompilar e gravar o firmware
correspondente. Cálculo de matriz, planejamento, seleção e geração de YAML não
exigem build nem flash.

`metrics_by_phase.csv`, `scientific_report.json/txt` e os relatórios pareados
separam search/validation ASR, preservação, contagens, disponibilidade e
aplicação. `combinatorial_gains.csv/json` compara cada grupo com seu melhor
componente e com o `best_single` global escolhido em search. Na validação,
esse último continua sendo o indivíduo congelado em search. Diferenças positivas
são descritivas e não demonstram interação causal ou sinergia estatística.
`compare-experiments` reúne métricas por fase sem resselecionar vencedores.

## Comandos PowerShell

Execute a partir de `C:\Downloads\tinymlfi\framework_jose`.
Os comandos de hardware abaixo ficam sob controle do pesquisador.

```powershell
# 1. Preparação e planejamento, somente host.
python -m riftv.cli configs/registerfi_sfi_balanced_com3.yaml --step balanced-dataset --step sfi-plan

# 2. Nova SFI convencional. Prepare/build/flash são necessários para as 400 imagens.
python -m riftv.cli configs/registerfi_sfi_balanced_com3.yaml --step prepare --step build --step flash
python -m riftv.cli configs/registerfi_sfi_balanced_com3.yaml --step run

# 3. Monitorar o checkpoint. Repetir run retoma os pares pendentes.
python -m riftv.cli configs/registerfi_sfi_balanced_com3.yaml --step sfi-status
python -m riftv.cli configs/registerfi_sfi_balanced_com3.yaml --step run
python -m riftv.cli configs/registerfi_sfi_balanced_com3.yaml --step analyze

# 4. Auditoria e ranking das 90 transições, somente host.
python -m riftv.cli configs/registerfi_adaptive_balanced_com3.yaml --step adaptive-transition-scan

# 5a. Recomendação: apenas informa que aguarda a escolha.
python -m riftv.cli configs/registerfi_adaptive_balanced_com3.yaml --step adaptive-transition-generate

# 5b. Escolha manual de exemplos; não implica que sejam promissores nos dados reais.
python -m riftv.cli configs/registerfi_adaptive_balanced_com3.yaml --step adaptive-transition-generate --transition 3:4 --transition 8:1 --transition 5:8

# 5c. Alternativa: seleção automática host, sem disparar buscas.
python -m riftv.cli configs/registerfi_adaptive_balanced_com3.yaml --step adaptive-transition-generate --selection-mode automatic

# 6. Conjunto independente e firmware adaptativo para uma transição escolhida.
$experiment = 'configs/generated_search_validation_v2/adaptive_3_to_4.yaml'
python -m riftv.cli $experiment --step validation-dataset
python -m riftv.cli $experiment --step adaptive-audit
python -m riftv.cli $experiment --step prepare --step build --step flash
python -m riftv.cli $experiment --step adaptive-search

# 7. Avaliar apenas os grupos congelados; depois disso a busca não pode ser retomada.
python -m riftv.cli $experiment --step adaptive-evaluate

# 8. Comparar campanhas concluídas (substitua pelas transições realmente escolhidas).
python -m riftv.cli configs/registerfi_adaptive_balanced_com3.yaml --step compare-experiments --compare-run runs/adaptive_3_to_4_search_validation_v2 --compare-run runs/adaptive_8_to_1_search_validation_v2 --run-dir runs/balanced_comparison

# 9. Testes sem ESP32.
python -m pytest tests -q
```

## Protocolo e migracao

Os resultados e datasets da entrega anterior permanecem preservados. Os novos
caminhos v2 exigem preparacao explicita. Manifestos com divisao 30/10 sao recusados,
e seus checkpoints nao podem ser retomados com a nova metodologia. Nenhuma
campanha SFI longa nem flash foi executado por esta atualizacao. Veja
[protocolo completo e comandos](adaptive_independent_validation.md) e
[relatorio desta implementacao](../../validation/search_validation_v2/implementation_report.md).
