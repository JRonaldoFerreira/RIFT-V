# Execução adaptativa: crashes, progresso e avaliação independente

> Documento histórico. O fluxo recomendado atual está em [Adaptive RegisterFI consolidado](../adaptive_experiment.md).

Os limites de crashes e a recuperação de golden incompleto são do host Python.
A reutilização de golden/perfis após reboot descrita abaixo também exige o
firmware atualizado com `golden_restore: 1`, disponível na SFI e no adaptativo.

## Diagnóstico

`DynamicClient.run_image()` recuperava o dispositivo após cada reboot ou timeout,
refazia handshake e golden completo, e devolvia uma observação. `_evaluate()`
continuava a próxima imagem do mesmo grupo até terminar o conjunto congelado.
Não havia limite de crashes/recuperações por grupo. O custo podia, portanto,
chegar a uma nova passagem de 300 referências por imagem problemática.

Um reboot confirmado significa mudança de `boot_id` durante uma inferência
efetivamente despachada. Isso confirma indisponibilidade operacional, sem provar
que o bit-flip causou o reset ou que as falhas foram aplicadas. A observação
registra `fault_causality=unproven`, os IDs de boot e a evidência disponível.
Um resultado recebido antes de perder o ACK é preservado como evidência parcial,
sem convertê-lo em inferência válida. Reboot anterior ao despacho, desconexão
USB/OSError e erro de protocolo suspendem a campanha e não pontuam o candidato.
Timeout sem reboot permanece distinto de crash.

O golden inicial continua completo. Após um crash, firmware com `golden_restore: 1`
recebe as predições e os perfis de tempo medidos pelo host. A restauração só libera
jobs após validar todos os operadores, o intervalo de imagens, a sequência e a
identidade de firmware/boot. Isso conserva a calibração inicial e evita uma nova
passagem de inferências; não mede novamente estabilidade ou deriva de temporização.
Uma inferência sem falha de uma imagem já medida do mesmo intervalo aquece os
kernels/caches e deve confirmar a predição original antes do ACK de restauração.
O host registra `golden_restored`, mantendo a proveniência das referências originais.
O cache da descoberta não libera imagens de validação ainda não medidas.

Firmware antigo, cache incompleto ou restauração rejeitada continuam usando o
golden completo. Predições/labels divergentes ou ACK de identidade inconsistente
suspendem a campanha, preservando a observação original. A otimização exige build
e flash atualizados; runs que já têm resultados conservam sua identidade e não
devem receber o novo binário.

### Correção após o erro de recuperação 295/300

O manifesto de `runs/adaptive_register_com3_validation90_20261203` confirmou
`crash_policy.enabled=false`: essa execução usava o YAML original sem a
política ativada. As 53 recuperações do painel pertenciam
ao mesmo grupo em andamento. Na recuperação que interrompeu a execução, o host
recebeu `golden_done`, porém apenas 295 resultados golden; faltavam os IDs
284, 285, 286, 287 e 288. A causa física da perda dessas mensagens não pode ser
determinada apenas pelo log. A suspensão evitou aceitar uma referência parcial.

A inicialização agora mostra explicitamente `[CRASH POLICY] ENABLED` com os
limites efetivos, ou um aviso `CRASH POLICY DISABLED`. O cliente passou a drenar
os bytes disponíveis em blocos limitados, reduzindo chamadas ao driver serial.

Nos dois YAMLs operacionais da COM3, a opção abaixo permite até três tentativas completas:

```yaml
serial:
  adaptive_golden_max_attempts: 3
```

O padrão permanece **1** nas configurações antigas; são aceitos inteiros de 1 a 5.
Só há repetição automática quando `golden_done` já chegou e faltam imagens. Cada
tentativa limpa o grupo e executa novamente **todas** as referências. O cliente
exige uma passagem individual completa e consistente com as predições anteriores;
nunca combina passagens parciais. Timeout sem `golden_done`, identidade alterada,
predição golden divergente ou erro de protocolo suspendem a campanha. Ao esgotar
as tentativas, a mensagem informa contagem recebida/esperada e IDs ausentes.

A correção não migra nem reescreve o checkpoint antigo de 11 grupos. Use
`configs/registerfi_adaptive_resilient_com3.yaml` com um diretório novo. O diretório
`runs/adaptive_resilient_com3_20261203` permanece preparado para essa nova busca;
a identidade do código continua sendo verificada, inclusive nos pilotos antigos.
Evidências do diagnóstico: `validation/adaptive_golden_fix_diagnosis.json`.

A reprodução posterior foi executada na COM3 com o mesmo candidato registrado
no erro (`op=6`, `slot=0`, `reg=10`, `bit=14`), seguido de um candidato normal.
Em 93,52 s, foram confirmados **dois crashes**, o primeiro grupo foi interrompido
como incompleto e **72 imagens foram registradas como não executadas**. O grupo
seguinte terminou suas 74 imagens. Houve 76 despachos no total e três passagens
golden completas de 300 imagens (inicial e duas recuperações), sem flash.
O grupo incompleto não satisfez as restrições de seleção. Os hashes dos arquivos
da campanha antiga permaneceram idênticos aos registrados antes da correção.

Não ocorreu nova perda natural de golden nessa reprodução. A sequência exata de
295/300 seguida de 300/300 foi validada com cliente simulado, assim como o limite
de tentativas, a proibição de combinar passagens parciais e a suspensão após
timeout/identidade divergente. Os 76 testes direcionados passaram. Evidências:
`validation/adaptive_golden_fix_hardware_summary.json`,
`validation/adaptive_golden_fix_hardware_report.json` e
`validation/adaptive_golden_fix_hardware.log`.
Após a correção, a suíte Python ampliada terminou com **182 aprovados e 11
ignorados**, em 189,80 s (`validation/adaptive_golden_fix_full_tests.log`).
A comparação científica com o Git HEAD também passou novamente, em
`validation/adaptive_golden_fix_regression.json`.

### Correção do YAML usado na execução em ciclo

A primeira correção habilitava os limites somente em
`configs/registerfi_adaptive_resilient_com3.yaml`. O arquivo fornecido pelo usuário,
`configs/registerfi_adaptive_com3_20261202.yaml`, ainda carregava a política
desativada e permitia repetir o ciclo crash → recuperação → golden por todas as
imagens do grupo. Esse arquivo agora também habilita a política abaixo, limita
as tentativas golden a três e aponta para `runs/adaptive_resilient_com3_20261203`.
Os parâmetros científicos existentes, inclusive os 25 candidatos, os quatro
métodos com orçamento de 90 e `exhaustive.enabled=false`, foram mantidos.

O teste `test_operational_yaml_stops_crashing_group_and_advances_with_checkpoint`
carrega cada um dos dois YAMLs reais, sem substituir sua política, confirma o
corte após dois crashes, a conclusão do próximo candidato e a reutilização dos
dois resultados por checkpoint. As imagens restantes continuam não executadas;
o candidato interrompido permanece incompleto e não satisfaz as restrições.
Nessa rodada, os módulos de resiliência, golden, campanha, protocolo e progresso
somaram **84 testes aprovados** em 141,77 s
(`validation/adaptive_loop_config_fix_tests.log`). A auditoria pela CLI usando
o YAML original corrigido também concluiu com sucesso, sem abrir a COM3.

O checkpoint de 11 grupos e o `config.yaml` arquivado pertencem à política antiga.
A mudança de política exige uma busca nova: não use seu diretório antigo em
`--run-dir`. O comando usando o arquivo original corrigido é:

```powershell
Set-Location C:\Downloads\tinymlfi\framework_jose
python -m riftv.cli configs/registerfi_adaptive_com3_20261202.yaml --step adaptive-search --adaptive-progress plain
```

### Correção do bloqueio de checkpoint no Windows

Na execução posterior, o BEAM concluiu suas 90 avaliações físicas e a busca
aleatória começou reutilizando o cache. O Windows recusou substituir
`checkpoint.tmp` por `checkpoint.json` com `WinError 5`. O arquivo definitivo
continuou válido: contém os 90 grupos e 11 reutilizações de `random:1337`.
O temporário contém a 12ª reutilização, sem nenhuma observação física adicional.
O log não identifica qual processo ou componente negou a substituição; os
atributos do arquivo não indicavam somente leitura.

`riftv/adaptive_storage.py` agora grava em um temporário exclusivo no mesmo
diretório, fecha e sincroniza o conteúdo antes da substituição atômica. Erros
Windows de acesso/compartilhamento/bloqueio (5, 32 e 33) permitem no máximo dez
tentativas, com até 3,25 s de espera total. Outros erros suspendem imediatamente.
O destino anterior nunca é removido para contornar o erro. Se o bloqueio persistir,
o checkpoint válido e o novo temporário permanecem disponíveis. Não há promoção
automática de um temporário não confirmado. O mesmo mecanismo protege os JSONs
da campanha; falhas na exportação derivada de `search_trajectory.jsonl` geram um
aviso após o checkpoint confirmado e a projeção pode ser regenerada na retomada.

A compatibilidade de retomada aceita somente os hashes das duas versões exatas
dos arquivos `adaptive_campaign.py` e `adaptive_search.py`: antes e depois desta
correção de armazenamento, incluindo suas variantes LF/CRLF. Todas as outras
fontes, configuração, população SFI, splits, modelos, datasets, firmware e golden
continuam sujeitos à identidade original completa. Os hashes efetivos do código
executado, incluindo o novo módulo, ficam em
`manifest.json.storage_compatibility.runtime_host_code_sha256`. Uma execução nova
usa a identidade integral do código atual. Essa exceção não permite retomar a
antiga campanha sem política de crashes com parâmetros diferentes.

Os testes novos incluíram um bloqueio real de compartilhamento no Windows,
falhas persistentes, preservação do checkpoint anterior, recusa de mudanças
científicas e retomada completa com hardware simulado. Uma cópia descartável do
checkpoint real confirmou a retenção dos 90 grupos, reconheceu o BEAM concluído
e reutilizou os 25 candidatos individuais no RANDOM antes de precisar de uma nova
avaliação física. Os hashes do checkpoint, temporário, manifesto, observações e
protocolo originais permaneceram iguais. Nenhuma COM3 foi aberta nesse diagnóstico.
Evidências: `validation/adaptive_checkpoint_storage_tests.log` e
`validation/adaptive_checkpoint_resume_check.json`.
A suíte Python geral concluiu com **208 aprovados e 11 ignorados** em 190,10 s
(`validation/adaptive_checkpoint_full_tests.log`). A comparação contra o commit
`bfcd6547` confirmou os mesmos resultados científicos; o novo módulo também
verifica os hashes de runtime registrados nas retomadas subsequentes.
A revisão final teve **25 testes de armazenamento aprovados** em 12,18 s
(`validation/adaptive_checkpoint_storage_tests_final.log`).

Para esta execução, retome **na mesma pasta**, com o mesmo YAML:

```powershell
Set-Location C:\Downloads\tinymlfi\framework_jose
python -m riftv.cli configs/registerfi_adaptive_com3_20261202.yaml --step adaptive-search --run-dir runs/adaptive_resilient_com3_20261203 --adaptive-progress plain
```

O handshake e o golden completo são novamente verificados antes de retomar a
busca. Não é necessário flash nem repetir as 90 avaliações físicas do BEAM.

## Política configurável

O padrão é `enabled: false`, preservando a sequência histórica de inferências.
Os arquivos `configs/registerfi_adaptive_com3_20261202.yaml` e
`configs/registerfi_adaptive_resilient_com3.yaml` habilitam explicitamente:

```yaml
adaptive:
  crash_policy:
    enabled: true
    max_consecutive_confirmed_crashes: 2
    max_recoveries_per_group: 4
    max_consecutive_reboots: 3
    max_communication_errors: 2
    max_evaluation_s: 600
```

Após dois crashes confirmados consecutivos, a avaliação termina como incompleta
e a busca avança para outro grupo. Uma observação sem reboot quebra essa
sequência; uma execução válida permite que o grupo continue. Os contadores de
crashes e recuperações pertencem à avaliação do grupo, não são zerados pelo
handshake/golden. O limite de recuperações também cobre falhas não consecutivas.
O limite de comunicação conta timeouts ambíguos por grupo e **suspende** a campanha;
erros explícitos de transporte/protocolo suspendem imediatamente, mesmo antes do
limite. Eles não criam uma pontuação negativa contra o candidato.

`max_evaluation_s` usa relógio monotônico e é verificado antes de cada imagem.
É um limite entre operações: não aborta uma inferência nem uma recuperação em
andamento. Pode exceder o valor por uma operação limitada pelos timeouts e
tentativas seriais existentes. `null` desativa esse limite. Não há novo comando
de cancelamento no dispositivo. Cada recuperação concluída exige restauração
confirmada do golden/perfis, ou o golden completo no fallback: o próximo candidato
só começa depois dessa confirmação.

## Observações incompletas e ranking

Cada imagem não executada recebe `status=not_executed`, `dispatched=false`,
`inferred=false`, predição e máscara de aplicação nulas, com motivo explícito.
Essas linhas não são crashes, timeouts nem aplicações observadas. A contabilidade
mantém o conjunto congelado e seus denominadores elegíveis por classe.

Novos campos incluem `evaluation_completed`, `early_stopped`, `stop_reason`,
`not_executed`, `confirmed_crashes`, `timeouts`, `application_failures`,
`full_application_rate`, `by_class` e a política efetiva. **`completed` conserva
o significado histórico de número de inferências válidas**, para compatibilidade;
o booleano do grupo é `evaluation_completed`.

Para S sucessos, U imagens de origem não executadas e N imagens de origem
golden-corretas planejadas, a ASR possível está em `[S/N, (S+U)/N]`.
Preservação, disponibilidade e aplicação têm limites análogos. Os campos
`target_asr_still_possible` e `constraints_still_possible` verificam se ainda
existe possibilidade matemática de alcançar os limiares configurados; não
inferem resultados nem mudam o critério de parada da busca.

Nas avaliações incompletas, `asr_integral` e `preservation_integral` são mantidos
como **limites inferiores** sobre o conjunto planejado, sem uma estimativa pontual
de desempenho integral. Os aliases por fase ficam nulos e o intervalo Wilson é
omitido. Qualquer candidato completo, mesmo inviável nas restrições anteriores,
fica acima de um incompleto. Incompletos não satisfazem as restrições, não acionam
`target_asr`, não são congelados como vencedores para validação e não permitem
declarar uma referência exaustiva como ótima. A ordem original entre avaliações
completas foi preservada.

Avaliações explicitamente interrompidas pela política são resultados finalizados
e censurados, confirmados atomicamente no cache/checkpoint. Outros métodos
reutilizam esse resultado sob a mesma política, sem repetir observações.
Interrupções por protocolo/recuperação fatal não entram no cache e exigem retomar
a avaliação completa após resolver a causa. Tentativas antigas permanecem nos
logs e não são somadas às observações da avaliação finalmente confirmada.

## Progresso global e ETA

O painel é atualizado também durante golden e recuperação. Exibe método/posição,
consultas lógicas confirmadas, teto de orçamento, limite restante, grupos físicos,
grupos distintos despachados, cache, tentativas interrompidas, avaliações completas
e incompletas, imagens/cardinalidade do grupo atual, crashes, recuperações, novas
passagens golden e seu custo, tempo do método/campanha e melhor resultado.

O percentual identifica expressamente o **teto de orçamento**, não uma fração
exata do trabalho. Ao terminar um método, o seu limite restante passa a zero;
os demais limites continuam visíveis. Contadores confirmados vêm do checkpoint,
tentativas vêm de `candidates.jsonl` e recuperações persistidas do `protocol.jsonl`.
Um cache hit conta como consulta lógica, sem acrescentar duração física zero.

A ETA usa até 20 durações físicas completas, incluindo execução e recuperações,
considera a fração das imagens do grupo corrente e o domínio ainda não medido.
Resultados censurados não são usados como duração de um grupo completo.
Durante recuperação, depois de recuperações repetidas no grupo, em timeouts,
quando o grupo excede duas vezes a duração média recente ou o coeficiente de
variação excede 0,75, aparece `unavailable - unstable execution`.
São necessários dois grupos limpos para limpar o indicador de instabilidade;
uma dispersão ainda alta pode manter a ETA indisponível. Sem duas amostras,
aparece `unavailable - insufficient samples`. Estimativas maiores são arredondadas.
Poda, cache futuro e parada antecipada continuam tornando a ETA aproximada.

O tempo da sessão usa relógio monotônico. Na retomada, soma o tempo físico
confirmado anteriormente; intervalos entre sessões e duração perdida de tentativas
não confirmadas não são estimados artificialmente. O custo dessas tentativas fica
nos contadores/logs. `validation/adaptive_resilience_progress_demo.txt` contém
uma demonstração sintética do painel, sem hardware.

## Efetividade, generalização e seletividade

São três propriedades diferentes, sempre acompanhadas de numerador/denominador:

- `search_asr`: sucessos direcionados X→Y / imagens de X golden-corretas do
  conjunto de busca. É efetividade no conjunto usado para selecionar candidatos.
- `validation_asr`: a mesma razão nas novas imagens independentes de X, avaliadas
  somente depois de congelar os vencedores. Mede a generalização independente.
- `search_preservation`, `validation_preservation`:
  controles golden-corretos preservados / controles elegíveis da respectiva fase.
  Medem seletividade sobre as outras classes.
- Disponibilidade: resultados válidos / inferências realmente despachadas.
  Aplicação completa: máscaras completas observadas / inferências despachadas.
  Em avaliação censurada são razões da parte observada, com os limites sobre o
  conjunto planejado em campos separados.

Os antigos `asr_integral`, `preservation_integral`, `application_coverage` e
`completed` permanecem disponíveis. Nenhuma métrica de validação entra
no ranking, ajuste ou parada. O golden inicial percorre apenas a descoberta. O golden independente ocorre
somente apos congelamento e bloqueio duravel da otimizacao.
Os vencedores são congelados em `best_group.json` antes da validação; o lock
existente impede voltar à otimização depois de iniciar a avaliação independente.

`comparison.json`, `scores.csv`, `score_vs_evaluations.csv` e `anytime_asr.svg`
comparam algoritmos usando somente a busca e seus orçamentos. Separadamente,
`scientific_report.json`, `scientific_report.txt` e `metrics_by_phase.csv` comparam
os grupos previamente selecionados, fase a fase. `validation_report.json` registra somente imagens independentes; nao existe
nova fase operacional de holdout. Não há escolha retrospectiva de vencedores
com base em generalização. O relatório pareado existente permanece disponível
quando há um indivíduo completo como referência.

## Registro historico: execucao e retomada anteriores

As medicoes e comandos abaixo descrevem o protocolo anterior. Para novas
execucoes, use [o protocolo search-validation-v2](adaptive_independent_validation.md);
nao retome estes diretorios historicos com o codigo novo.

Foram preparados diretórios novos e auditados, sem sobrescrever campanhas:
`runs/adaptive_resilient_pilot_com3_20261203` e
`runs/adaptive_resilient_com3_20261203`. Ambos mantêm os mesmos 25 candidatos SFI,
74 imagens de busca, 26 de holdout, validação independente e transição 1→8.
O piloto inicial e o diagnóstico posterior já foram executados e preservados.
O piloto inicial tem a identidade da versão anterior do código; para outra
medição física com a correção, o exemplo abaixo usa um diretório novo com sufixo
`_v2`. Não retome o piloto inicial com hashes de código diferentes.

Execute o piloto de dois grupos primeiro, com a COM3 livre:

```powershell
Set-Location C:\Downloads\tinymlfi\framework_jose
$cfg = 'configs/registerfi_adaptive_resilient_com3.yaml'
riftv $cfg --step adaptive-pilot --run-dir runs/adaptive_resilient_pilot_com3_20261203_v2 --adaptive-progress plain
```

Depois de verificar o piloto, a nova busca e a avaliação independente são:

```powershell
riftv $cfg --step adaptive-search --run-dir runs/adaptive_resilient_com3_20261203 --adaptive-progress plain
riftv $cfg --step adaptive-evaluate --run-dir runs/adaptive_resilient_com3_20261203 --adaptive-progress plain
```

Não use o diretório do piloto para a busca principal: isso separa o custo do
teste reduzido. Para retomar uma campanha desta versão, repita o comando com
o mesmo YAML científico, dados, firmware, código e `--run-dir`. Modo e intervalo
de apresentação podem mudar. Nunca force hashes/fingerprint de uma campanha
antiga: a identidade experimental contém hashes do código modificado. Campanhas
históricas devem terminar usando a versão do host que as iniciou, ou permanecer
arquivadas; uma nova política exige um novo diretório. Não há migração que
reinterprete as observações antigas como censuradas.

## Verificação

```powershell
python -m pytest -q -rs --ignore=tests/test_adaptive_firmware.py
python scripts/check_adaptive_resilience_regression.py --output validation/adaptive_resilience_regression.json
python scripts/demo_adaptive_progress.py --output validation/adaptive_resilience_progress_demo.txt
```

O teste nativo do parser C++ fica separado porque nenhuma mudança foi feita no
firmware. Os testes Python usam clientes falsos e não abrem a COM3. A regressão
compara os algoritmos com o código do Git HEAD e recalcula as métricas dos
artefatos históricos do piloto sem modificá-los. Resultados executados e a situação
do teste físico são registrados em `validation/adaptive_resilience_results.json`.

### Resultados da entrega inicial em 03/12/2026

- Suíte ampliada Python: **165 aprovados, 11 ignorados**, em 318,02 s. Cinco testes
  dependem de supervisor físico e seis de modelos ausentes.
- Rodada final dos módulos afetados, incluindo três testes adicionais da revisão:
  **129 aprovados**, em 354,37 s.
- Parser C++ nativo, capacidades 1, 2, 3, 4, 5 e 32: **6 aprovados**, em 66,46 s.
- Regressão contra `6f8bd0b59a934eab485c1e1e124757d00ff55e49`: **37 grupos físicos
  simulados e 106 consultas lógicas**, sem mudança dos campos científicos
  anteriores. O piloto histórico mantém ASR 8/8 nos dois grupos e preservações
  57/65 e 49/65; seu arquivo de observações manteve o hash original.
- CLI, `git diff --check`, auditoria do YAML e artefatos do piloto verificados.

No hardware COM3, o piloto durou 88,95 s incluindo auditoria/inicialização. A fase
mostrada no painel durou aproximadamente 43 s. Foram verificados 300 golden e
executadas 148 inferências com falha, exclusivamente nas 74 imagens de busca:

| Grupo | Search ASR | Search preservation | Disponibilidade | Aplicação completa |
| --- | --- | --- | --- | --- |
| Individual | 8/8 (100%) | 57/65 (87,69%) | 74/74 (100%) | 74/74 (100%) |
| Dupla | 8/8 (100%) | 39/65 (60%) | 74/74 (100%) | 74/74 (100%) |

A dupla deste piloto é a combinação selecionada pelo fluxo de piloto atual; não
se deve igualá-la à dupla do artefato histórico apenas pela cardinalidade. O
piloto executa falhas apenas na descoberta,
portanto não fornece uma medida nova de generalização. Não ocorreram crashes ou
timeouts nesses dois grupos. Recuperação, interrupção após crashes, censura e
retomada foram verificadas com clientes simulados; não se afirma uma reprodução
física de crashes naquele piloto inicial. A reprodução posterior com dois crashes
está descrita na seção de correção do erro 295/300 acima.

O hash ELF negociado foi
`3aa2265b92e6e8f4186acfba2506e0d7f080252d61b48b68f122f1ec4379cc9f`, igual ao
manifesto da campanha anterior. Nenhum flash ou campanha longa foi executado.
O log e o relatório estão em `validation/adaptive_resilience_hardware_smoke.log`
e `validation/adaptive_resilience_hardware_smoke.json`.

Trecho real do painel ao terminar o piloto:

```text
[CAMPAIGN] Methods completed: 1/1 current=1/1 (pilot) | finished=pilot | elapsed=00:43
  Logical evaluations: 2/2 (remaining limit) | 2/2 of budget cap (100.0%) remaining<=0 Global ETA~00:00
  Physical=2 Reused=0 | Distinct hardware groups=2
  Crashes=0 Recoveries=0 Golden rechecks=0 | Group recoveries=0 Timeouts=0 Recovery time=00:00
  Global Best Search ASR=8/8 (100.0%) Preservation=57/65 (87.7%) faults=1 feasible=True
```

### Arquivos da entrega

Implementação: `riftv/adaptive_campaign.py`, `riftv/adaptive_progress.py`,
`riftv/adaptive_protocol.py`, `riftv/adaptive_search.py`, `riftv/config.py` e
`riftv/targeted_metrics.py`. Testes: `tests/test_adaptive_resilience.py` e
`tests/test_adaptive_progress.py`. Utilitários: `scripts/check_adaptive_resilience_regression.py`,
`scripts/smoke_adaptive_resilience.py` e `scripts/demo_adaptive_progress.py`.
Configuração nova: `configs/registerfi_adaptive_resilient_com3.yaml`.
Documentação: este arquivo, `docs/adaptive_progress.md` e `README.md`.
Evidências: arquivos `validation/adaptive_resilience_*` e o diretório novo do
piloto. O diretório principal ficou apenas preparado/auditado para a nova busca.
As modificações anteriores do usuário em
`configs/registerfi_adaptive_com3_20261202.yaml` foram preservadas; a correção
posterior acrescentou os limites operacionais e mudou somente o diretório de saída.
