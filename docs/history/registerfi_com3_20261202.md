# Campanha RegisterFI dirigida no ESP32-C6 (COM3)

> Documento histórico. O fluxo recomendado atual está em [Adaptive RegisterFI consolidado](../adaptive_experiment.md).

Este documento descreve o protocolo historico com holdout. Para novas campanhas,
use [search + validacao independente](adaptive_independent_validation.md).
Os diretorios e resultados historicos nao devem ser migrados.

## Sequência e população

1. A SFI convencional em `configs/registerfi_sfi_seed_com3_20261202.yaml` amostra falhas individuais transientes por operador, com confiança 0,95, margem 0,05, prior 0,5 e semente 1337. A população tem 800 combinações e a amostra 570. Os resultados estatísticos ficam condicionados aos cinco registradores declarados; não representam todos os GPRs do RISC-V.
2. A população de descoberta usa `a7`, `a0`, `a1`, `t0`, `t1`. `sp` é excluído por seu papel na pilha, `gp` no acesso a dados globais e `ra` no fluxo de retorno. Os percentuais históricos de Crash + Critical não são taxas exclusivas de crash. Campanhas gerais de confiabilidade continuam podendo usar os demais registradores.
3. `adaptive-audit` confere hashes do CSV bruto, CSV classificado, YAML, modelo, subconjunto, firmware e lista amostrada; compara o domínio de registradores; exige cobertura de cada par falha × imagem; verifica referências golden. Sem essa proveniência, `search_ready` é falso.
4. A seleção de sementes exige evidência observada de aplicação integral em ao menos uma imagem com golden correto. Ranqueia ASR dirigida, preservação, disponibilidade, cobertura e observações válidas. Reserva 25% das 12 sementes para outros estratos operador/registrador, inclusive falhas sem sucesso individual 1 → 8. Usa somente resultados das imagens de busca.
5. Na versão multinível, beam search e cada semente aleatória usam o mesmo split, função de avaliação e teto de 90 grupos lógicos por método, incluindo indivíduos. O máximo de cardinalidade do YAML é 4. A referência tem teto próprio de 793; se não completar todos os grupos válidos, é declarada incompleta e não fornece distância ao ótimo. O cache não reduz os custos lógicos; custos físicos ficam separados. Veja [a política atual](adaptive_multilevel.md).
6. O holdout fica fechado até a escolha e o congelamento dos vencedores. `adaptive-evaluate` executa esses grupos nas imagens reservadas.

## Critério de escolha

Um grupo viável requer ao menos cinco imagens golden corretas da classe 1 e cinco de controle, disponibilidade ≥ 80% e cobertura de aplicação ≥ 80%. Entre viáveis, a ordem é ASR dirigida, preservação, menor número de flips, disponibilidade e cobertura. A parada padrão `budget` permite comparar preservação mesmo após ASR de 100%. As contagens e taxas individuais permanecem nos relatórios. Os limites de cinco observações evitam tratar 1/1 como evidência equivalente a 8/8; são critérios de viabilidade para este subconjunto de 100 imagens, não intervalos de confiança populacionais.

## Comandos PowerShell

Executar em uma pasta de saída nova ao repetir a campanha; `run` substitui a captura anterior no diretório configurado.

```powershell
Set-Location C:\Downloads\tinymlfi\framework_jose
$env:PATH = 'C:\Users\ronal\.platformio\penv\Scripts;' + $env:PATH
riftv configs/registerfi_sfi_seed_com3_20261202.yaml --step prepare --step build --step flash --step run --step analyze
riftv configs/registerfi_adaptive_com3_20261202.yaml --step adaptive-audit
riftv configs/registerfi_adaptive_com3_20261202.yaml --step prepare --step build --step flash
riftv configs/registerfi_adaptive_com3_20261202.yaml --step adaptive-search
riftv configs/registerfi_adaptive_com3_20261202.yaml --step adaptive-evaluate
```

Após `prepare` e `build` da SFI, o script `scripts/run_registerfi_com3_20261202.ps1` executa as etapas restantes e para se a auditoria bloquear a busca. O estado fica em `runs/registerfi_sfi_seed_com3_20261202_211731/workflow_status.json`.

## Referência observada no piloto

O piloto anterior em COM3 observou a falha única operador 3, slot 0, `a7` bit 7 com ASR 8/8, preservação 57/65 e disponibilidade 100%. O par `a7` bits 6 e 7 teve ASR 8/8, preservação 49/65 e disponibilidade 100%. A falha única vence nesse cenário. O piloto usou SFI histórica com proveniência incompleta e não demonstra superioridade da busca adaptativa. Os resultados da nova SFI, da comparação e do holdout devem ser lidos dos novos diretórios de execução, sem misturar esses contextos.

## Validação independente adicional

O YAML principal inclui 100 imagens de origem e 100 controles adicionais, em arquivo separado e no mesmo binário adaptativo. Veja [preparação, métricas pareadas e comandos](adaptive_independent_validation.md). A SFI original e o split 74/26 permanecem preservados; a validação só mede os vencedores congelados. O exemplo piloto de 36 avaliações fica em configs/registerfi_adaptive_pilot36.yaml.

O firmware com 300 imagens requer a tabela `firmware/partitions_singleapp_4mb.csv`,
selecionada por `firmware.partitions` no YAML principal. Ela amplia a aplicação
de 1 MB para 4.128.768 bytes dentro dos 4 MB de flash configurados. Depois de
uma falha por tamanho, repita `prepare`, `build` e `flash` da campanha adaptativa;
o upload padrão grava também a nova tabela de partições. Veja os detalhes em
[partição de flash](adaptive_independent_validation.md#partição-de-flash-do-esp32-c6).
