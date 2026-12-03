# Entrega: validação independente do Adaptive RegisterFI

Data: 3 de dezembro de 2026.

Implementados dataset adicional auditável, comparação pareada com `best_single`,
relatórios e gráficos por fase, orçamento heurístico padrão de 90, referência
principal de 793 e exemplo piloto de 36. O código da auditoria SFI não foi alterado.

## Verificação efetivamente executada

| Verificação | Resultado | Evidência |
| --- | --- | --- |
| Suíte Python completa | **114 aprovados, 11 ignorados**, 9 avisos, 224,41 s | [log](pytest_independent_validation_full.log) |
| Verificação final dos gráficos e análise pareada | **5 aprovados**, 5,39 s, após explicitar pontos percentuais nas figuras | [log](pytest_paired_final.log) |
| Testes direcionados iniciais | 12 aprovados + 52 aprovados, antes dos últimos três testes acrescentados | saídas registradas na sessão; a suíte completa acima inclui a versão final |
| Preparação do dataset real | 100 imagens de origem + 100 controles | [manifesto](../models/mnist_independent_validation.manifest.json) |
| Correspondência do dataset original | 100/100 imagens correspondem ao MNIST de teste nos IDs originais | verificação offline por hashes canônicos |
| Independência | zero IDs e zero hashes de conteúdo compartilhados | preparação, validação em execução e testes |
| Compilação cruzada RV32 | três objetos aprovados, 300 imagens, capacidade quatro | [resultados](independent_validation_compile/results.json), [log](compile_independent_validation.log) |
| Exemplo pareado | 4/10 versus 8/10, ganho 40 p.p., novos 5, perdidos 1 | [CSV](paired_validation_synthetic/paired_comparison_summary.csv) |
| Hardware | nenhuma execução, gravação ou comunicação serial nesta entrega | campanha real não executada |

Os 11 testes ignorados correspondem aos testes físicos do supervisor sem porta
configurada e aos testes legados que dependem do alias de dataset ausente
`models/mnist_subset.npz`. Os testes novos usam o dataset original existente ou
fixtures isoladas; não criam esse alias nem alteram os dados SFI.

A compilação cruzada usou os headers preparados numa pasta própria e o compilador
e headers SDK já disponíveis. Foram compilados `main_unified.cpp`,
`adaptive_protocol.cc` e `register_fi.cc`. Isso verifica geração de objetos RISC-V;
não é linkedição de uma imagem completa, verificação de partições, gravação ou
validação física. O log registra as mensagens de preparação em stderr com a
formatação do PowerShell; o processo terminou com código zero e os três resultados
de compilação também são zero. Nenhum cache de build SFI foi limpo ou reescrito.

O dataset preparado tem forma 200×32×32×1, float32. Os controles incluem a classe
0 com 12 imagens e as classes 2–9 com 11 cada. A classe de origem é 1 e a de destino
é 8 por configuração. A quantidade golden correta ainda depende da execução real;
não foi atribuída uma contagem fictícia. O NPZ original preserva o SHA256
`e145eb0fb005f09eb4d84109984fea51cdef4fb6be11cca407fa90196602903f`.

## Artefatos entregues

- [Dataset adicional](../models/mnist_independent_validation.npz) e
  [manifesto](../models/mnist_independent_validation.manifest.json).
- [Configuração principal COM3](../configs/registerfi_adaptive_com3_20261202.yaml),
  [exemplo genérico](../configs/registerfi_adaptive.yaml) e
  [piloto de 36 avaliações](../configs/registerfi_adaptive_pilot36.yaml).
- [Preparação reproduzível](../riftv/adaptive_validation.py), executável com
  `python -m riftv.adaptive_validation`.
- [Demonstração sintética reproduzível](paired_validation_demo.py), com
  [manifesto explícito](paired_validation_synthetic/simulation_manifest.json),
  [relatório](paired_validation_synthetic/validation_report.json),
  [comparação por imagem](paired_validation_synthetic/paired_image_comparison.csv),
  [resumo](paired_validation_synthetic/paired_comparison_summary.csv) e
  [JSON](paired_validation_synthetic/paired_comparison.json).
- Figuras sintéticas: [ASR individual/grupo](paired_validation_synthetic/asr_by_method.svg),
  [categorias pareadas](paired_validation_synthetic/paired_outcomes.svg),
  [ganho de ASR](paired_validation_synthetic/asr_gain_by_method.svg) e
  [ASR por fase](paired_validation_synthetic/asr_by_phase.svg). O exemplo tem
  somente a fase sintética de validação; a campanha gera as três fases reais.
- [Script de compilação isolada](compile_independent_validation.py) e seus
  objetos, hashes e headers em `independent_validation_compile/`.
- [Métricas, comandos e limites da análise](../docs/adaptive_independent_validation.md).

Os gráficos e ASRs do exemplo são **sintéticos**, com resultados atribuídos
deliberadamente para verificar a análise. Não demonstram ganho experimental no
ESP32. A execução real produzirá os mesmos formatos a partir das observações UART.
As figuras também foram renderizadas em PNG para inspeção visual. O gráfico de
ganho usa explicitamente a unidade `pp`, tanto nos valores quanto no eixo.

## Arquivos modificados ou acrescentados nesta tarefa

| Área | Arquivos |
| --- | --- |
| Configuração e preparação | `riftv/config.py`, `riftv/experiment.py`, `riftv/adaptive_validation.py` (novo) |
| Busca e análise | `riftv/adaptive_search.py`, `riftv/adaptive_campaign.py`, `riftv/paired_comparison.py` (novo) |
| Firmware | `firmware/src/main_unified.cpp` |
| YAML | `configs/registerfi_adaptive.yaml`, `configs/registerfi_adaptive_com3_20261202.yaml`, `configs/registerfi_adaptive_pilot36.yaml` (novo) |
| Workflow | `scripts/run_registerfi_com3_20261202.ps1` (diretório adaptativo atualizado) |
| Testes | `tests/test_adaptive_multilevel.py`, `tests/test_independent_validation.py` (novo), `tests/test_paired_comparison.py` (novo) |
| Documentação | `README.md`, `docs/adaptive_multilevel.md`, `docs/registerfi_com3_20261202.md`, `docs/adaptive_independent_validation.md` (novo), este relatório |
| Dados e reprodução | NPZ e manifesto adicionais em `models/`; scripts, logs e exemplos de validação listados acima |

Os arquivos não rastreados que já existiam antes desta tarefa foram preservados.
O modelo, o NPZ original, o YAML SFI e os artefatos da campanha SFI não aparecem
no diff desta alteração.

## Limites e próxima execução

O CSV `runs/registerfi_sfi_seed_com3_20261202_211731/classified_results.csv` estava
ausente na inspeção. A busca continua exigindo a conclusão e auditoria dessa
campanha; o requisito não foi desativado e nenhuma SFI substituta foi criada.
Após sua conclusão, os comandos da documentação preparam e gravam um único
binário adaptativo para busca, holdout original e validação adicional. A COM3
precisa estar liberada pela campanha em andamento.

A verificação do build completo, da partição e do uso de RAM foi concluída na
correção registrada abaixo. A generalização e o ganho científico continuam dependendo
das medições físicas. Os p-valores são exploratórios, sem ajuste de multiplicidade;
o intervalo bootstrap é descritivo e pode degenerar. Retomadas adaptativas com
outro contexto, código ou configuração devem usar um novo diretório; a SFI
original pode ser reaproveitada com seus hashes intactos.

## Correção da partição e build completo (03/12/2026)

A campanha com 300 imagens excedia a partição padrão de aplicação de 1 MB.
O YAML COM3 agora seleciona `firmware/partitions_singleapp_4mb.csv` por meio de
`firmware.partitions`. O builder transmite o CSV ao PlatformIO e ao ESP-IDF,
verifica sua existência e invalida o cache quando seu caminho ou conteúdo muda.
O padrão das campanhas que não configuram esse campo é preservado.

O build real ESP32-C6 terminou com `[SUCCESS]`, incluindo bootloader, tabela de
partições, linkedição, verificador de tamanho e imagem final:

| Medida | Resultado |
| --- | --- |
| Flash da aplicação | 1.603.936 / 4.128.768 bytes (38,8%) |
| RAM estática | 20.828 / 327.680 bytes (6,4%) |
| Imagens compiladas | 300 |
| Testes direcionados | 13 aprovados; 2 avisos sobre orçamento sintético |
| Auditoria SFI | `search_ready: true`, sem bloqueadores |

A ferramenta oficial `gen_esp32part.py` validou a tabela binária gerada. NVS e
PHY mantêm seus offsets; a aplicação começa em `0x10000` e termina no limite de
4 MB. A preparação da campanha foi recriada no destino configurado após esse
diretório deixar de estar presente. Os hashes de todos os headers recriados
coincidiram com os usados no build. O modelo e o subconjunto original conferem
com o manifesto SFI; os hashes de identidade também foram encontrados no binário.

Os arquivos `firmware.bin`, `firmware.elf`, `bootloader.bin` e `partitions.bin`
estão arquivados em `runs/adaptive_register_com3_validation90_20261203/`.
Os hashes, tamanhos e verificações estão em `validation/partition_fix_report.json`,
também copiado para a campanha. Logs: `validation/partition_fix_build.log` e
`validation/partition_fix_tests.log`. A suíte completa foi interrompida após
43 testes para priorizar a compilação sob pressão de memória; os 13 testes
direcionados foram concluídos novamente após o último ajuste do builder.

Para gravar a imagem e a nova tabela, execute a etapa `flash` padrão. Este
registro confirma a compilação; novas medições físicas não foram executadas.
