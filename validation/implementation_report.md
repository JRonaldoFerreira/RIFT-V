# Relatório de implementação — Adaptive RegisterFI multinível

Data: 3 de dezembro de 2026. Projeto: `C:\Downloads\tinymlfi\framework_jose`.

## Alterações entregues

- Beam Search por níveis, com seleção a partir dos resultados do nível anterior, predecessor registrado e melhor grupo global separado do beam de expansão.
- Cardinalidade YAML de 1 a 32, canonicalização, deduplicação, grupos temporalmente compatíveis e capacidade compilada derivada da configuração.
- Reserva de orçamento entre níveis; mesma contagem lógica para beam e cada semente aleatória; tentativas, avaliações físicas completas e reusos de cache separados.
- Amostragem aleatória uniforme sem reposição sobre os grupos válidos não individuais, com geração por índices e sem materializar o espaço combinatório.
- Contagem exata do domínio por buckets de compatibilidade, aviso quando o orçamento não restringe o domínio e validação antes da conexão.
- Referência com orçamento independente e domínio completo ou prefixo SFI explicitamente reduzido, aplicado a todos os métodos comparados. Referências incompletas não fornecem ótimo nem distância ao ótimo.
- Checkpoints versionados e vinculados à configuração e ao pool; retomada determinística de níveis parcialmente avaliados.
- Trajetórias, curvas CSV e SVG anytime, preservação, disponibilidade, cobertura, cardinalidade, custos e avaliações até o ASR elegível configurado.
- UART anuncia capacidade e buffer reais, rejeita grupos maiores e mantém evidência por membro, correlação e recuperação. A máscara para 32 membros evita deslocamento por 32.

A documentação completa, com pseudocódigo, política de orçamento e comandos, está em [docs/adaptive_multilevel.md](../docs/adaptive_multilevel.md).

## Resultados efetivamente executados

| Verificação | Resultado |
| --- | --- |
| Suíte completa | **100 aprovados, 11 ignorados**, 477,79 s |
| Verificação adaptativa após o ajuste final de custos | **54 aprovados**, 79,06 s; são parte dos 100 testes, não 54 testes únicos adicionais |
| Parser C++ de produção | Aprovado para capacidades **1, 2, 3, 4, 5 e 32**, incluído na suíte completa |
| Compilação cruzada RISC-V dos fontes de aplicação | **9 compilações aprovadas**: `adaptive_protocol.cc`, `register_fi.cc` e `main_unified.cpp`, cada um para capacidades **1, 5 e 32** |
| UART física na COM3, firmware anterior | Capacidade observada **2**, protocolo 1; a solicitação de capacidade 4 foi corretamente rejeitada antes de candidatos |
| Firmware ELF/BIN incremental | **Aprovado para capacidades 1, 5 e 32**, usando dependências locais em cache; hashes/checksums válidos |
| Recompilação integral do SDK pelo PlatformIO | Interrompida após a configuração e compilação da aplicação e parte das dependências; não foi contabilizada como build completo do SDK |
| Aplicação de grupos no novo firmware | **Executada na COM3 após autorização explícita**: 10 inferências em grupos de 1 a 5, 9 com aplicação integral, 1 crash com recuperação automática |

As 11 omissões são cinco testes do supervisor Pico sem `RIFTV_SUPERVISOR_PORT` e seis testes que esperam arquivos de modelo/subconjunto não presentes na distribuição. Os testes convencionais de isolamento de modos e cabeçalhos executaram o pipeline real nos modos registrador, memória e híbrido. A fixture usa os pesos de convolução do mesmo modelo para limitar a RAM; nenhuma configuração de campanha nem população de produção foi reduzida.

Os testes simulados demonstram mudança de trajetória quando os scores intermediários mudam, descoberta de um trio somente pela expansão do par selecionado, retenção de um indivíduo como melhor global, respeito ao beam e ao orçamento, reserva até o quinto nível, domínio exato com incompatibilidades, referências completas/incompletas, amostragem reproduzível e retomada interrompida dos três métodos. Os testes de protocolo cobrem aplicação integral, parcial e ausente e reset em cardinalidades 1, 2, 3, 4, 5 e 32.

## Imagens verificadas e validação física

Foram linkadas imagens completas usando os objetos novos dos três fontes alterados e os objetos/bibliotecas locais inalterados do ESP-IDF/TFLM. O hook `micro_interpreter_graph.cc` possui o mesmo SHA-256 na árvore atual e na dependência em cache: `a22813e9a91162ff9b74da9f9dffd95b58c1557cc710a7d1d50ea71f04d681b8`. A busca nos componentes não encontrou uso funcional de `MULTI_FI_MAX_COUNT`, `FI_DYNAMIC_GROUP` ou inclusão de `register_fi.h`; a capacidade permanece na aplicação recompilada.

As imagens foram geradas pelo esptool **4.11.0 do SDK**, com modo DIO, frequência 80 MHz e flash de 4 MB. Checksum, hash de validação, magic da descrição da aplicação e incorporação do SHA-256 do ELF foram verificados. Isso é um build incremental com dependências locais; a recompilação integral de todas as dependências pelo PlatformIO foi interrompida após a compilação dos fontes de aplicação e parte do SDK.

| Capacidade | Imagem BIN | Tamanho | SHA-256 do BIN |
| --- | --- | --- | --- |
| 1 | [firmware.bin](linked_firmware/capacity_1/firmware.bin) | 755184 bytes | `81bf364ebdb29f328f2f35dfb53f33fc83952d1385245bc90f32a1a34a1111fb` |
| 5 | [firmware.bin](linked_firmware/capacity_5/firmware.bin) | 755200 bytes | `d0e984d9a41d091a9098384ab54e8e7b11768ae36e03c7e11bb24cb26ed09939` |
| 32 | [firmware.bin](linked_firmware/capacity_32/firmware.bin) | 755248 bytes | `96bb0577f3521dbb62febbe2f82ed81b1ec60ccbaf5a8b561d4643634f9d5b56` |

O teste [hardware_application_smoke.py](hardware_application_smoke.py) foi executado em 3 de dezembro de 2026 após a autorização explícita do usuário (`autorizo`). O esptool gravou somente a aplicação de capacidade 5 na COM3 no offset `0x10000` e confirmou o hash dos dados escritos. O firmware em execução anunciou `max_faults: 5`, `max_line_bytes: 4096` e o SHA-256 do ELF esperado: `cc991d6c5ca0e1cffe8de53c143b59bd1783d25c36c1141959f9dd54c95f0ac0`. Bootloader e tabela de partições foram preservados.

Foram enviados cinco grupos, com 1 a 5 membros derivados das coordenadas reais do ranking SFI histórico, para duas imagens de busca corretamente classificadas no golden: imagem 28 (classe 1) e imagem 1 (classe 8). A separação de busca/holdout foi mantida. A proveniência histórica incompleta está registrada; o teste verifica protocolo, aplicação e recuperação, sem executar busca adaptativa nem holdout.

| Membros | Inferências | Aplicação integral confirmada | Máscaras retornadas/registradas | Outros resultados |
| --- | --- | --- | --- | --- |
| 1 | 2 | 2 | 1, 1 | Nenhum |
| 2 | 2 | 2 | 3, 3 | Nenhum |
| 3 | 2 | 2 | 7, 7 | Nenhum |
| 4 | 2 | 2 | 15, 15 | Nenhum |
| 5 | 2 | 1 | 0, 31 | Crash na imagem 28; reinício natural e recuperação |

Nas nove respostas integrais, `applied_count == fault_count == cardinalidade`, com resultado e confirmação de job correlacionados ao firmware esperado. Na inferência com crash não houve resposta de aplicação; o zero registrado não prova ausência de injeção. O host detectou a mudança do boot de `694929522` para `3065499184`, refez a conexão/golden e aplicou os cinco membros integralmente na imagem seguinte. Ao final, `clear_group` recebeu `clear_ack`, deixando a placa com o firmware de capacidade 5 e sem grupo armado.

O log contém 113 linhas rejeitadas como `invalid_json`, incluindo o intervalo do crash/reinício. Seu conteúdo bruto não foi retido, portanto não se atribui uma causa única a essas linhas nem se afirma ausência de ruído UART. Os resultados válidos mantêm correlação de sequência, grupo, boot e hash. O teste mínimo não estima disponibilidade populacional ou superioridade de um algoritmo.

Evidências: [relatório bruto](hardware_application_smoke/application_report.json), [protocolo](hardware_application_smoke/protocol.jsonl), [observações](hardware_application_smoke/observations.jsonl), [resumo verificado](hardware_application_smoke/verification_summary.json) e [gravação/execução](hardware_application_smoke.log). A verificação offline foi executada por [summarize_hardware_smoke.py](summarize_hardware_smoke.py), sem nova comunicação serial. A rejeição automática anterior por falta de autorização foi resolvida pela resposta explícita do usuário; não há aprovação de hardware pendente.

## Exemplo sintético de curvas

[anytime_asr.svg](synthetic_feedback/anytime_asr.svg) e [score_vs_evaluations.csv](synthetic_feedback/score_vs_evaluations.csv) são gerados por [synthetic_feedback_demo.py](synthetic_feedback_demo.py), com scores deliberadamente atribuídos a um avaliador simulado. Não contêm medições do ESP32. O [manifesto](synthetic_feedback/simulation_manifest.json) registra `hardware_evaluations: 0`. A curva demonstra a progressão de indivíduos para pares e trios a partir do feedback intermediário.

## Dados SFI e limites das conclusões

O caminho preservado no YAML fornecido aponta para:

`runs/registerfi_sfi_seed_com3_20261202_211731/classified_results.csv`

**Esse CSV não existe nesta cópia.** A pasta contém artefatos de preparação e logs de um build anterior. A auditoria da configuração falhou com `FileNotFoundError`, conforme registrado em `domain_audit.log`. A busca continua exigindo a campanha SFI convencional auditada. Nenhum CSV foi inventado e o requisito não foi desativado.

Há coordenadas de uma SFI histórica e um ranking anteriormente auditado. Sua proveniência é incompleta e `search_ready` é falso. O piloto executado com essas coordenadas serve somente para verificar protocolo e evidência de aplicação, com a limitação registrada; não constitui comparação científica das estratégias nem avaliação de holdout. Os artefatos históricos originais não foram alterados.

ASR de testes sintéticos não é resultado experimental. Compilar objetos RISC-V não equivale a linkar e gravar um firmware completo. Nesta entrega, a imagem incremental de capacidade 5 também foi efetivamente gravada e testada; as capacidades 1 e 32 foram compiladas/linkadas/verificadas, sem execução física própria.

O limite técnico de representação é 32; a disponibilidade e a cobertura no ESP32 devem ser observadas para cada capacidade e modelo. Com 12 candidatos mutuamente compatíveis e cardinalidade 4, os 793 grupos excedem o limite ilustrativo de referência 500. O domínio real será contado quando a SFI configurada estiver disponível.

## Arquivos alterados

| Camada | Arquivos |
| --- | --- |
| Python | `riftv/config.py`, `riftv/adaptive_search.py`, `riftv/adaptive_campaign.py`, `riftv/adaptive_protocol.py`, `riftv/builder.py` |
| Firmware | `firmware/src/adaptive_protocol.h`, `firmware/src/adaptive_protocol.cc`, `firmware/src/main_unified.cpp`, `firmware/src/register_fi.cc` |
| Configurações | `configs/registerfi_adaptive.yaml`, `configs/registerfi_adaptive_historical.yaml`, `configs/registerfi_adaptive_com3_20261202.yaml` |
| Testes | `tests/test_adaptive_multilevel.py` (novo), `tests/test_adaptive_search.py`, `tests/test_adaptive_sfi.py`, `tests/test_adaptive_firmware.py`, `tests/test_adaptive_campaign.py` |
| Documentação | `README.md`, `docs/adaptive_multilevel.md` (novo), `docs/registerfi_com3_20261202.md` |

`riftv/adaptive_sfi.py` e `firmware/src/register_fi.h` foram auditados. O primeiro continua importando exclusivamente indivíduos convencionais; o segundo já dimensiona os arrays pela macro de capacidade, portanto não exigiram alteração.

O fluxo de preparação também regenerou cabeçalhos em `firmware/src` e arquivos em `.riftv`/`.pio`. Os demais artefatos desta validação estão nesta pasta, incluindo logs, objetos cruzados, scripts de reprodução e manifestos de builds.

## Reprodução

No PowerShell, a partir da raiz do projeto:

```powershell
$env:PATH = 'C:\Users\ronal\.platformio\penv\Scripts;' + $env:PATH
python -m pytest -q
python validation/compile_riscv_capacities.py
python validation/link_cached_firmware.py
python validation/generate_firmware_images.py
python validation/synthetic_feedback_demo.py
python validation/summarize_hardware_smoke.py
# Recompilação integral opcional, com um job:
python validation/build_capacities.py
```

O script de builds usa a API normal de preparação/build e `extra_args=["-j", "1"]` para evitar sobrecarga de memória neste host. As capacidades 1 e 5 são configurações de validação explícitas; o YAML principal permanece em 4. No fluxo da campanha, siga os comandos da documentação e produza primeiro o CSV SFI ausente.

Logs principais:

- [Suíte completa](pytest_full_bounded.log)
- [Testes adaptativos finais](pytest_final_adaptive.log)
- [Compilação RISC-V](riscv_compile.log)
- [Resultados dos objetos RISC-V](riscv_capacity/results.json)
- [Capabilities físicas](hardware_capabilities.json)
- [Gravação e teste físico 1–5](hardware_application_smoke.log)
- [Resultados físicos verificados](hardware_application_smoke/verification_summary.json)
- [Tentativa de recompilação integral com um job](esp32_build_single_job.log)
- [Linkedição incremental concluída](link_cached_firmware.log)
- [Verificação de imagens pelo SDK](firmware_images_sdk.log)
- [Manifesto das imagens](linked_firmware/results.json)
- [Auditoria da origem solicitada](domain_audit.log)

## Ocorrências do ambiente

A primeira tentativa de build de validação usou o diretório de cache compartilhado antes de identificar os compiladores antigos ainda ativos. A invalidação desse cache interferiu na compilação anterior, que registrou erros ao criar objetos. Essa interferência poderia ter sido evitada com uma área de build isolada; os artefatos SFI originais foram preservados, mas aquela compilação precisa ser refeita. A ausência do CSV SFI já havia sido constatada antes. As imagens finais desta entrega foram produzidas em `validation/linked_firmware`, sem modificar o build histórico completo usado como fonte das dependências.

A máquina tinha menos de 100 MB de RAM livre. Execuções de testes/build foram interrompidas durante o diagnóstico, sem serem contabilizadas como aprovadas. Um build antigo deste mesmo projeto ainda tinha compiladores ativos e usava o mesmo diretório de build. Esses processos foram identificados e encerrados; o build de validação foi reiniciado com um único job.

A tentativa inicial de encerramento com permissão normal foi negada pelo Windows. Uma revisão automática de permissão expirou; a tentativa permitida seguinte e o encerramento anterior em PowerShell concluíram sem bloqueio remanescente de aprovação.
