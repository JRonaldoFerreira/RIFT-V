# Adaptive RegisterFI V3 — revisão metodológica

> Documento histórico. O fluxo recomendado atual está em [Adaptive RegisterFI consolidado](../adaptive_experiment.md).

Implementação no checkout `framework_jose`, em 06/12/2026. O objetivo é investigar interações entre falhas transientes na LeNet-5 INT8/MNIST, na ESP32-C6 própria. Nenhuma melhoria de ASR em hardware é afirmada. As campanhas antigas foram preservadas; não foram iniciadas campanhas longas nem gravado firmware na placa.

## Auditoria anterior à mudança da busca

Foram lidos o prompt, código Python, hooks RegisterFI, protocolo C++, testes, YAMLs e artefatos das campanhas `adaptive_{3_to_1,7_to_1,4_to_0}_search_validation_v2`. O arquivo `firmware/src/mnist_subset.h` já estava modificado e havia resultados locais não rastreados; eles não foram revertidos.

| Observação do prompt | Evidência no checkout e interpretação |
| --- | --- |
| Mesmo operador e slot | Confirmada em `AdaptiveConfig.validate`, `canonical_group`, `GroupDomain`, expansões, cliente e parser C++. Continua sendo o domínio padrão. |
| Pool depende do indivíduo na SFI | Confirmada, mas não era exclusivamente um ranking dos melhores: já havia `exploration_fraction` e reserva de pares no modo balanceado. Foi acrescentada uma política estratificada explícita. |
| ASR discreta | Confirmada. O protocolo anterior exportava classificação e top1; não disponibilizava os dez valores INT8. |
| Beam estreita | Largura 4 nos três YAMLs examinados. Isso é uma escolha metodológica; isoladamente não demonstra perda de uma combinação superior. |
| Ordem lexicográfica | Confirmado `sorted(expansions.items())` antes da quota. Preservado como comparador histórico `beam`; `diverse` usa seleção por contextos com semente. |
| Orçamento incompleto | Beam: **49/90** em 3→1, **90/90** em 7→1, **67/90** em 4→0. Random: 90/90 nas três. A parada era `max_group_size` nos dois casos incompletos. |
| 73,68% versus 28,95% | Confirmados **0,7368421053** e **0,2894736842** para a mesma coordenada `(op=12,slot=0,slots=1,reg=10,bit=13)` em 7→1. O melhor indivíduo adaptativo é outra falha; não foi usado para substituir essa comparação. |
| Bitmap não garante equivalência | Confirmado: o bit indica alteração aplicada pelo mecanismo, sem indicar instrução interrompida, valor original do registrador ou latência exata da ISR. |

**Divergência adicional:** o checkout já admitia capacidade dinâmica de **1 a 32 membros**, embora o prompt descreva campanhas de até quatro. Essa capacidade intraoperador foi preservada. O novo domínio interoperadores admite somente dois membros.

As identidades ELF adaptativas antigas são distintas: 3→1 `8891fdaf11a9a67ce9e211f65f0ac76dba105ce405b1419c8785e914d4dc7b52`; 7→1 `ec05a6a434599ffb351e8fe40d71dff5da064f4fe85a245940b98173454e7606`; 4→0 `ea69dd41c9ccd246d0919e79d6b6431053fb0a85b27ea2e1dedf74cd9b0aabf4`. SHA256 do `.bin` e identidade ELF anunciada pelo ESP-IDF são medidas diferentes e têm campos distintos no relatório.

Ambos os caminhos já recriavam o interpretador para cada inferência com falha, usando a mesma arena. A versão adaptativa também recria o interpretador golden; essa construção não deve ser presumida equivalente entre builds diferentes. Perfis são recalibrados em uma passagem golden real e podem ser restaurados pelo mecanismo existente após reinício. Modalidade, hashes de modelo/imagens, IDs, elegibilidade, perfis e identidade do firmware continuam auditados.

No código atual, o backend é `ESP_TIMER_ISR`, com atraso mínimo de **25 µs** e guarda de **8 µs**. A posição usa o centro do slot na duração média do operador, com limites mínimo/guarda. Esses parâmetros não certificam a latência de despacho observada; o diagnóstico registra o atraso solicitado e os perfis, enquanto a latência efetiva continua sendo uma hipótese HIL.

## M1 — equivalência e repetibilidade

Foi encontrado e corrigido um defeito semântico: com `compute_delay_us()==0`, o caminho de grupos podia converter qualquer slot em atraso mínimo. O caminho individual só autoriza esse fallback para slot zero. Agora um membro de slot posterior sem perfil válido não é aplicado, produzindo bitmap parcial/zero. Isso reduz uma inconsistência real, mas não explica automaticamente a divergência histórica, cujas campanhas usavam slot zero.

`run_dynamic` aceita opcionalmente `injection_path: static_single`. Apenas singletons são permitidos nesse diagnóstico. Dentro do **mesmo binário**, a configuração temporária é executada pelo caminho individual de `register_fi_begin_inference`; a lista compilada é restaurada em seguida. O outro braço usa o caminho de grupos. Imagens, modelo, perfis, temporizador, arena e alocação de interpretador são compartilhados. A equivalência investigada é entre caminhos no binário V3, não identidade com código de máquina de um firmware antigo.

O cliente exige capacidade negociada e confirmação do caminho. O programa `python -m riftv.adaptive_diagnostics` alterna a ordem dos braços entre repetições e grava cada tentativa antes de prosseguir. Produz:

- `diagnostic_observations.jsonl`: evidência bruta, identidade, imagem e repetição.
- `injection_equivalence.csv`: diferenças de classificação apenas quando ambos os resultados estão disponíveis; disponibilidade, aplicação completa, atraso e tempos em colunas próprias.
- `repeatability_report.csv`: uma linha por coordenada/imagem/caminho, contagem de repetições, predições distintas e média/desvio padrão do tempo. `independent_images=1`.
- `injection_diagnostics.json`: capacidades, perfis, identidade, pareamento e interpretação.

`device_execution_us` inclui alocação e captura; `device_invoke_us` mede o intervalo de `Invoke`. Ambos excluem transmissão JSON. Um crash pode deixar observações sem medida de duração. O braço individual usa `injection_status` como evidência de aplicação; o braço dinâmico usa bitmap por membro. Essa diferença fica explicitada.

`scripts/audit_adaptive_v3_artifacts.py` gera esses três relatórios também a partir dos **artefatos históricos**, em `validation/adaptive_v3_audit/<campanha>/`. Essa análise não é uma nova execução HIL, não acrescenta repetições inexistentes, não possui tempos individuais antigos ausentes e não demonstra equivalência temporal. O resumo e a inspeção do tensor do FlatBuffer estão em `repository_audit.json`.

O teste C++ nativo executa `register_fi.cc` de produção com frame e timer simulados: compara o XOR e atraso dos caminhos individuais, testa dois operadores, aplicação parcial, limpeza por operador, reset do bitmap por inferência e regressão do slot sem perfil. Não simula latência, ABI real ou registradores vivos da ESP32.

## M2 — saídas INT8 opcionais

`adaptive.output_vector: true` negocia `set_diagnostics`; o padrão é `false`. Firmware antigo permanece utilizável quando a opção está desligada. Não foi aplicado softmax adicional. O script de auditoria inspeciona o operador final e a quantização do arquivo de modelo, em vez de inferir semântica pelo nome `top1_prob`.

O FlatBuffer local foi verificado: saída `[1,10]`, tipo INT8 (código 9), operador final Softmax (código 25), escala `0.00390625` (=1/256) e zero point `-128`.

A captura guarda os dez bytes INT8 originais, escala e zero point **depois de Invoke**, fora da ISR. Um novo trabalho invalida o snapshot anterior, inclusive quando a alocação/invocação falha. O host rejeita tamanho diferente de dez, valores fora de INT8, escala não positiva/não finita, zero point inválido e quantização divergente da referência.

Golden fica em `golden.json`/`golden_outputs.csv`. Observações com falha incluem `output_int8`, quantização e os campos `golden_output_*` em JSONL/CSV. O exportador UART também preserva os campos opcionais quando presentes. O cliente restaura a opção após recuperação.

Descritores por imagem: distância L1 em unidades INT8, L2 desquantizada, variação da saída da classe original, variação de sua margem contra a melhor concorrente, variação da margem top1/top2, alteração de vetor sem troca de classe e troca efetiva de classe. As médias/frequências informam seu número de pares disponíveis. Falhas sem vetor não são tratadas como distância zero. **ASR integral continua sendo a métrica principal e a ordenação não usa esses descritores.**

`output_overhead.json` registra bytes efetivamente recebidos nas linhas com vetor, tamanho dos campos opcionais recodificados pelo host, estimativa UART 8N1 e tempo de cópia observado. O snapshot possui **24 bytes nominais** de dados globais (dez INT8, enable/count, escala, zero point e tempo de captura); a medida de Invoke acrescenta oito bytes no modo dinâmico. Alinhamento, código de serialização e estruturas do host são custos adicionais. O limite conservador do vetor é 51 caracteres (`[-128,...]`); metadados aumentam esse total. A 460800 baud, 100 bytes adicionais correspondem a aproximadamente 2,17 ms em UART 8N1; USB/JTAG possui transporte diferente.

O tempo reportado de cópia não mede toda a perturbação da instrumentação. **Overhead físico de tempo, padding de memória/flash e diferenças habilitado/desabilitado precisam de compilação completa e ensaio pareado na placa.** Não foram inventados números de hardware para esses itens.

A inspeção dos símbolos dos objetos RISC-V confirmou **24 bytes** para o snapshot e **8 bytes** para a medida de Invoke (`validation/v3_output_symbol_sizes.txt`). São globais do binário adaptativo e ocupam memória mesmo com exportação desligada. Com a quantização verificada, o cálculo do formato serializado acrescenta **109–148 bytes por vetor**, conforme valores e número de dígitos do tempo de captura: **2,37–3,21 ms estimados** em UART 8N1 a 460800 baud. `validation/v3_output_overhead_static.json` explicita que isso é cálculo determinístico do payload, não tempo medido na placa.

## M3 — domínios explícitos

| `combination_domain` | Grupos válidos | Contagem |
| --- | --- | --- |
| `intra_operator` (padrão) | Mesmo `(op,slot,slots)`, membros distintos | soma de `C(n_contexto,k)` |
| `inter_operator` (experimental) | Singletons e pares de operadores distintos; cada membro mantém seu slot | `N` singletons e soma de `n_op_i*n_op_j` para `i<j` |

Interoperadores exige `same_operator_and_slot: false`, `max_group_size <= 2` e falhas transientes. Grupos de dois membros no mesmo operador continuam pertencendo ao domínio intraoperador. Não se habilitou mistura de slots no mesmo operador. Registradores estruturais excluídos continuam excluídos.

O firmware já construía a união da máscara de operadores, associava cada aplicação à posição original no grupo, acumulava `applied_mask` e limpava os eventos do operador sem apagar o acumulado da inferência. O novo domínio usa essa infraestrutura. Parser e cliente rejeitam domínios desconhecidos, pares inválidos, duplicatas e capacidade insuficiente. O cliente exige `inter_operator_pairs`; firmware permanente não anuncia suporte.

Enumeração, contagem, unranking e Random Search usam o mesmo domínio. A amostragem é uniforme sem reposição nos grupos não individuais, sem materializar todo o espaço. O domínio escolhido fica no manifesto, nos scores e em `search_domain.json`. Singletons podem servir aos dois experimentos, mas os contextos das campanhas continuam separados.

**HIL pendente:** confirmar dois membros em operadores reais e imagens diversas, incluindo aplicação parcial e repetição após reinício. Não ampliar para três/quatro interoperadores sem novos testes de integração e revisão explícita do protocolo/configuração.

## M4 — metodologia revisada

`adaptive.search_methods` aceita `beam` e `diverse`; o padrão mantém somente `beam`. Random Search continua sendo executada pelas sementes configuradas; enumeração exaustiva continua opcional.

- `beam`: comparador histórico, largura `beam_width`, expansões lexicográficas e política de quotas original explicitamente identificadas. Pode terminar com orçamento restante.
- `diverse`: metade da retenção privilegia o score; as demais vagas percorrem contextos `(op,slot,slots,reg)` com semente fixa. A largura é `diverse_beam_width`. As propostas incluem expansões e uma amostra independente do domínio na cardinalidade corrente. Assim, indivíduos fracos podem entrar em combinações sem terem sobrevivido como pais.
- Quando há mais propostas que quota, `diverse` usa rodízio de contextos com ordem e escolhas reproduzíveis. A assinatura serve à identidade/deduplicação, não à prioridade implícita.
- Quotas não usadas passam aos níveis posteriores; ao fim, grupos válidos ainda não avaliados são amostrados com semente fixa até esgotar orçamento/domínio. A quota original fica persistida, inclusive na retomada durante o preenchimento final.

O pool SFI padrão continua `pool_policy: legacy`; foi corrigida a atualização do conjunto de contextos já representados no ramo de exploração. `pool_policy: stratified` preserva o primeiro indivíduo do ranking e escolhe os demais por contextos com semente. A SFI continua sendo exigida e apenas configurações com evidência de aplicação são elegíveis. Mudar o pool muda o espaço de busca: o YAML `stratified_pool` é uma ablação distinta, não uma comparação isolada dos algoritmos.

Checkpoints, escrita atômica, recuperação, logs e cache foram mantidos. A V3 altera semântica; seus hashes **não** foram adicionados às exceções históricas de patches apenas de apresentação/armazenamento. Retome runs V3 com contexto idêntico. Para preservar o significado de runs antigos, use novos diretórios para V3; não copie checkpoints/observações antigos para dentro deles.

`checkpoint.json`, trajetória, candidatos e `comparison.json` separam grupos gerados, descartados/não avaliados, avaliações lógicas, cache, grupos fisicamente executados, inferências despachadas, tempo, saldo, quotas e motivo de parada. O total físico da campanha é contado também pelo protocolo, incluindo tentativas interrompidas; um cache hit nunca é contabilizado como nova inferência física.

## M5 — comparação controlada preparada

Os YAMLs em `configs/adaptive_v3` reutilizam o mesmo modelo, desenvolvimento e SFI auditada. `original_vs_diverse` executa os dois métodos e Random no mesmo contexto, com orçamento lógico de 90 grupos por método, mesmos denominadores golden, aplicação completa, indisponibilidade e política de crashes. O cache compartilhado entrega a mesma observação para grupos coincidentes; os métodos não constituem replicações independentes. Custos físicos atribuídos por método dependem da ordem de execução. Para estudar variabilidade ou custo sem cache aquecido, use novas campanhas/diretórios predefinidos e reporte essa diferença.

`reduced_exhaustive` congela o mesmo prefixo SFI de oito candidatos para todos os métodos, cardinalidade máxima dois e orçamento 36. A referência só é tratada como exaustiva/ótima se todo o domínio tiver sido avaliado completamente. `inter_operator_pairs` prepara o domínio experimental; `stratified_pool` altera o pool; `injection_diagnostic` mantém vetores desligados para a comparação inicial de caminhos.

`cardinality_comparison.csv` distingue **exatamente k** de **até k** para cada método, com melhor indivíduo independente, cobertura do espaço, ASR, preservação, disponibilidade, aplicação e descritores de saída. Vencedores por método/cardinalidade e seus componentes são congelados antes da validação. Relatórios pareados existentes foram mantidos; `component_image_interactions.csv` acrescenta amplificação (grupo consegue a transição e nenhum componente consegue), atenuação (algum componente consegue e o grupo não), efeitos compartilhados e pares indisponíveis/parciais. Essas categorias são descritivas, não provas causais de sinergia.

`confirmatory.yaml` aponta para um **novo** arquivo de validação e lista os três subconjuntos antigos em `validation.previously_examined_npz`. A preparação exclui IDs e hashes de pixels de desenvolvimento e de todos esses arquivos; a verificação posterior também confere hashes/proveniência das exclusões. O arquivo novo não foi gerado automaticamente. Ainda é responsabilidade experimental listar qualquer outro conjunto já examinado; o programa não consegue descobrir exposição humana a imagens fora dos artefatos fornecidos.

## Comandos PowerShell

As linhas abaixo são instruções para execução posterior, não um registro de que tenham sido executadas na placa. `prepare` regenera headers: preserve primeiro qualquer edição manual necessária. Os YAMLs apontam aos caminhos reais deste checkout.

```powershell
Set-Location C:\Downloads\tinymlfi\framework_jose
$env:PATH = "C:\Users\ronal\.platformio\penv\Scripts;" + $env:PATH

# Auditoria histórica e planejamento; sem acesso serial.
python scripts\audit_adaptive_v3_artifacts.py
python -m riftv.adaptive_comparison --config configs\adaptive_v3\original_vs_diverse.yaml --out validation\adaptive_v3_plan_new

# M1: prepare/build/flash apenas; não use a etapa 'all'.
$diag = 'configs\adaptive_v3\injection_diagnostic.yaml'
python run_experiment.py $diag --step prepare --step build --step flash
python -m riftv.adaptive_diagnostics --config $diag --out runs\v3_equivalence_001 --fault 12 0 1 10 13 --images 0 280 --repetitions 3

# M4/M5: comparação controlada, somente quando for executar a campanha.
$comparison = 'configs\adaptive_v3\original_vs_diverse.yaml'
python run_experiment.py $comparison --step adaptive-audit
python run_experiment.py $comparison --step prepare --step build --step flash
python run_experiment.py $comparison --step adaptive-search
# Retomada: mesmo YAML, mesmo firmware/contexto e mesmo diretório.
python run_experiment.py $comparison --step adaptive-search --run-dir runs\adaptive_v3_original_vs_diverse

# Referência pequena: os quatro métodos usam o mesmo domínio reduzido.
$reduced = 'configs\adaptive_v3\reduced_exhaustive.yaml'
python run_experiment.py $reduced --step prepare --step build --step flash
python run_experiment.py $reduced --step adaptive-search

# Validação nova: use um MNIST oficial local ainda não usado como conjunto confirmatório.
$confirm = 'configs\adaptive_v3\confirmatory.yaml'
python -m riftv.adaptive_validation $confirm --mnist-npz C:\caminho\para\mnist.npz
python run_experiment.py $confirm --step prepare --step build --step flash
python run_experiment.py $confirm --step adaptive-search
python run_experiment.py $confirm --step adaptive-evaluate

# Testes sem placa.
python -m pytest tests -q
python scripts\check_adaptive_v3_firmware.py
python scripts\check_adaptive_v3_firmware.py --objects
```

O `PATH` adicional usa o PlatformIO já localizado em `C:\Users\ronal\.platformio\penv\Scripts`; o Python ativo não tinha o módulo PlatformIO. O verificador alternativo utiliza o compilador RISC-V/cache ESP-IDF existentes e não substitui linkagem/flash. Não é necessário instalar bibliotecas de otimização.

No conjunto balanceado fornecido, a imagem 0 tem rótulo 0 e a imagem 280 tem rótulo 7. Assim, o exemplo M1 inclui um controle e uma entrada da classe de origem; ainda é apenas um diagnóstico pequeno, não uma estimativa de ASR de campanha.

### Reaproveitar a SFI inicial

Preserve `classified_results.csv`, `results.csv/jsonl`, `selected_register_faults.csv`, manifesto, configuração e firmware do diretório `runs/registerfi_sfi_balanced_com3_search_validation_v2`. Os novos YAMLs já referenciam esse CSV e manifesto. Execute `adaptive-audit`; não execute novamente a etapa convencional `run` para formar o pool. O ranking inicial é exploratório e as medições adaptativas são novas observações, identificadas por firmware. Reutilizar sementes não autoriza reutilizar scores em cache de outro contexto/build.

### Custo experimental

No pool legado de 25 candidatos da configuração 7→1, o domínio intraoperador contém **25, 140, 680 e 2380** grupos de tamanhos 1–4: **3225** no total. Com Beam, Diverse e Random a 90 grupos, há até **270 avaliações lógicas de grupos / 108000 pares grupo-imagem** para 400 imagens. Como todos reavaliam os mesmos 25 indivíduos, o limite de grupos físicos únicos com cache compartilhado é **220**, ou **88000 inferências com falha**, antes de interrupções/repetições; a sobreposição adicional reduz esse custo. Uma passagem golden acrescenta 400 inferências. Crash/recovery pode acrescentar novas passagens/warmups e tentativas interrompidas; censura pode reduzir o despacho efetivo.

O diagnóstico padrão do comando acima usa **12 inferências com falha**: 1 coordenada × 2 imagens × 3 repetições × 2 caminhos, além da calibração golden. Repetições não aumentam o número de imagens independentes. No exemplo reduzido com oito indivíduos e pares, há no máximo 36 grupos válidos, portanto no máximo 14400 inferências únicas com falha para 400 imagens. O domínio real pode ser menor por incompatibilidade intraoperador. Validação de G grupos congelados em 200 imagens acrescenta até `G*200` inferências, mais golden, sem contar recuperações.

A enumeração dos exemplos deste checkout confirmou: referência reduzida com **8 indivíduos + 28 pares = 36 grupos**; interoperadores com **25 indivíduos + 160 pares = 185**; pool estratificado com **25, 50, 50 e 25 grupos = 150**. Os detalhes estão em `validation/v3_example_domains.json`. O pool estratificado tem outro domínio, portanto seu resultado deve ser identificado como ablação do pool.

Para custos exatos de outro pool/domínio, execute o planejador offline. Nenhum desses limites é um resultado medido da V3 na placa.

## Arquivos e justificativa científica

| Arquivo | Alteração e ameaça reduzida |
| --- | --- |
| `firmware/src/register_fi.cc` | Alinha fallback temporal individual/grupo; reduz inconsistência de implementação. ISR sem nova instrumentação. |
| `firmware/src/adaptive_protocol.{h,cc}` | Diagnóstico de caminhos, vetores opcionais e domínio explícito, mantendo validações de estado/coordenadas. |
| `firmware/src/main_unified.cpp` | Comparação no mesmo binário, captura pós-Invoke e capacidades; reduz mistura de builds e falta de observabilidade. |
| `riftv/adaptive_diagnostics.py` | Pareamento e repetibilidade, sem pseudorreplicação por imagem. |
| `riftv/adaptive_protocol.py` | Negociação, validação INT8, domínio, recuperação e pares golden/faulted. |
| `riftv/output_metrics.py`, `riftv/uart.py` | Descritores e preservação dos campos opcionais nos artefatos; ASR principal inalterada. |
| `riftv/config.py`, `riftv/adaptive_search.py` | Domínios exatos e busca diversa reproduzível com orçamento/cache/checkpoint auditáveis. |
| `riftv/adaptive_sfi.py` | Exploração de contextos e pool estratificado opcional; mantém a SFI e o indivíduo de referência. |
| `riftv/adaptive_campaign.py`, `riftv/adaptive_comparison.py` | Comparação no mesmo contexto, exato-k/até-k, efeitos pareados e custos físicos separados. |
| `riftv/adaptive_validation.py` | Exclusão por IDs/conteúdo de conjuntos examinados; reduz contaminação confirmatória. |
| `riftv/transition_discovery.py` | Conta e recomenda pares pelo mesmo domínio da busca, incluindo operadores distintos. |
| `configs/adaptive_v3/*.yaml`, `scripts/*adaptive_v3*` | Exemplos executáveis, auditoria offline, planejamento e verificação local. |
| `tests/test_adaptive_v3_*.py`, `tests/test_registerfi_v3_native.py` | Testes sintéticos e nativos das novas invariantes; sem resultados físicos fabricados. |
| Testes de observabilidade/armazenamento anteriores | Atualizam somente expectativas de identidade: V3 não é patch de apresentação/armazenamento. |

`adaptive_storage.py`, métricas integrais, descoberta de transições e recuperação existentes foram reutilizados, sem reescrita. Não houve treinamento, substituição de dataset ou dependência externa de otimização.

## Testes e limitações

Logs de execução incremental: `validation/v3_baseline_tests.log` (67 testes), `v3_m1_tests.log` (13), `v3_m1_native.log` (1), `v3_m2_tests.log` (16), `v3_m3_tests.log` (57), `v3_m3_domains.log` (9), `v3_m4_regression.log` (62), `v3_m4_tests.log` (9), `v3_m5_initial.log` (14), `v3_m5_tests.log` (3) e `v3_final_targeted.log` (39). Esses conjuntos se sobrepõem; não some seus números como testes distintos. A verificação final da suíte e do firmware está nos logs `v3_final_*`/`v3_firmware_*`.

Após a revisão final, `v3_final_validation_tests.log` registra **21 testes aprovados**, incluindo os dois novos casos de referência exaustiva truncada e rejeição de validação de metodologia anterior. Novos manifestos de validação usam esquema 3; métodos revisados rejeitam os esquemas antigos, cuja leitura continua disponível para o caminho histórico.

A rodada ampla aprovou **288 casos** e foi interrompida no teste de retomada de validação porque um fonte foi editado enquanto ela rodava; a checagem de identidade rejeitou a mudança de contexto. Esse registro foi mantido em `v3_final_full_tests.log`. Com os fontes congelados, o caso foi reexecutado junto aos arquivos restantes: **49 aprovados e 11 ignorados**, sem falhas (`v3_final_remaining_tests.log` e XML associado). Isso é uma verificação em rodadas, não uma alegação de que a primeira execução integral terminou sem falhas.

O cruzamento da coleta atual com essas execuções e as regressões finais contabilizou **348 casos: 337 com execução aprovada, 11 ignorados e nenhum caso sem cobertura** (`validation/v3_validation_summary.json`). Os skips são cinco testes do supervisor sem `RIFTV_SUPERVISOR_PORT` e seis dependentes de modelos de exemplo ausentes. A rodada final de domínio/descoberta/compatibilidade aprovou **53 testes**, incluindo o novo caso interoperadores (`v3_final_transition_tests.log`).

Foram aprovadas **cinco verificações de sintaxe e cinco compilações de objetos RISC-V**: `main_unified.cpp` e `register_fi.cc` nos modos convencional/adaptativo, mais `adaptive_protocol.cc` no modo adaptativo. O `main_unified.cpp` adaptativo foi recompilado após os últimos ajustes (`v3_final_main_object.log`). Os relatórios são `v3_firmware_checks.json` e `v3_firmware_objects.json`. Isso não inclui linkagem de uma imagem completa, flash ou execução HIL.

Permanecem hipóteses experimentais: equivalência temporal entre caminhos, magnitude do efeito observador, repetibilidade física, associação dos valores vivos aos nomes arquiteturais sob o ABI/ISR real, aplicação interoperadores em hardware e existência ou ausência de vantagem combinatória. Falhas transientes podem afetar disponibilidade e seleção de resultados; denominadores integrais, censura e limites são mantidos. O orçamento cobre uma fração limitada do domínio, portanto ausência de um grupo superior não prova inexistência. Testes sintéticos demonstram propriedades do algoritmo, sem generalizar o comportamento da LeNet-5 na placa.

COM3 foi detectada, mas **nenhum teste HIL V3 foi executado**. A aceitação experimental deve começar pelo diagnóstico pequeno M1 no firmware V3, seguida de piloto de pares interoperadores e medição de overhead habilitado/desabilitado. Os conjuntos de validação anteriores só são referências históricas/exclusões; não constituem confirmação independente após esta revisão.
