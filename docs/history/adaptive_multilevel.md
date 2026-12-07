# Adaptive RegisterFI multinível

> Documento histórico. O fluxo recomendado atual está em [Adaptive RegisterFI consolidado](../adaptive_experiment.md).

O protocolo atual usa toda a descoberta e validacao independente, conforme
[protocolo e migracao](adaptive_independent_validation.md).

A busca usa obrigatoriamente o pool derivado de uma campanha SFI convencional auditada. As avaliações da busca continuam sendo executadas no microcontrolador; os testes com avaliadores Python ou dispositivos simulados não constituem evidência de injeção física.

## Configuração

Os YAMLs principais usam `max_group_size: 4`, orçamento heurístico de 90 e referência com limite próprio de 793. O piloto de 36 permanece em `configs/registerfi_adaptive_pilot36.yaml`. Veja [validação independente e análise pareada](adaptive_independent_validation.md). Esses valores não são parâmetros experimentalmente ótimos.

```yaml
adaptive:
  enabled: true
  require_initial_sfi: true
  initial_sfi_csv: ../runs/minha_sfi/classified_results.csv
  source_class: 1
  target_class: 8
  candidate_pool_size: 12
  beam_width: 4
  max_group_size: 4
  max_group_evaluations: 90
  same_operator_and_slot: true
  require_full_application: true
  selection_policy: asr_then_preservation
  stop_policy: budget
  seed: 1337
  random_seeds: [1337, 42, 2026]
  max_unavailability: 0.2
  min_application_coverage: 0.8
  min_source_attempts: 5
  min_control_attempts: 5
  exploration_fraction: 0.25
  target_asr: 1.0
  exhaustive:
    enabled: true
    max_group_evaluations: 793
    domain: full_pool
```

`max_group_size` aceita inteiros entre 1 e 32 e controla tanto a busca quanto `MULTI_FI_MAX_COUNT` no build adaptativo. O padrão da API Python mantém cardinalidade 2 por compatibilidade; os YAMLs de exemplo adotam 4. O firmware precisa ser preparado, compilado e gravado novamente quando essa capacidade muda. Durante a busca, todos os candidatos e níveis usam o mesmo binário.

`beam_width` limita o número de grupos selecionados **em cada nível**. O melhor resultado global considera todos os níveis avaliados. `stop_policy: budget` continua mesmo após ASR perfeito, permitindo comparar preservação; `target_asr` encerra quando um resultado atende ao ASR configurado e aos critérios de elegibilidade. Todos os indivíduos são confirmados antes dessa parada antecipada, igualmente nos métodos heurísticos.

## Algoritmo implementado

```text
pool = candidatos SFI auditados, sem duplicatas
domínio = grupos compatíveis, de 1 até max_group_size
validar orçamento antes de conectar ao dispositivo
avaliar todos os indivíduos (cada um conta no orçamento do método)
beam = melhores beam_width indivíduos pelos resultados observados
melhor_global = melhor indivíduo
para k de 2 até a maior cardinalidade compatível:
    candidatos = adicionar um membro elegível do pool a cada grupo do beam
    canonicalizar; eliminar duplicatas e incompatibilidades
    encerrar se não houver expansões
    calcular quota do nível preservando capacidade para os seguintes
    avaliar candidatos em ordem canônica até a quota ou critério de parada
    beam = melhores beam_width grupos avaliados no nível k
    atualizar melhor_global considerando todos os resultados
    persistir trajetória e checkpoint
retornar melhor_global
```

A expansão de um trio depende dos pares selecionados por seus resultados reais; a expansão de um quarteto depende dos trios, e assim por diante. Com tamanho máximo 2 há somente uma expansão, de indivíduos para pares. Com tamanho máximo 1 não há expansão.

A ordenação preserva a política existente: elegibilidade por número de observações, disponibilidade e cobertura; ASR integral; preservação integral; preferência por menor cardinalidade; disponibilidade e cobertura para os demais desempates. A assinatura canônica desempata resultados idênticos. Não há pressuposto de monotonicidade ao adicionar falhas.

## Domínio e orçamento

As falhas são agrupadas por `(op, slot, slots)`. Para um bucket de tamanho `n`, o número de grupos de tamanho `k` é `C(n,k)`. O tamanho efetivo soma esses valores sobre todos os buckets e cardinalidades permitidas, após remover falhas duplicadas. Isso é exato para a compatibilidade temporal atual. Não inclui grupos entre operadores ou janelas diferentes.

Não há redução implícita do pool. Para o domínio efetivo com `N` indivíduos e maior cardinalidade alcançável `K`, o orçamento heurístico precisa ser pelo menos `N + K - 1`. Essa validação permite confirmar todos os indivíduos e avaliar pelo menos um grupo por nível posterior. O domínio, incluindo a cardinalidade realmente alcançável, é registrado em `search_domain.json`.

Depois dos indivíduos, a quota de um nível é a divisão inteira do orçamento restante pelo número de níveis ainda alcançáveis a partir do beam atual, incluindo o presente. Cada nível recebe pelo menos uma avaliação. Se um nível tem menos candidatos que sua quota, a sobra passa aos seguintes. A quota é recalculada com o consumo dos níveis anteriores, garantindo a mesma decisão após uma interrupção. O algoritmo pode terminar antes do limite por ausência de expansões ou por alcançar a cardinalidade máxima; não gera avaliações artificiais.

O mesmo `max_group_evaluations` vale para beam e **cada semente** aleatória. Os mesmos indivíduos são confirmados inicialmente em todos esses métodos. Uma consulta ao cache consome uma avaliação lógica do método, mas não representa nova avaliação física. Avaliar um grupo já solicitado pelo próprio método não consome novamente o orçamento. A ordem dos métodos afeta os custos físicos atribuídos ao cache, portanto a comparação de eficiência usa a contagem lógica; os custos físicos são apresentados separadamente.

Quando o orçamento alcança ou supera o número de grupos válidos, há um aviso explícito de que ele não restringe a enumeração desse domínio. Isso é permitido. A poda pelo beam ainda pode impedir que todos os grupos sejam visitados.

### Busca aleatória

Após os indivíduos, a amostragem é uniforme sem reposição sobre a união de todos os grupos válidos de cardinalidade 2 até o máximo. Consequentemente, cardinalidades com mais combinações têm maior probabilidade, e não há probabilidade igual por cardinalidade. Uma permutação Fisher–Yates esparsa de índices e o desranqueamento de combinações evitam materializar o espaço completo. A memória da permutação cresce com as avaliações solicitadas. Cada semente tem orçamento próprio, e a ordem é reproduzível também na retomada.

### Referência exaustiva

`adaptive.exhaustive.max_group_evaluations` é independente do limite heurístico. `enabled: false` desativa essa referência. Uma execução truncada registra `exhaustive_complete: false` e `stop_reason: budget_exhausted`; seu melhor resultado não é apresentado como ótimo nem usado para calcular distância ao ótimo ou congelado como vencedor exaustivo para a validacao independente.

Com 12 indivíduos mutuamente compatíveis e tamanho máximo 4 há 793 grupos válidos. Nesse caso, o limite ilustrativo de 500 **não completa a referência**. Para uma referência completa, configure pelo menos 793 ou declare explicitamente um domínio menor:

```yaml
exhaustive:
  enabled: true
  max_group_evaluations: 500
  domain: reduced_pool
  pool_size: 8
```

Nesse modo, todos os métodos comparados usam os mesmos primeiros 8 candidatos do ranking SFI, selecionados antes das avaliações da busca. Não há escolha a partir dos resultados finais. O pool original e o domínio comparado ficam registrados. `pool_size` maior que o pool efetivo é rejeitado. A referência só está completa quando o próprio método contabiliza todos os grupos válidos declarados, inclusive os consultados no cache.

## Firmware, UART e evidência de aplicação

O limite técnico é 32 membros, decorrente de `applied_mask` de 32 bits. O membro 31 usa `1u << 31`; a máscara esperada para 32 membros é `UINT32_MAX`, evitando deslocamento por 32. Os contadores de 8 bits e os índices de membros comportam essa faixa. A capacidade do parser e dos arrays é derivada da mesma macro compilada pelo YAML e validada por `static_assert`.

O buffer de comandos adaptativos tem 4096 bytes. Um comando canônico de 32 falhas usa menos que `128 + 64*32` bytes, incluindo os campos de identidade; essa relação é verificada no build. O parser limita profundidade JSON, rejeita números inválidos, chaves duplicadas, duplicatas entre quaisquer membros e mensagens maiores que o buffer. Não há truncamento silencioso de grupos. A estrutura de requisição ocupa aproximadamente 660 bytes; o armazenamento de falhas e ponteiros cresce linearmente com a capacidade. O parse JSON aloca memória temporária proporcional ao tamanho da mensagem. Disponibilidade e cobertura devem continuar sendo medidas no hardware para cada capacidade e modelo.

Capabilities anuncia `max_faults` e `max_line_bytes` reais. Antes de executar a fase golden ou qualquer candidato, o host exige capacidade suficiente para o máximo solicitado. Essa negociação é repetida após reset. O cliente também valida o tamanho do comando e impede transmitir um grupo maior que a capacidade negociada. Binários antigos de protocolo 1 mantêm o limite conservador de 1024 bytes quando não anunciam um buffer.

O firmware mantém máscara e contagem de membros aplicados; o host verifica consistência quando esses contadores são fornecidos. Aplicação total, parcial, ausente, crash e timeout permanecem separados. Apenas aplicação integral contribui para sucesso dirigido e preservação. Correlação de sequência, grupo, boot e hash do firmware continua obrigatória. Não foi adicionado suporte temporal entre operadores ou slots, nem removidas as exclusões de `ra`, `sp` e `gp` da descoberta dirigida.

## Retomada, métricas e artefatos

O checkpoint tem versão explícita e fingerprint de todos os parâmetros adaptativos e do pool ordenado, além do contexto de firmware, dados, código e SFI da campanha. Configuração, pool ou esquema incompatível são rejeitados; use outro diretório de execução. Checkpoints antigos não são migrados silenciosamente. Cada grupo só é confirmado no cache após avaliação completa. Uma interrupção pode exigir repetir um grupo parcialmente medido; as tentativas físicas anteriores permanecem nos logs.

Arquivos produzidos:

- `checkpoint.json`: estado atômico de cache, métodos, níveis e encerramento.
- `search_domain.json`: pool declarado, contagens válidas por cardinalidade e domínio comparado.
- `search_trajectory.jsonl`: grupos, predecessores, scores observados, beams selecionados, consumo lógico e físico e razão de parada. É uma projeção do checkpoint, reconstruída na persistência.
- `candidates.jsonl`, `protocol.jsonl`, `observations.jsonl`: solicitações, transmissões e observações, incluindo tentativas interrompidas.
- `scores.csv`: resultados de cada grupo por método.
- `score_vs_evaluations.csv`: curvas anytime, ASR acumulado geral e elegível, grupo global selecionado, preservação, cardinalidade, disponibilidade, cobertura, custos e distância em ASR à referência completa no mesmo domínio.
- `anytime_asr.svg`: curva de ASR elegível acumulado, pronta para inspeção.
- `comparison.json`: custos por método, transmissões reais, completude da referência e avaliações até atingir `target_asr` com elegibilidade.
- `best_group.json`: vencedores congelados antes da validacao; `selection_frozen.json`: identidade congelada; `validation_report.json`: avaliacao independente.

O tempo lógico é a soma dos tempos medidos dos grupos solicitados, inclusive reutilizados; o tempo físico contabiliza apenas as chamadas novas daquele método. As contagens distinguem `physical_group_attempts` (inícios, inclusive interrompidos), `physical_completed_group_evaluations` (grupos completos realmente avaliados) e `cache_reuses` (reusos lógicos confirmados). O campo de compatibilidade `hardware_group_evaluations` conta os grupos físicos completos. Transmissões efetivas são contadas separadamente em `dispatched_inferences`. Tentativas interrompidas têm seus custos detalhados nos logs e não são confundidas com grupos confirmados no cache. Os intervalos após seleção continuam descritivos, não garantias populacionais.

## Execução no PowerShell

```powershell
cd C:\Downloads\tinymlfi\framework_jose
python -m pytest -q
$env:PATH = 'C:\Users\ronal\.platformio\penv\Scripts;' + $env:PATH
python -m riftv.cli configs/registerfi_adaptive_com3_20261202.yaml --step adaptive-audit
python -m riftv.cli configs/registerfi_adaptive_com3_20261202.yaml --step prepare --step build --step flash
python -m riftv.cli configs/registerfi_adaptive_com3_20261202.yaml --step adaptive-search
python -m riftv.cli configs/registerfi_adaptive_com3_20261202.yaml --step adaptive-evaluate
```

Para retomar, mantenha o mesmo YAML, binário e diretório, usando `--run-dir runs/adaptive_register_com3_validation90_20261203`. O comando sem `--step` continua disponível para o fluxo completo. Os caminhos SFI dos exemplos devem apontar para artefatos reais auditáveis; o YAML histórico pode continuar sendo bloqueado pela auditoria se sua proveniência estiver incompleta.

Os testes `test_adaptive_multilevel.py` usam avaliadores simulados e cobrem feedback entre níveis, grupos de 1 a 5, limite 32 no host/UART, contagem exata, domínio reduzido, orçamento por método, cache e retomada. `test_adaptive_firmware.py` compila o parser de produção para capacidades 1, 2, 3, 4, 5 e 32 quando há compilador C++ e fontes cJSON. A compilação do parser é distinta da compilação ESP-IDF e da validação física no ESP32. Consulte `validation/implementation_report.md` para os resultados efetivamente obtidos nesta implementação.

Em hosts com pouca RAM, a API do builder permite limitar a compilação a um job: `build(cfg, "register", extra_args=["-j", "1"])`. Use uma área de build isolada para validações paralelas. O relatório desta implementação distingue a compilação/link incremental com dependências locais da recompilação integral do SDK. Após autorização explícita, o firmware de capacidade 5 foi gravado na COM3: o teste mínimo de grupos de 1 a 5 registrou nove aplicações integrais e um crash com recuperação, sem executar a comparação adaptativa ou a avaliacao final (registro historico).
