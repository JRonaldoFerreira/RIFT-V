# Progresso e diagnóstico das campanhas adaptativas

> Documento histórico. O fluxo recomendado atual está em [Adaptive RegisterFI consolidado](../adaptive_experiment.md).

Atualização de 05/12/2026. Esta implementação é exclusiva do host: nenhuma SFI
convencional, recompilação/gravação do firmware de dispositivo ou campanha física foi iniciada
para validar a correção.

## Diagnóstico confirmado

O silêncio tinha várias causas combinadas:

1. `riftv/__init__.py` importava antecipadamente Experiment, pandas, NumPy e
   módulos de análise, antes mesmo da execução de `cli.main()`.
2. A CLI carregava configuração e Experiment antes de criar o acompanhamento.
3. O construtor de AdaptiveCampaign verificava o diretório e executava
   `split_images()` sem anunciar a operação nem proteger sua interrupção.
4. `search()` executava `scan_transitions()` antes de anunciar a auditoria SFI.
   A análise importava a SFI e a busca a importava novamente.
5. A leitura, hashes, referências golden, agrupamento e ranking da SFI não tinham
   eventos granulares. O processamento das 90 transições também não tinha eventos.
   Cada transição reconstruía índices e linhas de observações já conhecidos.
6. `--adaptive-progress-interval` era apenas um throttle. O renderer dependia
   de eventos da execução, inclusive de polls da serial; não havia monitor
   independente capaz de aparecer durante uma leitura bloqueante ou cálculo.
7. Os blocos de tratamento e encerramento começavam depois da auditoria e da
   análise. Uma interrupção nessas fases não tinha diagnóstico nem finalização.

## Implementação e limites do acompanhamento

As exportações pesadas do pacote são lazy e preservam `from riftv import
Experiment`. A CLI faz uma leitura leve das opções de apresentação no YAML
para respeitar `off`; anuncia a inicialização antes de importar os módulos
experimentais pesados e antes da validação completa da configuração.

Um único AdaptiveProgress acompanha configuração, imports pesados, diretório,
split, hashes, importação, transições, hardware, golden, busca e relatórios.
O construtor e as operações públicas também funcionam fora da CLI. Seus blocos
`finally` encerram a thread e fecham a serial quando a campanha é sua proprietária.
Clientes injetados continuam sob responsabilidade de quem os forneceu.

O monitor usa `threading.Event`, `RLock` e relógio monotônico. Ele só lê o estado
de apresentação e escreve terminal/log: não chama inferências, não acessa serial,
não escreve checkpoint e não modifica observações. O intervalo agora produz
heartbeat mesmo sem novos eventos. O runtime Python, o escalonador do sistema,
extensões que retêm o GIL ou um destino de saída bloqueado podem atrasar a emissão.

`process active` significa que o monitor conseguiu executar; **não comprova
avanço da operação principal**. `last observed progress` mede o tempo desde uma
contagem ou conclusão observada. Polls vazios e heartbeats não reiniciam esse
relógio. Após `max(10 s, 3 intervalos)` sem avanço aparece `prolonged wait`.
Não há percentuais nem ETAs para operações sem total conhecido.

Os eventos SFI mostram caminho/tamanho do CSV, hashes, leitura, observações,
grupos, ranking, duração e resultado PASSED/BLOCKED. Nenhuma importação executa
injeções convencionais. A análise mostra as 90 transições, a transição corrente,
os grupos internos, observações por grupo e ETA proporcional ao trabalho observado.
O total de transições não é apresentado como orçamento da busca.

A busca audita a SFI uma vez e entrega é análise os objetos dessa mesma chamada.
A análise isolada continua fazendo sua própria auditoria. Não há cache de auditoria
em disco ou entre execuções: cada retomada verifica os hashes novamente.
índices/linhas fixas das observações são preparados uma vez em memória; seleção,
denominadores, métricas e ordenação permanecem iguais.

Abertura de porta, inicialização, handshake, identidade, espera de resposta,
timeout, reinicialização, recuperação e reconexão têm indicação explícita.
As mensagens não enviam novos comandos UART nem mudam prazos ou recuperação.

## Modos, arquivo e PowerShell

- `auto`: linha dinâmica por retorno de carro em terminal interativo; saída
  textual quando redirecionada ou TERM=dumb. Não requer ANSI.
- `plain`: linhas ASCII com flush, incluindo heartbeats periódicos.
- `off`: desativa terminal, monitor e arquivo de apresentação. Os registros
  científicos originais continuam sendo produzidos pelas operações experimentais.

A saída do terminal usa stderr. Os caminhos finais continuam em stdout.
Se o leitor do terminal fechar, o arquivo já aberto continua recebendo mensagens.
Falhas de apresentação não são usadas para ignorar falhas experimentais.

`<run-dir>/adaptive_progress.log` é UTF-8, recebe timestamps com fuso, é atualizado
com flush durante a execução e é aberto em append. Retomar preserva seu histórico.
Mensagens iniciais ficam temporariamente em memória quando o diretório ainda não
foi resolvido e são transferidas ao arquivo assim que ele estiver disponível.
O log não participa dos hashes científicos ou dos checkpoints.

```powershell
Set-Location C:\Downloads\tinymlfi\framework_jose

# Demonstração completa, sem microcontrolador; pausas provam o heartbeat:
python scripts/demo_adaptive_progress.py --interval 0.5 --slow-seconds 2

# Executar a busca com os mesmos valores de $cfg e $run usados anteriormente:
python -m riftv.cli $cfg --step adaptive-search --run-dir $run --adaptive-progress plain --adaptive-progress-interval 2

# Acompanhar em outro PowerShell:
Get-Content "$run\adaptive_progress.log" -Tail 20 -Wait

# Capturar somente stderr sem misturar os caminhos finais de stdout:
python -m riftv.cli $cfg --step adaptive-search --run-dir $run --adaptive-progress plain 2> terminal_progress.txt

# Pipeline também no Windows PowerShell 5, que transforma stderr em ErrorRecord:
python scripts/demo_adaptive_progress.py --interval 0.5 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object demo_terminal.txt

# Testes sem hardware:
python -m pytest tests/test_adaptive_progress.py tests/test_adaptive_observability.py -q
python -m pytest -q -rs
```

O comando da campanha exige o firmware adaptativo compatível já existente, como
antes. Esta correção de apresentação não exige recompilar ou gravar firmware.
Não edite o YAML para apenas trocar modo/intervalo: prefira os argumentos da CLI.

## Contadores e retomada

`n/limite` conta consultas lógicas confirmadas depois da persistência, incluindo
cache. `% of budget cap` usa o orçamento configurado: um método que termina cedo
continua com seu percentual real. `Methods completed` registra conclusão efetiva.
`Physical` conta avaliações físicas confirmadas; `Reused` conta cache;
`Requests`, `Attempts` e `Interrupted` preservam tentativas e interrupções.
`images=a/b` mostra a avaliação atual; golden tem uma barra separada. Crashes,
timeouts, recuperações, golden de recuperação e tempo de recuperação continuam
separados. Nenhum grupo interrompido vira resultado concluído por causa do renderer.

A ETA da busca usa as últimas 20 durações físicas confirmadas, com pelo menos duas
amostras. Cache não acrescenta durações zero. Podas, paradas, cache futuro e
recuperações afetam a estimativa; execução instável desativa a ETA.

Ctrl+C informa fase, tempo, estado conhecido, diretório e comando de retomada,
inclusive na configuração, preparação e auditoria. Um arquivo presente não é
prova de checkpoint válido: o acompanhamento só declara validação depois da
leitura validada pela busca ou de um commit confirmado. Antes disso informa que
nenhum checkpoint foi validado na sessão. Trabalho incompleto pode ser repetido.
A CLI termina com código 130. Exceções reais continuam sendo propagadas.

Para retomar, repita o mesmo comando com **o mesmo YAML e o mesmo `--run-dir`**.
Não apague arquivos nem altere hashes manualmente. A compatibilidade desta correção
é estrita: `adaptive_compatibility.py` enumera hashes LF/CRLF exatos do código
anterior e do código revisado. Somente essas substituições são aceitas, todos os
outros fontes precisam coincidir e o contexto científico completo deve continuar
produzindo o hash original. O manifesto mantém a identidade original e registra
os hashes reais em `observability_compatibility`.

Versões científicas anteriores ou fontes não enumerados continuam rejeitados.
Os manifestos históricos presentes em `runs/` pertencem a outras versóes e não
foram migrados. Se a retomada rejeitar a identidade, use a versão que produziu
aquele checkpoint ou um diretório novo; os resultados convencionais SFI podem
continuar sendo reutilizados desde que passem na auditoria. A compatibilidade
anterior da correção de escrita atômica permanece restrita é sua própria lista.

## Validação desta entrega

Resultado da suíte completa: **308 aprovados, 11 ignorados**, em 539,62 s.
Cinco testes ignorados exigem supervisor físico e seis exigem modelos ausentes.
Os 42 avisos informam orçamentos não restritivos nas fixtures sintéticas.
Os 67 testes direcionados e a verificação final da API pública também passaram. `compileall`, ajuda da CLI e
`git diff --check` passaram. A verificação SHA256 confirmou **2.994 arquivos
preservados** em `runs`, modelos, configurações e `firmware/src`.

Os novos testes cobrem imports leves, mensagens antes de operações lentas,
importação SFI instrumentada, 90 transições, importação única, heartbeat sem
eventos, espera serial bloqueante, modos, arquivo atualizado antes do encerramento,
append, stderr fechado, Ctrl+C em inicialização/execução, encerramento da thread,
liberação de serial e retomada dos hashes anteriores sem repetir grupos físicos.
Também verificam rejeição de mudanças em dados/configuração/firmware/fontes.
Os testes anteriores mantêm comparações de métricas, métodos, cache, orçamentos,
recuperação, validação independente e comandos do protocolo.

Uma asserção anterior sobre diretórios históricos passou a permitir exclusivamente
o novo `adaptive_progress.log`; todos os artefatos científicos continuam exigindo
igualdade byte a byte, inclusive numa retomada rejeitada.

A comparação adicional com os fontes capturados antes da edição confirmou:
relatórios SFI byte a byte, sementes iguais, 90 perfis iguais, 180 métricas de
transições individuais iguais e comandos seriais iguais sobre fixtures sintéticas.
Não representa uma campanha física. Os relatórios estão em:

- [Comparação com os fontes anteriores](../../validation/progress_observability_regression.json).
- [Verificação dos artefatos preservados](../../validation/progress_observability_integrity.json).
- [Demonstração real capturada](../../validation/progress_observability_demo.txt).
- [Pipeline PowerShell](../../validation/progress_observability_powershell_pipeline.txt).
- [Saída stderr pelo CMD](../../validation/progress_observability_cmd_stderr.txt).
- [Testes completos finais](../../validation/progress_observability_verified_tests.log).
- [Testes direcionados finais](../../validation/progress_observability_targeted_final.log).

Validação executada em Windows/PowerShell, incluindo pipeline, e no CMD com
stdout/stderr redirecionados. COM3 não foi aberta nos testes;
handshake, espera, timeout, crashes e recuperação são exercitados com clientes
simulados. O terminal integrado do VS Code não foi inspecionado interativamente;
usa os mesmos modos ASCII/flush, e a demonstração acima permite verificação local.
Os testes do parser C++ compilam um executável nativo temporário no host;
nenhum firmware de dispositivo foi recompilado. O protocolo e o firmware não
foram alterados.

## Arquivos alterados

`riftv/__init__.py`, `riftv/cli.py`, `riftv/experiment.py`,
`riftv/adaptive_campaign.py`, `riftv/adaptive_progress.py`,
`riftv/adaptive_protocol.py`, `riftv/adaptive_sfi.py`,
`riftv/transition_discovery.py`, `riftv/adaptive_storage.py`,
`riftv/adaptive_compatibility.py`, `scripts/demo_adaptive_progress.py`,
`tests/test_adaptive_observability.py`, `tests/test_search_validation_protocol.py`,
este documento e os relatórios `validation/progress_observability_*`.
`adaptive_search.py` e `adaptive_validation.py` foram inspecionados e não precisaram
de alterações. As mudanças locais preexistentes no firmware foram preservadas.
