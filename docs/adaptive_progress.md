# Progresso das campanhas adaptativas

As regras atuais de ETA instável, progresso global, censura operacional e métricas
por fase estão em [Execução adaptativa e validade experimental](adaptive_resilience.md).
As contagens de testes abaixo registram a entrega anterior do acompanhamento.

O acompanhamento é exclusivo do host Python. Beam, buscas aleatórias por semente,
referência exaustiva, golden limitado e validação independente mostram a fase atual.
Não há novos comandos UART, dependências, compilação ou flash necessários para
essa melhoria. O acompanhamento convencional em `uart.py` permanece intacto.

No PowerShell, a partir de `C:\Downloads\tinymlfi\framework_jose`:

```powershell
riftv configs/registerfi_adaptive_com3_20261202.yaml --step adaptive-search --run-dir runs/adaptive_register_progress_20261203
```

Esse comando executa somente a busca com o firmware adaptativo compatível já
gravado. O YAML atual usa COM3, `usb_serial_jtag`, 100 imagens de descoberta e validação
independente habilitada. A exaustiva está **desativada** nesse arquivo: seu limite
configurado de 793 não entra na lista de métodos nem no orçamento do painel.
O orçamento lógico configurado para beam e três sementes é de até 360 consultas;
o painel reduz cada limite ao domínio compatível efetivamente importado da SFI.
Nenhuma dessas opções experimentais é alterada pela apresentação.

## Modos e intervalo

O padrão `auto` usa uma linha compacta com retorno de carro em terminal interativo,
sem sequências ANSI. Alterações do melhor resultado e eventos excepcionais deixam
linhas visíveis. Saída redirecionada e terminais `dumb` usam linhas periódicas.
`plain` sempre usa linhas, sem caracteres de controle; `off` desliga a apresentação
e preserva todos os registros experimentais. A saída de progresso vai para stderr.

```powershell
# Linhas periódicas, inclusive para arquivo de log:
riftv configs/registerfi_adaptive_com3_20261202.yaml --step adaptive-search --run-dir runs/adaptive_register_progress_20261203 --adaptive-progress plain --adaptive-progress-interval 3 2> adaptive_progress.log

# Sem apresentação; checkpoint, trajetória e observações continuam ativos:
riftv configs/registerfi_adaptive_com3_20261202.yaml --step adaptive-search --run-dir runs/adaptive_register_progress_20261203 --adaptive-progress off
```

Também é possível definir uma seção **no nível principal** do YAML:

```yaml
adaptive_progress:
  mode: auto         # auto | plain | off
  interval_s: 2.0    # número finito e positivo
```

Os argumentos da CLI prevalecem sobre o YAML. Essa seção fica fora de
`adaptive`: overrides de modo e intervalo pela CLI nao alteram a identidade.
O hash do YAML integra o contexto: editar o arquivo exige um novo experimento.
`--verbose` continua controlando apenas a saída do PlatformIO.
Atualizações normais respeitam o intervalo; início/fim de métodos, falhas e
recuperações aparecem imediatamente, com flush. Heartbeats durante a espera
UART mantêm a indicação de tempo mesmo quando nenhuma imagem termina.

## Contadores e ETA

- `n/limite`: grupos lógicos **confirmados** por método, incluindo cache.
  Durante a avaliação, `Group n+1/limite` identifica a consulta em andamento.
- `remaining<=`: máximo de consultas restantes segundo domínio e orçamento.
  O beam pode gerar menos grupos e `target_asr` pode encerrar antes. Ao terminar
  um método, seu restante passa a zero e o total da campanha usa o custo real.
- `k`: cardinalidade do grupo. `images=a/b` conta os resultados já validados e
  registrados, inclusive observações de crash/timeout após recuperação. Imagens
  de golden executadas na recuperação têm um contador separado.
- `Physical`: grupos físicos concluídos; `Reused`: consultas lógicas ao cache.
  `Requests` conta solicitações lógicas iniciadas, inclusive repetições após
  interrupção; `Attempts` conta tentativas físicas, inclusive interrompidas. `Interrupted`
  conta solicitações iniciadas sem confirmação; retomar não apaga esse custo.
  Esses valores são contagens de grupos, não de transmissões por imagem.
- `Best`: melhor resultado do método pela mesma ordenação científica, incluindo
  desempate canônico. Mostra ASR integral, preservação, cardinalidade e se as
  restrições foram satisfeitas; um resultado inviável é identificado como tal.
- `elapsed`: relógio monotônico da sessão. Na retomada, soma o tempo físico
  confirmado nos eventos anteriores; não inclui o intervalo entre sessões nem
  o tempo perdido em tentativas interrompidas, que não é persistido por grupo.
- `ETA~`: média móvel das últimas 20 durações físicas confirmadas, com pelo
  menos duas amostras. Usa inicialmente amostras de outros métodos quando
  necessário. Cache não acrescenta amostras de duração zero. O trabalho estimado
  vai até o limite efetivo, é limitado pelo domínio ainda sem medições e desconta
  a fração das imagens já processadas no grupo atual.

A ETA é aproximada: cache futuro, poda e paradas antecipadas podem reduzi-la;
falhas e recuperações podem aumentá-la. Não é uma garantia ou uma previsão do
tempo até o ótimo. Antes de duas amostras aparece `unavailable`; se não resta
trabalho físico, aparece `00:00`. Os limites configurado e do domínio são
exibidos separadamente, inclusive para exaustivas truncadas.

Um grupo só avança o contador depois de todas as imagens, ACKs e verificações,
do cálculo das métricas e da confirmação no checkpoint (ou cache da avaliação
final). Falhas de protocolo e recuperação fatal não criam grupos concluídos.
Aplicações parciais, crashes e timeouts geram avisos imediatos.

## Retomada e integridade

O acompanhamento reconstrói grupos, cache, tempos e métodos concluídos a partir
do checkpoint e dos eventos atômicos já existentes. Lê `candidates.jsonl` uma
vez ao abrir a busca para recuperar tentativas interrompidas. Não cria arquivos
experimentais adicionais nem modifica o formato dos artefatos científicos.
A validacao independente recupera o prefixo confirmado no cache de avaliação ou no
relatório validado; grupos incompletos são executados novamente.

**Campanhas da versão anterior podem ser incompatíveis.** A identidade já inclui
hashes de `adaptive_search.py`, `adaptive_campaign.py`, `adaptive_protocol.py` e
`config.py`, alterados nesta melhoria. A verificação permanece ativa: nenhum hash
ou checkpoint foi reescrito para forçar retomada. Conclua uma campanha antiga
usando a versão que a iniciou ou comece com um diretório novo, como no comando
acima. O firmware antigo precisa ser recompilado para suportar golden limitado.
Busca e validacao usam o mesmo binario adaptativo atualizado. Campanhas iniciadas nesta versão podem ser
retomadas com o mesmo `--run-dir`, configuração científica, dados e firmware;
modo/intervalo de apresentação podem mudar.

## Verificação sem hardware

```powershell
python -m pytest tests/test_adaptive_progress.py -q
python scripts/demo_adaptive_progress.py --output validation/adaptive_progress_demo.txt
```

A demonstração executa o mecanismo real de busca com feedback e latência de
imagens sintéticos. Não abre portas seriais e não representa resultados físicos.
Veja a saída produzida em [adaptive_progress_demo.txt](../validation/adaptive_progress_demo.txt).
Os testes cobrem métodos/sementes, cache, contadores após commit, retomada
parcial/concluída, limites, ETA, crashes, timeouts, recuperação fatal, aplicações
parciais, validação independente, terminais, CLI e igualdade dos resultados científicos
com a apresentação ligada/desligada.

A comparação adicional com o `adaptive_search.py` original do Git está em
[adaptive_progress_regression.json](../validation/adaptive_progress_regression.json):
sequência física, grupos por método, métricas, vencedores, níveis, contadores,
checkpoint, trajetória, candidatos e domínio, excluindo apenas durações reais.
Os comandos enviados pelo protocolo também são comparados nos testes.

Verificação local em 03/12/2026:

- `python -m pytest tests/test_adaptive_progress.py -q`: **29 aprovados**.
- `python -m pytest -q -rs --ignore=tests/test_adaptive_firmware.py`:
  **141 aprovados, 11 ignorados**, em 153,46 s. Cinco ignorados precisam de um
  supervisor físico e seis dependem de modelos ausentes. Os 20 avisos informam
  orçamentos não restritivos nas pequenas fixtures sintéticas.
- O módulo excluído contém o teste de compilação C++; nenhum build ou flash foi
  executado. `riftv --help` e `git diff --check` também foram verificados.
- Comparação com o código original do commit
  `12539c6c93e8c9b25d93460f54b29292e0ecc36f`: 56 grupos físicos e 136 consultas
  lógicas, com igualdade de todo o conteúdo comparado, salvo durações físicas.
- Uma medição local de 200.000 eventos de imagem sem renderização, com relógio
  simulado para manter o throttle, levou 0,468 s (aproximadamente 2,34 microssegundos
  por evento). Essa medição cobre somente o consumidor, sem UART ou tempo de
  escrita do terminal. Não substitui uma avaliação física de desempenho.
- Ruff não estava instalado no ambiente; a validação executada foi a suíte Python.

Arquivos da implementação: `riftv/adaptive_progress.py`,
`riftv/adaptive_search.py`, `riftv/adaptive_campaign.py`,
`riftv/adaptive_protocol.py`, `riftv/config.py`, `riftv/cli.py`,
`tests/test_adaptive_progress.py`, `scripts/demo_adaptive_progress.py`,
`README.md`, este documento e os dois artefatos de demonstração/comparação
em `validation/`. As alterações anteriores dos YAMLs e dos headers de firmware
foram preservadas.
