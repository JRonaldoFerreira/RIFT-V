# Validação independente e comparação pareada

O YAML principal `configs/registerfi_adaptive_com3_20261202.yaml` usa 90 avaliações
lógicas por método heurístico e 793 para a referência exaustiva. O piloto de 36
permanece em `configs/registerfi_adaptive_pilot36.yaml`, com validação adicional
desabilitada. Os orçamentos são configuráveis; nenhum hiperparâmetro é ajustado
automaticamente. Com 12 indivíduos e quatro níveis, as quotas nominais são
12/26/26/26, com redistribuição da sobra dos níveis menores. O domínio efetivo
continua condicionado à compatibilidade por operador, slot e número de slots.

## Preservação da SFI e do split original

`model.subset_npz` continua apontando para o NPZ original de 100 imagens.
`adaptive_sfi.py` conserva sua auditoria de hashes, cobertura, domínio e golden.
O split original continua tendo 74 imagens de busca e 26 de holdout, com oito
e três imagens da classe de origem, respectivamente, para este YAML. Não é
necessário refazer a SFI para usar a nova implementação.

O dataset adicional é um arquivo separado com manifesto próprio. A preparação
gera `adaptive_compiled_images.npz` no diretório da nova campanha: as primeiras
100 imagens e seus IDs de firmware são preservados; a validação ocupa IDs
100 a 299 na configuração inicial. Os IDs originais MNIST continuam registrados
separadamente no NPZ e no manifesto. Nenhum arquivo da SFI é reescrito.

O firmware adaptativo incorpora ambos os conjuntos. Busca, holdout e validação
usam **o mesmo binário**, mecanismo RegisterFI, operadores, registradores, slots,
compilador e flags. As novas capacidades anunciam o hash do dataset original e
`validation_sha256` separadamente, verificados pelo host. O hash do modelo e a
identidade do firmware também continuam obrigatórios. A ampliação muda o
conteúdo de dados, o tamanho de flash e as tabelas golden do novo binário; não
há troca de binário entre as fases, nem recompilação por grupo. O consumo final
de flash e RAM deve ser verificado no build da configuração usada.

## Partição de flash do ESP32-C6

A campanha COM3 usa `firmware.flash_size: 4MB` e
`firmware.partitions: partitions_singleapp_4mb.csv`. O caminho do CSV é relativo
ao projeto de firmware (a pasta que contém `src/`). A tabela reserva NVS em
`0x9000`, PHY em `0xf000` e uma aplicação em `0x10000` com `0x3f0000` bytes
(4.128.768 bytes). Não há partições OTA nessa configuração.

Declarar apenas `flash_size: 4MB` não amplia a partição da aplicação: a
[tabela padrão do ESP-IDF](https://docs.espressif.com/projects/esp-idf/en/v5.5.3/esp32c6/api-guides/partition-tables.html)
reserva somente 1 MB. Isso causou o erro de tamanho com o firmware de
1.603.910 bytes contendo as 300 imagens. O builder passa o CSV tanto a
`board_build.partitions` quanto ao SDK, e invalida o cache quando a tabela muda.
O verificador de tamanho permanece ativo e a tabela termina no limite de 4 MB.

Depois desta correção, execute `prepare` e `build` novamente no diretório da
campanha que falhou, antes de `flash`. A troca da tabela exige gravar também
`partitions.bin`; o `--step flash` padrão já faz isso. Não é necessário repetir
a SFI. Para evitar excesso de processos durante a compilação, pode-se usar
`$env:PLATFORMIO_RUN_JOBS = '2'` no PowerShell.

## Preparação reproduzível

Configure `adaptive.validation`:

```yaml
validation:
  enabled: true
  subset_npz: ../models/mnist_independent_validation.npz
  source_samples: 100
  control_samples: 100
  seed: 1337
  stratify_controls: true
```

Os números são quantidades solicitadas, não limites da implementação. Classes
de origem e destino vêm de `source_class` e `target_class`. Os controles abrangem
as demais classes do pool; a estratificação distribui a quantidade entre elas
com diferença máxima de uma imagem. Se faltar capacidade em um estrato, a
preparação falha em vez de redistribuir silenciosamente as quantidades.

Forneça um `mnist.npz` local com `x_test/y_test`. A ferramenta não baixa dados
automaticamente e ignora a partição de treinamento quando o arquivo contém
ambas. Para imagens MNIST uint8 28×28, normaliza por 255 e aplica padding de dois
pixels se o original tiver 32×32. Um pool previamente processado também é aceito
com `images/labels/test_indices` (ou os aliases usados pelo framework), desde que
a forma e o processamento correspondam ao original.

```powershell
Set-Location C:\Downloads\tinymlfi\framework_jose
python -m riftv.adaptive_validation configs/registerfi_adaptive_com3_20261202.yaml --mnist-npz C:/Users/ronal/.keras/datasets/mnist.npz
```

Esse comando já foi executado nesta entrega. Ele recusa sobrescrever o destino.
Para outro experimento, altere o destino no YAML e execute novamente. O manifesto
registra SHA256 do pool de entrada, do original e da seleção, semente, quantidades,
classes, IDs e hashes canônicos das imagens. A preparação exclui conteúdo
duplicado e IDs originais da SFI; a verificação na execução repete esses testes.
Os IDs de um pool processado devem pertencer ao mesmo sistema de identificação
do conjunto original. Não forneça índices locais reiniciados para outro dataset.

## Independência e execução

As novas imagens não entram no importador SFI, no pool, na reconfirmação dos
indivíduos, nos scores da busca, no beam ou na escolha dos vencedores. O golden
do binário inclui todas as imagens, mas somente os IDs de busca entram na função
objetivo. `best_single` é escolhido nos scores da busca e congelado com beam,
cada semente aleatória e referência exaustiva somente quando completa.

Depois do congelamento, `adaptive-evaluate` mede os mesmos vencedores no holdout
original e na validação adicional. Grupos idênticos são medidos uma vez por fase.
O arquivo `evaluation_started.json` fecha a otimização assim que a avaliação
começa, inclusive se houver interrupção. O cache de avaliação final persiste
somente grupos completos; tentativas interrompidas ficam nos logs e podem ser
repetidas. A retomada verifica contexto, binário, dados e hash dos vencedores.

**Somente após a SFI em andamento terminar e liberar a COM3**, use:

```powershell
$cfg = 'configs/registerfi_adaptive_com3_20261202.yaml'
$run = 'runs/adaptive_register_com3_validation90_20261203'
python -m riftv.cli $cfg --step adaptive-audit
# Só continuar com search_ready verdadeiro; não refazer a SFI existente.
python -m riftv.cli $cfg --step prepare --step build --step flash
python -m riftv.cli $cfg --step adaptive-search
python -m riftv.cli $cfg --step adaptive-evaluate
# Retomada com o mesmo YAML e o mesmo binário:
python -m riftv.cli $cfg --step adaptive-evaluate --run-dir $run
```

O CSV SFI configurado ainda não estava disponível na inspeção desta entrega.
Por isso os comandos de campanha acima não foram executados. Não houve acesso
à COM3, reset, gravação ou alteração dos resultados SFI.

## Semântica pareada e métricas

A elegibilidade é determinada pelo golden correto, com o mesmo conjunto de
imagens da fase para a referência e o grupo. Sucesso exige inferência concluída,
predição de destino e aplicação de todos os membros. Crash, timeout, falha de
invocação e aplicação parcial observados são insucessos. Ausência de linha,
erro de protocolo, resultado sem confirmação, observação inferida ou não
despachada são dados ausentes/incompletos, registrados como `unavailable_pair`.
Essas linhas não recebem artificialmente uma das quatro categorias observadas.

Para cada par disponível da classe de origem:

| Categoria | Individual | Grupo |
| --- | --- | --- |
| `shared_successes` | sucesso | sucesso |
| `new_successes` | insucesso | sucesso |
| `lost_successes` | sucesso | insucesso |
| `shared_failures` | insucesso | insucesso |

As duas ASRs pareadas usam o mesmo denominador `paired_source_images`.
`eligible_source_images` conta todo o conjunto golden correto; `unavailable_pairs`
explica a diferença. ASRs integrais de cada fase permanecem nos relatórios
originais, sem alteração da função objetivo. Quando faltam dados, a ASR pareada
descreve os pares observados, não imputa os resultados das imagens ausentes.

| Métrica | Cálculo |
| --- | --- |
| `delta_asr` | ASR grupo − ASR individual |
| `delta_asr_percentage_points` | 100 × `delta_asr` |
| `net_expansion` | novos − perdidos |
| `expansion_rate` | novos / (novos + insucessos compartilhados) |
| `success_retention` | compartilhados / (compartilhados + perdidos) |
| `relative_asr` | ASR grupo / ASR individual |

Preservação dos controles, disponibilidade e cobertura integral também têm
valores da referência, do grupo e diferenças, com contagens no CSV. A comparação
usa as mesmas imagens observadas em ambos os lados. Denominadores zero geram
`null` no JSON e células vazias no CSV, explicados em `undefined_metrics`.

Com pelo menos dez pares de origem, são calculados McNemar exato bilateral sobre
os pares discordantes e um intervalo descritivo de 95% para a diferença de ASR
por bootstrap pareado percentil (10.000 reamostragens, semente registrada).
A reamostragem é de pares de imagens e usa a distribuição empírica das diferenças
−1/0/+1, sem considerar os métodos independentes. Sem discordâncias, McNemar
retorna 1; o bootstrap pode degenerar, inclusive na ausência de eventos. Com
poucos pares, as estatísticas ficam ausentes com explicação. Esses intervalos
não garantem cobertura populacional após seleção. Os relatórios são exploratórios,
com p-valores sem correção por comparações múltiplas; uma análise confirmatória
exige protocolo pré-especificado, inclusive hipótese principal e multiplicidade.
Não use os resultados da validação para escolher outro vencedor ou ajustar a busca.

## Artefatos e orçamento efetivo

Além dos arquivos existentes, são produzidos:

- `validation_report.json`: dataset, grupos congelados, quantidades solicitadas,
  selecionadas e golden corretas, IDs de firmware e métricas finais.
- `paired_image_comparison.csv`: uma linha por imagem elegível de origem e método,
  predições, status, aplicação integral, sucessos e categoria pareada.
- `paired_comparison_summary.csv` e `paired_comparison.json`: métricas pareadas,
  discordâncias, estatísticas e quantidades ausentes.
- `asr_by_method.svg`, `paired_outcomes.svg`, `asr_gain_by_method.svg` e
  `asr_by_phase.svg`: comparação com o indivíduo, categorias, ganho e comparação
  entre fases, sempre com numeradores e denominadores. Matplotlib é usado quando
  disponível; instalações mínimas mantêm um gerador SVG sem dependências extras.
- `budget_prefix_comparison.csv`: pontos de trajetória em 36, 60 e 90, com flag
  indicando se o ponto foi atingido. Não são campanhas repetidas.

As trajetórias, `comparison.json` e os resumos de custos registram domínio válido
por cardinalidade, orçamento após indivíduos, consumo por nível, incompatíveis,
grupos eliminados pela poda, candidatos gerados não avaliados, falta de candidatos
em relação à quota e razão da parada. As categorias não devem ser somadas como
se todas estivessem dentro do domínio: incompatíveis já estão fora dele.
Uma quota é capacidade de exploração; sua sobra não representa medições.

Beam e cada semente aleatória recebem o mesmo limite lógico, incluindo indivíduos
e consultas ao cache. O total físico continua separado. Domínio menor que o
orçamento gera aviso. Referência truncada não é declarada completa nem ótima.
793 cobre o limite teórico de 12 candidatos e cardinalidade quatro; outras
configurações exigem nova contagem do domínio efetivo.

Uma trajetória configurada com 90 observada no ponto 36 pode visitar outros grupos
que uma campanha configurada originalmente com 36: as quotas dependem do total.
Comparar essas políticas exige execuções separadas, explicitamente configuradas.

## Verificação e exemplo reproduzível

```powershell
python -m pytest -q
python validation/paired_validation_demo.py
```

O exemplo em `validation/paired_validation_synthetic` atribui deliberadamente dez
resultados: 3 compartilhados, 5 novos, 1 perdido e 1 insucesso compartilhado.
Produz ASRs 40% e 80%, ganho 40 p.p., expansão líquida 4, expansão 5/6 e retenção
3/4. O manifesto o identifica como **sintético**, com zero medições de hardware.
Os resultados reais devem ser lidos da futura campanha auditada.
