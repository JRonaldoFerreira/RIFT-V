# RIFT-V

<div align="center">

**RIFT-V** stands for **R**untime-aware **I**njection of **F**aults in **T**inyML on RISC-**V**.

</div>

<br><br>



**RIFT-V** is a runtime-aware statistical fault injection framework for evaluating the reliability of TinyML inference on RISC-V microcontrollers.


---

RIFT-V provides a declarative workflow for bit-flip fault-injection campaigns on TensorFlow Lite Micro models running on RISC-V microcontrollers such as ESP32-C3 and ESP32-C6. It supports **register**, **memory**, Single Event Upset(SEU), MBU, and **hybrid** campaigns, with stratified statistical sampling, automatic C/C++ header generation, PlatformIO build/flash orchestration, UART capture, result classification, and physical memory analysis.

## Requirements

- Python >= 3.10
- A supported ESP32 RISC-V board with working USB/serial drivers
- A Python virtual environment, recommended for dependency isolation
- PlatformIO Core for firmware build and flash steps

The typical user workflow is intentionally simple: **edit a YAML configuration file and run `riftv ...`**. RIFT-V automatically selects the correct PlatformIO environment, generates the required headers, builds the firmware, flashes the board, captures results, and analyzes the campaign output.

## Recommended Installation

### 1. Create and activate a virtual environment

**PowerShell (Windows)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**bash (Linux/macOS)**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install the framework

**Recommended for most users**

```bash
pip install -e ".[all]"
```

This single command installs:

- The Python package `riftv` and the `riftv` command-line interface
- RIFT-V runtime dependencies
- Development and test dependencies
- TensorFlow, for quantization and test-subset generation
- PlatformIO Core, for firmware build and flash operations

**Alternative profiles**

Choose one of these instead of `[all]` if you want a smaller install:

- `pip install -e .` — framework, CLI, and runtime dependencies only
- `pip install -e ".[dev]"` — adds test/lint dependencies
- `pip install -e ".[tf]"` — adds TensorFlow
- `pip install -e ".[firmware]"` — adds PlatformIO Core

> USB/serial drivers and toolchain/SDK packages downloaded by PlatformIO remain operating-system dependent.

### 3. Quick verification

```bash
riftv --help
```

If this command works, the CLI installation is correct.

### 4. Optional: keep the PlatformIO cache inside the project

This is useful when you want to avoid relying on the user's global PlatformIO directory.

**PowerShell**

```powershell
$env:PLATFORMIO_CORE_DIR = "$PWD/firmware/.platformio-core"
```

**bash**

```bash
export PLATFORMIO_CORE_DIR="$PWD/firmware/.platformio-core"
```

## Project Structure

```text
riftv/                   # Main Python package
  cli.py                 # CLI entry point
  config.py              # YAML schema and configuration loader
  population.py          # Model introspection, population generation, and sampling
  experiment.py          # Orchestrator: prepare → build → flash → run → analyze
  headers.py             # C/C++ header generation for the firmware
  builder.py             # PlatformIO build and flash orchestration
  uart.py                # UART capture from firmware JSON-line streams
  classify.py            # Result classification: Masked, Critical, Crash, etc.
  analysis.py            # Physical memory analysis by tensor, operator, and offset
  adaptive_campaign.py   # Opt-in adaptive lifecycle, provenance, and holdout
  adaptive_protocol.py   # Dynamic UART groups, correlation, and reset recovery
  adaptive_sfi.py        # Audited import and ranking of conventional SFI seeds
  adaptive_search.py     # Beam search, random comparison, and checkpoints
  targeted_metrics.py    # Directed ASR, preservation, and application coverage

configs/                 # Example YAML configurations
  registerfi_example.yaml
  memoryfi_example.yaml
  hybrid_campaign.yaml
  multi_injection_memory_example.yaml
  multi_injection_register_example.yaml
  registerfi_sfi_seed.yaml
  registerfi_adaptive.yaml

firmware/                # ESP32 firmware project
  src/
    main_unified.cpp     # Unified firmware entry point selected by compile-time macros
    register_fi.cc/h     # Register fault-injection module
    memory_fi.cc/h       # Memory fault-injection module for model weights

tests/                   # Pytest test suite
models/                  # TFLite models and NPZ test subsets
runs/                    # Automatically generated campaign outputs
```

## Usage

### What users usually need to configure

In most cases, users only need to review these YAML fields:

- `model.tflite` — TFLite model to use
- `model.subset_npz` — test subset to embed into the firmware
- `campaign.type` — `register`, `memory`, or `hybrid`
- `serial.port` — serial port used by the board
- `serial.transport` — `uart0` or `usb_serial_jtag`
- `firmware.board` — PlatformIO board identifier, if different from the example

The rest of the pipeline is handled by RIFT-V.

### Recommended daily workflow

1. Choose or copy a YAML file from `configs/`
2. Adjust `serial.port` and `serial.transport`
3. Run the full pipeline

```bash
riftv configs/registerfi_example.yaml
```

This command automatically executes:

- `prepare()` — generates the population, statistical sample, and firmware headers
- `build()` — builds the firmware
- `flash()` — flashes the firmware to the board
- `run()` — captures UART output
- `analyze()` — classifies the collected results

It also automatically selects the correct PlatformIO environment based on `campaign.type`.

### Running individual steps

Use individual steps when debugging or repeating a specific phase:

```bash
riftv configs/registerfi_example.yaml --step prepare
riftv configs/registerfi_example.yaml --step build
riftv configs/registerfi_example.yaml --step flash
riftv configs/registerfi_example.yaml --step run
riftv configs/registerfi_example.yaml --step analyze

# Rebuild results.csv from results.jsonl
riftv configs/memoryfi_example.yaml --step rebuild-csv --run-dir runs/my_run

# Analyze an existing run
riftv configs/memoryfi_example.yaml --step analyze --run-dir runs/my_run
```

### CLI vs. Python API

- Use the **CLI** (`riftv`) for the standard campaign workflow
- Use the **Python API** (`import riftv`) when integrating RIFT-V into notebooks, custom scripts, or larger automation pipelines

### Programmatic usage

The main lifecycle is `prepare()` → `build()` → `flash()` → `run()` → `analyze()`.

If you already have a compatible int8 `.tflite` model and `.npz` test subset, you can start directly from `prepare()`. If you still need to convert a Keras/SavedModel model or generate a test subset, use the optional `quantize_model()` and `prepare_test_subset()` phases first.

```python
from riftv import load_config, Experiment

cfg = load_config("configs/memoryfi_example.yaml")
exp = Experiment(cfg)

# Optional — only needed when generating these files from a model or dataset:
# exp.quantize_model("models/my_model.h5", dataset_name="fashion_mnist")
# exp.prepare_test_subset(subset_size=100, dataset_name="fashion_mnist")

exp.prepare()
exp.build()
exp.flash()
exp.run()
exp.analyze()
```

To execute the full pipeline in one call:

```python
from riftv import load_config, Experiment

cfg = load_config("configs/registerfi_example.yaml")
exp = Experiment(cfg)
exp.execute()
```

### External scripts

If a user activates the Python environment where RIFT-V is installed and runs a script with that Python interpreter, RIFT-V automatically resolves:

- The PlatformIO executable from the active environment
- The local `PLATFORMIO_CORE_DIR`, which defaults to `firmware/.platformio-core`

This means users can create Python scripts **outside the repository**, as long as:

- The environment with RIFT-V (`riftv`) is active
- The script imports `riftv`
- The YAML file correctly points to `firmware/src`

Manual `PATH` or `PLATFORMIO_CORE_DIR` configuration is not required for the normal programmatic workflow.

### Example: running a script outside the repository

```python
from pathlib import Path
from riftv import load_config, Experiment

config_path = Path(r"C:\path\to\RIFT-V\configs\registerfi_example.yaml")

cfg = load_config(config_path)
exp = Experiment(cfg)
exp.execute()
```

Example execution:

```powershell
python C:\my_scripts\run_registerfi.py
```

## YAML Configuration

Each experiment is defined by a YAML file with the following sections:

| Section | Description |
|---------|-------------|
| `experiment` | Experiment name and description |
| `model` | Paths to the `.tflite` model and `.npz` subset |
| `campaign` | Campaign type, fault duration, target operators, and model-specific options |
| `sampling` | Stratified sampling method, confidence, margin, prior probability, seed, and grouping columns |
| `adaptive` | Optional directed RegisterFI search; disabled by default |
| `firmware` | Firmware source directory, PlatformIO platform, board, framework, and target |
| `serial` | Serial port, baud rate, boot timeout, and transport mode |
| `output` | Output directory and generated formats |

See the examples in `configs/`, especially:

- `registerfi_example.yaml`
- `memoryfi_example.yaml`
- `hybrid_campaign.yaml`
- `memoryfi_esp32_c6_example.yaml`
- `memoryfi_esp32_c3_supermini_example.yaml`

### Serial transport (`serial.transport`)

The communication channel between firmware and host depends on **how the board's USB connector is wired**.

| Value | When to use | DTR/RTS reset |
|-------|-------------|---------------|
| `uart0` | Boards with a USB-UART bridge such as CP2102, CH340, or FTDI | Automatically enabled |
| `usb_serial_jtag` | Boards whose USB connector is wired directly to the native USB Serial/JTAG peripheral, such as ESP32-C3 Super Mini or ESP32-C6/H2/P4 native USB boards | Disabled, because DTR/RTS reset does not work without a bridge |

When `transport: usb_serial_jtag`:

- The builder injects `-DFI_TRANSPORT_USB_SERIAL_JTAG=1` and `CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y` into `sdkconfig`
- The firmware uses the `usb_serial_jtag` driver instead of `UART0`
- The host skips DTR/RTS toggling and waits for the firmware boot event

Related optional fields:

```yaml
serial:
  port: COM17
  baud: 460800
  transport: usb_serial_jtag
  run_port: COM17              # Capture port, if different from the flash port
  reset_before_capture: null   # null=auto, true=force DTR/RTS, false=never
  boot_timeout_s: 30

  # ---- Hang recovery cascade --------------------------------------
  # When a faulted job fails to ack and the firmware does not reboot
  # on its own, the host runs a reset cascade (DTR/RTS, USB-JTAG,
  # serial BREAK, watchdog wait).  The strategy that produced a fresh
  # boot event is recorded per-row in ``recovery_method``.
  max_hang_recoveries: 3       # forced HW-reset attempts per hang
  hang_recovery_delay_s: 2.0   # delay between attempts (seconds)

  # ---- Adaptive per-job timeout -----------------------------------
  # The host measures the worst inter-result gap during the golden
  # phase and uses ``max_gap × safety_factor`` as the per-job
  # timeout, clamped into [min_s, max_s].  This avoids waiting an
  # arbitrary 60 s on tiny models while leaving headroom on larger
  # ones.  Set ``job_timeout_safety_factor`` to ``null`` to disable
  # calibration and pin the timeout to ``job_timeout_max_s``.
  job_timeout_safety_factor: 20.0
  job_timeout_min_s: 1.0
  job_timeout_max_s: 60.0
```

> To identify the correct transport, inspect the board's USB interface. If it uses CP2102, CH340, CH343, FT232, or a similar bridge, choose `uart0`. If the connector is wired directly to the SoC's native USB peripheral, choose `usb_serial_jtag`.

#### Identifying the transport in Windows Device Manager

The COM-port name assigned by Windows is often a strong indicator:

| Device Manager name | Type | `transport` |
|---------------------|------|-------------|
| *"USB Serial Device"* using the generic `usbser.sys` driver | Native USB CDC / USB Serial-JTAG | `usb_serial_jtag` |
| *"USB-Enhanced-SERIAL CH343"* or *"USB-SERIAL CH340"* | WCH USB-UART bridge | `uart0` |
| *"Silicon Labs CP210x USB to UART Bridge"* | Silicon Labs USB-UART bridge | `uart0` |
| *"USB Serial Port"* | FTDI USB-UART bridge | `uart0` |

Tested examples:

- `ESP32-C3 Super Mini` → *"USB Serial Device (COM17)"* → `transport: usb_serial_jtag`
- `ESP32-C6 DevKitC WiFi ZigBee N4` → *"USB-Enhanced-SERIAL CH343 (COM18)"* → `transport: uart0`

## Adaptive RegisterFI (opcional)

As buscas adaptativas mostram progresso por método, grupo e imagem, cache,
melhor resultado e ETA. O modo padrão funciona no PowerShell; use
`--adaptive-progress plain` para linhas periódicas ou `--adaptive-progress off`
para desativar somente a apresentação. Configuração, exemplos e a compatibilidade
de checkpoints estão em [Acompanhamento de progresso](docs/adaptive_progress.md).

Progresso global, limites de crashes por grupo, tratamento conservador de
avaliações incompletas e relatórios separados de efetividade, generalização e
preservação estão em [Execução adaptativa e validade experimental](docs/adaptive_resilience.md).
Os YAMLs operacionais `configs/registerfi_adaptive_com3_20261202.yaml` e
`configs/registerfi_adaptive_resilient_com3.yaml` habilitam a política de crashes.
Os snapshots das campanhas históricas continuam preservados nos seus diretórios.

O modo estatístico continua sendo o padrão: os YAMLs existentes e o comando
`riftv configs/registerfi_example.yaml` mantêm o fluxo
`prepare -> build -> flash -> run -> analyze`. Omitir `adaptive` ou definir
`adaptive.enabled: false` mantém esse comportamento, incluindo MemoryFI, híbrido
e grupos estáticos. O modo adaptativo é ativado apenas por `adaptive.enabled: true`
em uma campanha `register`.

O modo adaptativo recebe grupos de 1 até `adaptive.max_group_size` bits pela UART
sem recompilar entre candidatos. O limite técnico é 32 membros. O host confirma
indivíduos descobertos em uma SFI convencional e expande o beam nível a nível
usando os resultados observados. Compara com grupos aleatórios por semente e uma
referência de orçamento independente, congela os vencedores e permite holdout.
A política de orçamento, o pseudocódigo, os limites e os comandos estão em
[Adaptive RegisterFI multinível](docs/adaptive_multilevel.md).
O alvo padrão é a transição de classe `1 -> 8`; origem/alvo são configuráveis.

### Execução no PowerShell

Revise modelo, subconjunto, placa, porta e transporte nos dois YAMLs abaixo.
Os exemplos usam ESP32-C6, `COM18` e ponte USB-UART (`uart0`); uma conexão USB
nativa requer `usb_serial_jtag`. Use diretórios novos para experimentos novos.

```powershell
# 1. SFI estatística convencional, com falhas individuais e golden.
riftv configs/registerfi_sfi_seed.yaml

# 2. Auditar a origem e gerar ranking rastreável ao CSV (sem acessar a placa).
riftv configs/registerfi_adaptive.yaml --step adaptive-audit

# 3. Preparar, compilar e gravar UM binário com grupos dinâmicos.
riftv configs/registerfi_adaptive.yaml --step prepare --step build --step flash

# 4. Piloto: duas configurações distintas no mesmo binário, com ACK e bitmaps.
# Use uma pasta separada da busca, para não confundir seus custos/checkpoints.
riftv configs/registerfi_adaptive.yaml --step adaptive-pilot --run-dir runs/adaptive_pilot

# 5. Busca, comparações e retomada (mesma configuração/firmware/dados).
riftv configs/registerfi_adaptive.yaml --step adaptive-search
riftv configs/registerfi_adaptive.yaml --step adaptive-search --run-dir runs/adaptive_register_1_to_8

# 6. Holdout somente depois de congelar os grupos em best_group.json.
riftv configs/registerfi_adaptive.yaml --step adaptive-evaluate --run-dir runs/adaptive_register_1_to_8
```

`riftv configs/registerfi_adaptive.yaml` faz auditoria obrigatória, preparação,
build/flash e busca. O holdout é uma etapa explícita. A API Python oferece
`Experiment.adaptive_audit()`, `adaptive_pilot()`, `adaptive_search()` e
`adaptive_evaluate()`. `run()` em uma configuração adaptativa executa a busca.

### Origem SFI e separação de dados

`adaptive.initial_sfi_csv` aponta para `classified_results.csv` ou `results.csv`
de uma campanha RegisterFI **individual**. O importador usa coordenadas reais,
golden, status e evidência de injeção; `Critical` nunca é interpretado como uma
transição dirigida. Os relatórios incluem linhas/fault IDs de origem, exclusões,
contagens e ranking exploratório. `ra`, `sp` e `gp` são excluídos apenas do piloto.

Para reaproveitar diretamente o experimento histórico citado, use
`configs/registerfi_adaptive_historical.yaml`. Ele aponta para
`analysis_runs/lenet5_registerfi_mnist_crash_until_1_20260513_064149/classified_results.csv`
e para seu `run_manifest.json`, mantendo a campanha dirigida `1 -> 8`, o limite
de grupos até 4 e a conexão USB nativa no `COM3`.

```powershell
# somente auditoria/ranking, sem placa
riftv configs/registerfi_adaptive_historical.yaml --step adaptive-audit

# confirmação física dos candidatos históricos no firmware adaptativo já gravado
riftv configs/registerfi_adaptive_historical.yaml --step adaptive-pilot --run-dir runs/historical_pilot_com3

# busca completa; será liberada somente quando a origem tiver proveniência completa
riftv configs/registerfi_adaptive_historical.yaml --step adaptive-search --run-dir runs/historical_search_com3
```

As novas campanhas arquivam YAML, hashes do modelo/subconjunto/CSV e os binários
do build no diretório da execução. Uma origem de busca precisa desses artefatos
e de hashes compatíveis em `run_manifest.json`. Não se exige que o binário SFI
seja igual ao adaptativo: os indivíduos são reconfirmados no novo firmware.
O hash retornado pelo protocolo identifica o ELF via `esp_app_get_description`;
ele permanece igual entre grupos e integra a identidade do checkpoint.

Os CSVs históricos em `analysis_runs` podem ser auditados e produzir um ranking,
mas seus manifests atuais não têm hash do firmware. `adaptive-audit` registra
essa lacuna em `sfi_source_manifest.json`; `adaptive-search` bloqueia a origem
incompleta. Não preencha hashes retrospectivos por suposição: execute uma nova
SFI ou recupere os artefatos originais verificáveis. `adaptive-pilot` permite
testar coordenadas históricas auditáveis, conservando essa limitação no relatório.

Antes do ranking, o host congela IDs de busca e holdout em `dataset_split.json`.
Por padrão, usa divisão estratificada reproduzível com `seed` e
`holdout_fraction`; é possível fornecer **ambas** as listas `search_image_ids` e
`holdout_image_ids`. Somente IDs de busca entram no ranking e no score da busca.
Todas as imagens já devem estar no mesmo NPZ/firmware. Um holdout exposto em
análises anteriores não se torna independente por essa divisão: para avaliação
final independente, prepare dados novos antes da campanha SFI. Após avaliar o
holdout, a sessão não aceita novas etapas de otimização.

### Métricas, orçamento e arquivos

ASR integral considera somente imagens da classe de origem com golden correto;
crashes, timeouts e grupos parcialmente aplicados contam como não sucessos.
ASR condicional usa apenas inferências concluídas com aplicação completa. A
preservação usa controles de outras classes com golden correto. Disponibilidade,
cobertura de aplicação, status, contagens brutas e intervalos de Wilson descritivos
acompanham os percentuais. Esses intervalos não justificam generalização após
seleção adaptativa.

`max_group_evaluations` limita cada método, incluindo os indivíduos confirmados.
O mesmo cache de observações é compartilhado pelas comparações; as sementes
aleatórias mudam a ordem de seleção, sem tratar imagens repetidas como novas
observações independentes. O beam pode parar ao alcançar `target_asr` sob os
limiares de disponibilidade/aplicação configurados. O orçamento comum padrão é
90; o da referência é `adaptive.exhaustive.max_group_evaluations`, padrão 793.
`domain: full_pool` usa todo o pool; `reduced_pool` exige `pool_size` explícito
e aplica esse mesmo domínio a todos os métodos. `exhaustive_complete` só é
verdadeiro após avaliar todos os grupos válidos. Os custos SFI ficam separados.
O custo distingue grupos únicos medidos, avaliações lógicas de cada método,
inferências despachadas, recuperações, tempo no host e `device_execution_us`
dos jobs que devolveram resultado. O tempo de jobs que travaram e o aumento
incremental de Flash/RAM entre builds exigem medição adicional na placa.

Arquivos principais: `manifest.json`, `sfi_source_manifest.json`,
`sfi_ranking.csv/json`, `protocol.jsonl`, `candidates.jsonl`,
`observations.csv/jsonl`, `scores.csv`, `score_vs_evaluations.csv`,
`checkpoint.json`, `comparison.json`, `best_group.json` e `holdout_report.json`.
Interrupções retomam grupos confirmados pelo cache; uma avaliação incompleta
é refeita com outro `evaluation_id`, preservando suas tentativas no log.

### Protocolo e limites

O build adaptativo acrescenta `FI_DYNAMIC_GROUP=1` e deriva `MULTI_FI_MAX_COUNT`
de `adaptive.max_group_size` (1..32). Capabilities anuncia a capacidade real
e o buffer de 4096 bytes; o host verifica ambos antes de transmitir candidatos.
`capabilities`, `set_group`, `run_dynamic` e `clear_group` usam JSONL com `seq`,
grupo/imagem, `boot_id` e hash do firmware. O parser bounded rejeita entradas
inválidas, duplicatas, linhas truncadas e payloads excessivos. Os grupos ficam
em RAM estável; `set_group` só configura. Cada inferência inicializa o bitmap,
e a ISR marca o membro quando aplica seu bit-flip. Máscaras `1` e `3` comprovam,
respectivamente, aplicação de um indivíduo e de ambos os membros de um par.

Todos os membros de um grupo devem ter o mesmo operador, slot e número de slots. Após reset,
o cliente refaz capabilities/golden/perfilamento e reenvia o grupo; a tentativa
que falhou continua registrada como falha. Uma mudança no golden ou no binário
interrompe a sessão. Uma recuperação impossível conserva o log e interrompe a
busca, sem sintetizar sucessos.

```powershell
python -m pytest tests -q
# O teste nativo do parser usa g++ e os fontes cJSON do ESP-IDF em cache,
# ou IDF_PATH. É ignorado quando essas dependências não estão disponíveis.
```

A validação em mocks ou compilação não comprova aplicação física de bits.
Execute o piloto na placa para verificar máscaras, recuperação e compatibilidade
entre um indivíduo estático e o mesmo indivíduo dinâmico. Não há alegação de
mínimo global de bits, garantia de ASR ou portabilidade HIL para ESP32-C3.

Validação histórica anterior à generalização multinível: **42 testes aprovados e 11 ignorados**, incluindo
parser C++ nativo; sintaxe RISC-V verificada nos modos memória, registradores
estáticos e dinâmicos. O build adaptativo completo para ESP32-C6 foi concluído,
incluindo linkedição, bootloader, partições, ELF e BIN. A imagem passou na
verificação de checksum e hash do esptool. Foi usado um projeto isolado com
dependências locais (PlatformIO espressif32 6.13.0, ESP-IDF 5.5.3, GCC 14.2.0,
TFLM 1.3.5 e ESP-NN 1.2.1), compilando a aplicação e suas dependências.
O builder usa arquivo de argumentos na geração do script de link para contornar
o limite de comando do Windows; também encaminha os defaults ao CMake e aplica
flash de 4MB e UART0 de 460800 baud conforme o YAML.
Os artefatos e o relatório estão em `runs/_verification/complete_adaptive/`, e o
pacote de gravação em `runs/_verification/adaptive_esp32c6_firmware.zip`.
Aquela validação não incluiu testes físicos na ESP32. Os resultados da versão
multinível estão em [validation/implementation_report.md](validation/implementation_report.md).

## Result Classification

Each fault-injection result is classified into one of the following categories:

| Class | Meaning |
|-------|---------|
| **Masked** | Output is identical to the golden reference |
| **Acceptable** | Same predicted class, with less than 5% confidence variation |
| **Good** | Faulted result improves a wrong golden prediction |
| **Observed** | Predicted class differs from the golden reference but remains correct with high confidence |
| **Warning** | Same predicted class with a significant confidence drop |
| **Critical** | Wrong predicted class or very low confidence |
| **Crash** | Firmware did not complete inference but rebooted on its own |
| **Hang** | Firmware stopped responding and required a forced HW reset to recover (`status == "fatal_hang"`) |
| **NoInjection** | Register campaign result where the requested injection did not actually occur |

## Result Auditing & Recovery

Every row written to `results.jsonl` / `results.csv` carries host-side audit
fields that distinguish a *Completed* job from a *Crash*, a *Hang*, or an
inferred sibling row, and that record which recovery strategy brought the
chip back when needed:

| Field | Meaning |
|-------|---------|
| `elapsed_ms` | Wall-clock between `run_job` send and `job_ack` (or timeout). `null` for inferred rows that were never dispatched. |
| `timeout_ms` | Per-job timeout in effect when the row was produced. |
| `boot_seen` | `true` when a `{"event":"boot"}` was observed for this fault (during the job, during the natural-reboot wait, or as part of the HW-reset cascade). |
| `result_seen` | `true` when the firmware emitted a `result` for this specific job. |
| `job_ack_seen` | `true` when the firmware emitted `job_ack` for this specific job. |
| `recovery_method` | Stable id of the strategy that recovered the chip: `none`, `natural_boot`, `dtr_rts_classic`, `usb_jtag_serial`, `serial_break`, or `watchdog_wait`. Inherited by inferred rows so the whole fault carries the same characterization. |
| `inferred` | `true` for rows synthesized after a deterministic fault crash (image was *not* actually dispatched — its `recovery_method` and `boot_seen` are inherited from the parent crash, while `elapsed_ms`/`result_seen`/`job_ack_seen` stay null/false). |

The recovery cascade itself is configurable in
`serial.{max_hang_recoveries, hang_recovery_delay_s}`; it tries DTR/RTS,
USB-JTAG, serial BREAK and the firmware watchdog in that order, and the
*first* strategy that produces a fresh boot event is the one recorded.

The per-job timeout is calibrated automatically from the golden phase
(see `job_timeout_safety_factor` in the YAML reference), so tiny models
do not pay an arbitrary 60 s wall-clock penalty per crashed job.

## Physical Analysis

The `analysis` module supports physical-space analysis of fault criticality:

- Criticality by tensor and operator
- Binning by physical offset in the serialized model blob
- Tensor × offset heatmap data
- Contiguity analysis across adjacent tensors
- Semantic vs. physical criticality comparison
- Bit-position vulnerability analysis

```python
from riftv import generate_physical_report

report = generate_physical_report("runs/my_campaign/")
print(report.summary())
report.save("runs/my_campaign/")
```

## PlatformIO Environments

The `firmware/platformio.ini` file defines two campaign build environments:

- **`registerfi`** — defines `FI_CAMPAIGN_REGISTER=1`
- **`memoryfi`** — defines `FI_CAMPAIGN_MEMORY=1`

RIFT-V automatically selects the correct environment based on `campaign.type`.

## Tests

```bash
pip install -e ".[dev]"
pytest tests/
```

### Validação independente e comparação por imagem

O experimento COM3 agora usa 90 avaliações heurísticas, referência de até 793 grupos e um dataset separado de 100 imagens de origem e 100 controles. A SFI original e seus hashes são preservados. A avaliação final produz métricas e gráficos pareados contra best_single, com grupos congelados antes do holdout e da validação. Veja [configuração, preparação e comandos](docs/adaptive_independent_validation.md). O piloto de 36 avaliações permanece disponível em configs/registerfi_adaptive_pilot36.yaml.
