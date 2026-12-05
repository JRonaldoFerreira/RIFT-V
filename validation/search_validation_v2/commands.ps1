# Comandos de execucao real; revisar e executar explicitamente.
Set-Location C:\Downloads\tinymlfi\framework_jose
$pool = Join-Path $env:USERPROFILE '.keras\datasets\mnist.npz'
$sfiCfg = 'configs/registerfi_sfi_balanced_com3.yaml'
$sfiRun = 'runs/registerfi_sfi_balanced_com3_search_validation_v2'
$discoveryCfg = 'configs/registerfi_adaptive_balanced_com3.yaml'
$discoveryRun = 'runs/transition_discovery_balanced_com3_search_validation_v2'
$generated = 'configs/generated_search_validation_v2'

# 1. Somente host: preparar 400 imagens e revisar custo/capacidade.
python -m riftv.cli $sfiCfg --step balanced-dataset --step sfi-plan --mnist-pool $pool --run-dir $sfiRun

# 2. SFI convencional longa: executar apenas quando estiver pronto.
python -m riftv.cli $sfiCfg --step prepare --step build --step flash --run-dir $sfiRun
python -m riftv.cli $sfiCfg --step run --step analyze --run-dir $sfiRun

# 3. Host: auditar, descobrir transicoes e congelar a escolha X -> Y no YAML.
python -m riftv.cli $discoveryCfg --step adaptive-audit --step adaptive-transition-scan --run-dir $discoveryRun
python -m riftv.cli $discoveryCfg --step adaptive-transition-generate --transition 3:4 --generated-dir $generated --run-dir $discoveryRun

# 4. Preparar o conjunto independente antes de compilar o firmware adaptativo.
$cfg = Join-Path $generated 'adaptive_3_to_4.yaml'
$run = 'runs/adaptive_3_to_4_search_validation_v2'
python -m riftv.cli $cfg --step validation-dataset --mnist-pool $pool --run-dir $run
python -m riftv.cli $cfg --step prepare --step build --step flash --run-dir $run

# 5. Busca e congelamento; sem inferencias nas imagens independentes.
python -m riftv.cli $cfg --step adaptive-search --run-dir $run --adaptive-progress plain

# 6. Somente validacao independente; a mesma chamada retoma avaliacao interrompida.
python -m riftv.cli $cfg --step adaptive-evaluate --run-dir $run --adaptive-progress plain
