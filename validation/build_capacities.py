import os, json
from pathlib import Path
from riftv.config import load_config
from riftv.experiment import Experiment
os.environ['PATH'] = r'C:\Users\ronal\.platformio\penv\Scripts' + os.pathsep + os.environ.get('PATH','')
os.environ['PLATFORMIO_CORE_DIR'] = str(Path('firmware/.platformio-core').resolve())
results=[]
for size in (1, 5):
    cfg=load_config('configs/registerfi_adaptive_com3_20261202.yaml')
    cfg.adaptive.max_group_size=size
    exp=Experiment(cfg)
    exp.out_dir=Path(f'validation/esp32_capacity_{size}').resolve()
    print('BUILD CAPACITY', size, flush=True)
    exp.prepare()
    from riftv.builder import build
    build(cfg, "register", extra_args=["-j", "1"])
    exp._record_build()
    results.append({'capacity':size,'built':True,'run_dir':str(exp.out_dir)})
    Path('validation/build_results.json').write_text(json.dumps(results,indent=2))
print('BUILDS FINISHED',flush=True)
