"""Real-device application smoke check using declared historical SFI coordinates only.
Not an adaptive search, a holdout evaluation, or evidence of algorithm superiority.
Run from the repository root after the compile, cached-dependency link and image checks.
"""
import os, sys, json, hashlib, shutil, subprocess
from pathlib import Path
from dataclasses import asdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from riftv.config import load_config
from riftv.experiment import Experiment
from riftv.adaptive_campaign import AdaptiveCampaign, _append
from riftv.adaptive_search import RegisterFault, canonical_group, signature
from riftv.adaptive_sfi import sha256

root=Path.cwd()
results=json.loads((root/"validation/linked_firmware/results.json").read_text())
image=next(r for r in results if r["capacity"]==5 and r["link_returncode"]==0 and r["image_info_returncode"]==0)
if sha256(Path(image["binary"])) != image["binary_sha256"]:
    raise RuntimeError("Firmware image changed after verification.")
prior=root/"runs/hardware_com3_pilot_20261202"
audit=json.loads((prior/"sfi_source_manifest.json").read_text())
source=Path(audit["source_csv"])
if sha256(source)!=audit["source_csv_sha256"]:
    raise RuntimeError("Historical SFI source changed; the old ranking cannot be reused.")
ranking=json.loads((prior/"sfi_ranking.json").read_text())
members=[RegisterFault(**r["fault"]) for r in ranking
         if (r["fault"]["op"],r["fault"]["slot"],r["fault"]["slots"])==(3,0,1)][:5]
if len(members)!=5:
    raise RuntimeError("Five compatible historical SFI coordinates are required.")
canonical_group(members)
cfg=load_config("configs/registerfi_adaptive_com3_20261202.yaml")
cfg.adaptive.max_group_size=5
cfg.adaptive.initial_sfi_csv=str(source)
cfg.adaptive.initial_sfi_manifest=str(source.parent/"run_manifest.json")
cfg.serial.job_timeout_max_s=10
out=root/"validation/hardware_application_smoke"
out.mkdir(parents=True,exist_ok=True)
if (out/"application_report.json").exists():
    raise RuntimeError("Preserve the existing hardware report and choose a new output directory.")
audit["validation_usage"]="Historical SFI coordinates for application evidence only; strict search remains blocked."
(out/"sfi_source_manifest.json").write_text(json.dumps(audit,indent=2))
(out/"runtime_adaptive_config.json").write_text(json.dumps(asdict(cfg.adaptive),indent=2))
report={"scope":"Real serial protocol and application evidence on two search images per group; no holdout or adaptive search.",
        "historical_search_ready":audit["search_ready"],"source_blockers":audit["blockers"],
        "source_csv":str(source),"source_csv_sha256":sha256(source),
        "ranking_sha256":sha256(prior/"sfi_ranking.json"),
        "configured_comparison_pool_unchanged":True,
        "validation_group_rule":"First five historical SFI ranking members in operator 3, slot 0 of 1.",
        "members":[asdict(f) for f in members],"firmware_build":image,"rows":[]}
def save():
    (out/"application_report.json").write_text(json.dumps(report,indent=2))
save()
os.environ["PATH"]=r"C:\Users\ronal\.platformio\penv\Scripts"+os.pathsep+os.environ.get("PATH","")
os.environ["PLATFORMIO_CORE_DIR"]=str(root/"firmware/.platformio-core")
flash_command=[r"C:\Users\ronal\.platformio\penv\Scripts\python.exe",
    str(root/"firmware/.platformio-core/packages/tool-esptoolpy/esptool.py"),
    "--chip","esp32c6","--port","COM3","--baud","460800",
    "--before","default_reset","--after","hard_reset","write_flash",
    "--flash_mode","dio","--flash_freq","80m","--flash_size","4MB",
    "0x10000",image["binary"]]
subprocess.run(flash_command,check=True,timeout=180)
campaign=AdaptiveCampaign(cfg,out)
try:
    campaign._connect()
    report["capabilities"]=campaign.client.capabilities
    if campaign.client.firmware_hash != image["elf_sha256"]:
        raise RuntimeError("Running firmware does not match the verified ELF.")
    golden=campaign.client.golden
    eligible=[i for i in campaign.split["search"] if golden[i]["label"]==golden[i]["pred_class"]]
    images=[next(i for i in eligible if golden[i]["label"]==cfg.adaptive.source_class),
            next(i for i in eligible if golden[i]["label"]!=cfg.adaptive.source_class)]
    report["search_images"]=images
    save()
    for size in range(1,6):
        group=canonical_group(members[:size])
        for image in images:
            row=campaign.client.run_image(group,image)
            record={"cardinality":size,"group_signature":signature(group),**row}
            report["rows"].append(record)
            _append(out/"observations.jsonl",record)
            save()
            print("OBSERVED",size,image,row["status"],row["applied_mask"],flush=True)
    campaign.client.clear_group()
    report["complete"]=True
except Exception as exc:
    report["complete"]=False
    report["error"]=str(exc)
    raise
finally:
    save()
    if campaign.client:
        campaign.client.stream.close()
