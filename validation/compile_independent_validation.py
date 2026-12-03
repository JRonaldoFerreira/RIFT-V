"""Prepare isolated 300-image headers and compile the production RV32 application.

Uses an existing compile database and unchanged cached SDK headers. No build
cache cleanup, SFI writes, linking, flashing or serial communication occurs.
"""
import json
import shlex
import shutil
import subprocess
from pathlib import Path

from riftv.config import load_config
from riftv.experiment import Experiment
from riftv.adaptive_sfi import sha256


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "validation/independent_validation_compile"
    source = out / "src"
    source.mkdir(parents=True, exist_ok=True)
    for item in (root / "firmware/src").iterdir():
        if item.is_file():
            shutil.copy2(item, source / item.name)
    cfg = load_config(root / "configs/registerfi_adaptive_com3_20261202.yaml")
    cfg.firmware.src_dir = str(source)
    experiment = Experiment(cfg)
    experiment.out_dir = out / "prepared"
    experiment.prepare()
    db = root / "runs/_verification/firmware_adaptive/.pio/build/registerfi/compile_commands.json"
    commands = json.loads(db.read_text())
    results = []
    for name in ("main_unified.cpp", "adaptive_protocol.cc", "register_fi.cc"):
        entry = next(c for c in commands if Path(c["file"]).name == name)
        args = [a.replace('\\"', '"').strip('"') for a in shlex.split(entry["command"], posix=False)]
        compiler = args.pop(0)
        filtered, i = [], 0
        while i < len(args):
            if args[i] in ("-o", "-c"):
                i += 2
                continue
            if args[i].startswith(("-DFI_DYNAMIC_GROUP", "-DMULTI_FI_MAX_COUNT", "-DFI_CAMPAIGN_", "-DFI_FAULT_", "-DFI_TRANSPORT_")):
                i += 1
                continue
            filtered.append(args[i])
            i += 1
        obj = out / (name + ".o")
        filtered = ["-I" + source.as_posix(), *filtered,
            "-DFI_CAMPAIGN_REGISTER=1", "-DFI_DYNAMIC_GROUP=1", "-DMULTI_FI_MAX_COUNT=4",
            "-DFI_FAULT_TRANSIENT=1", "-DFI_TRANSPORT_USB_SERIAL_JTAG=1", "-DFI_PROTOCOL_BAUD=460800",
            "-o", str(obj), "-c", str(source / name)]
        rsp = out / (name + ".rsp")
        rsp.write_text("\n".join(json.dumps(a.replace("\\", "/")) for a in filtered), encoding="utf-8")
        result = subprocess.run([compiler, "@" + str(rsp)], cwd=entry["directory"], capture_output=True, text=True, timeout=180)
        (out / (name + ".log")).write_text(result.stdout + result.stderr, encoding="utf-8")
        results.append({"source": name, "returncode": result.returncode,
                        "object_sha256": sha256(obj) if result.returncode == 0 else None})
        (out / "results.json").write_text(json.dumps({"scope": "RV32 objects; no link or HIL", "image_count": 300,
            "capacity": 4, "results": results}, indent=2), encoding="utf-8")
        print(name, result.returncode, flush=True)
        if result.returncode:
            print(result.stdout + result.stderr)
            raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
