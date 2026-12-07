"""Compile changed translation units with the local cached ESP-IDF environment.

No build-system downloads, linking, flashing, or generated header replacement.
"""
from pathlib import Path
import json
import subprocess
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objects", action="store_true", help="Build RISC-V object files; still no linking or flash")
    parser.add_argument("--out", type=Path, help="Separate evidence directory; preserve previous validation artifacts")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.out.resolve() if args.out else root / "validation"
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / ("v3_firmware_objects.json" if args.objects else "v3_firmware_checks.json")
    compiler = root / "firmware/.platformio-core/packages/toolchain-riscv32-esp/bin/riscv32-esp-elf-g++.exe"
    if not compiler.exists():
        raise SystemExit("Cached RISC-V compiler unavailable; run the documented normal build instead.")
    reports = []
    for mode in ("adaptive", "conventional"):
        base = root / f"validation/balanced_firmware_{mode}.rsp"
        flags = base.read_text().splitlines()
        for filename in ("main_unified.cpp", "register_fi.cc", "adaptive_protocol.cc"):
            if mode == "conventional" and filename == "adaptive_protocol.cc":
                continue
            rsp = output / f"v3_{mode}_{filename}.rsp"
            source_flags = list(flags[:-1])
            if args.objects:
                source_flags = ['"-c"' if flag == '"-fsyntax-only"' else flag for flag in source_flags]
                obj = output / f"v3_{mode}_{filename}.o"
                source_flags += ['"-o"', '"' + obj.as_posix() + '"']
            rsp.write_text("\n".join(source_flags + ['"' + (root / "firmware/src" / filename).as_posix() + '"']))
            try:
                result = subprocess.run([str(compiler), "@" + str(rsp)], cwd=root, capture_output=True,
                                        text=True, timeout=300)
            except subprocess.TimeoutExpired:
                reports.append({"mode": mode, "source": filename, "exit_code": None,
                                "scope": "compiler timeout; translation unit remains unverified"})
                report_path.write_text(json.dumps(reports, indent=2))
                continue
            (output / f"v3_{mode}_{filename}.log").write_text(result.stdout + result.stderr)
            reports.append({"mode": mode, "source": filename, "exit_code": result.returncode,
                            "scope": "RISC-V object compilation with cached ESP-IDF; no linking/flash" if args.objects
                                     else "RISC-V syntax checking with cached ESP-IDF; no linking/flash"})
            report_path.write_text(json.dumps(reports, indent=2))
    report_path.write_text(json.dumps(reports, indent=2))
    print(json.dumps(reports, indent=2))
    if any(r["exit_code"] != 0 for r in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
