"""Incremental firmware link: fresh application objects, unchanged cached IDF/TFLM deps.
Does not modify the archived reference build. No new dependency source is synthesized.
"""
import json,re,shlex,subprocess,sys,hashlib
from pathlib import Path
root=Path.cwd()
prior=root/"runs/_verification/firmware_adaptive"
build=prior/".pio/build/registerfi"
out=root/"validation/linked_firmware"
out.mkdir(exist_ok=True)
text=(build/"build.ninja").read_text()
start=text.index("build tflmfi.elf:")
block=text[start:].split("\n\n",1)[0]
def var(name):
    value=re.search(r"^  "+name+r" = (.*)$",block,re.M).group(1)
    return shlex.split(value.replace("$:",":"),posix=False)
flags=var("FLAGS")+var("LINK_FLAGS")
paths=var("LINK_PATH")
libraries=[a for a in var("LINK_LIBRARIES") if a!="esp-idf/src/libsrc.a"]
# __pio_env is a PlatformIO flags-only component; it may have no actual archive.
libraries=[a for a in libraries if a!="esp-idf/__pio_env/lib__pio_env.a"]
missing=sorted(set(a for a in libraries if a.endswith(".a") and not (build/a).exists()))
if missing: raise RuntimeError("Missing cached dependencies: "+str(missing))
db=json.loads((build/"compile_commands.json").read_text())
compiler=shlex.split(db[0]["command"],posix=False)[0].strip('"')
extra=[build/"src"/f for f in ("fi_cycles.cc.o","memory_fi.cc.o","register_fi_trampoline.S.o")]
for p in extra:
    if not p.exists(): raise RuntimeError(str(p))
tflm_rsp=build/"longcmd-d8adb0b8683095dcd2e68f83aa2e30a6"
tflm=[str(prior/a.strip('"')) for a in shlex.split(tflm_rsp.read_text(),posix=False)]
results=[]
for capacity in (1,5,32):
    folder=out/f"capacity_{capacity}"
    folder.mkdir(exist_ok=True)
    elf=folder/"firmware.elf"
    fresh=[root/"validation/riscv_capacity"/f"capacity_{capacity}_{n}.o"
           for n in ("adaptive_protocol.cc","register_fi.cc","main_unified.cpp")]
    for p in fresh:
        if not p.exists(): raise RuntimeError(str(p))
    args=[a for a in flags if not a.startswith("-Wl,--Map=")]
    args+=["-Wl,--Map="+str(folder/"firmware.map"),"-L"+str(build),*paths,
           "-o",str(elf),*map(str,fresh),*map(str,extra),*tflm,*libraries]
    rsp=folder/"link.rsp"
    rsp.write_text("\n".join(json.dumps(a.replace("\\","/")) for a in args))
    print("LINK",capacity,flush=True)
    proc=subprocess.run([compiler,"@"+str(rsp)],cwd=build,capture_output=True,text=True,timeout=180)
    (folder/"link.log").write_text(proc.stdout+proc.stderr)
    results.append({"capacity":capacity,"link_returncode":proc.returncode,"elf":str(elf),
                    "scope":"fresh application objects; cached unchanged IDF/TFLM dependency objects"})
    (out/"results.json").write_text(json.dumps(results,indent=2))
    if proc.returncode:
        print(proc.stdout+proc.stderr,flush=True)
        raise SystemExit(proc.returncode)
    print("LINK_OK",capacity,flush=True)
