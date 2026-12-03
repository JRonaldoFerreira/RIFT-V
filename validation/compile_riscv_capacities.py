"""Compile production application sources for RV32 using locally cached IDF headers.
This checks object generation, not a complete firmware link or a physical injection.
"""
import json, shlex, subprocess
from pathlib import Path

root=Path.cwd()
db=root/"runs/_verification/firmware_adaptive/.pio/build/registerfi/compile_commands.json"
commands=json.loads(db.read_text())
out=root/"validation/riscv_capacity"
out.mkdir(exist_ok=True)
results=[]
for capacity in (1,5,32):
    for name in ("adaptive_protocol.cc","register_fi.cc","main_unified.cpp"):
        entry=next(c for c in commands if Path(c["file"]).name==name)
        args=shlex.split(entry["command"],posix=False)
        args=[a.replace('\\\"','"').strip('"') for a in args]
        compiler=args.pop(0)
        output=out/f"capacity_{capacity}_{name}.o"
        filtered=[]
        i=0
        while i<len(args):
            if args[i] in ("-o","-c"):
                i+=2
                continue
            if args[i].startswith(("-DFI_DYNAMIC_GROUP","-DMULTI_FI_MAX_COUNT","-DFI_CAMPAIGN_","-DFI_FAULT_","-DFI_TRANSPORT_")):
                i+=1
                continue
            filtered.append(args[i])
            i+=1
        filtered=["-I"+(root/"firmware/src").as_posix(),*filtered,
                  "-DFI_CAMPAIGN_REGISTER=1","-DFI_DYNAMIC_GROUP=1",
                  f"-DMULTI_FI_MAX_COUNT={capacity}","-DFI_FAULT_TRANSIENT=1",
                  "-DFI_TRANSPORT_USB_SERIAL_JTAG=1","-DFI_PROTOCOL_BAUD=460800",
                  "-o",str(output),"-c",str(root/"firmware/src"/name)]
        rsp=output.with_suffix(".rsp")
        rsp.write_text("\n".join(json.dumps(a.replace("\\","/")) for a in filtered),encoding="utf-8")
        print("COMPILE",capacity,name,flush=True)
        result=subprocess.run([compiler,"@"+str(rsp)],cwd=entry["directory"],
                              capture_output=True,text=True,timeout=180)
        log=output.with_suffix(".log")
        log.write_text(result.stdout+result.stderr,encoding="utf-8")
        item={"capacity":capacity,"source":name,"returncode":result.returncode,
              "object":str(output),"log":str(log)}
        results.append(item)
        (out/"results.json").write_text(json.dumps(results,indent=2))
        print(json.dumps(item),flush=True)
        if result.returncode:
            print(result.stdout+result.stderr,flush=True)
            raise SystemExit(result.returncode)
