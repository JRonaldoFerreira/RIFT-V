import json,sys,subprocess,hashlib
from pathlib import Path
root=Path.cwd()
out=root/"validation/linked_firmware"
results=json.loads((out/"results.json").read_text())
for item in results:
    elf=Path(item["elf"])
    binary=elf.with_suffix(".bin")
    cmd=[r"C:\Users\ronal\.platformio\penv\Scripts\python.exe",str(root/"firmware/.platformio-core/packages/tool-esptoolpy/esptool.py"),"--chip","esp32c6","elf2image",
         "--flash_mode","dio","--flash_freq","80m","--flash_size","4MB",
         "--elf-sha256-offset","0xb0","-o",str(binary),str(elf)]
    p=subprocess.run(cmd,capture_output=True,text=True,timeout=60)
    elf.with_name("elf2image.log").write_text(p.stdout+p.stderr)
    print(p.stdout+p.stderr,flush=True)
    if p.returncode: raise SystemExit(p.returncode)
    p=subprocess.run([r"C:\Users\ronal\.platformio\penv\Scripts\python.exe",str(root/"firmware/.platformio-core/packages/tool-esptoolpy/esptool.py"),"--chip","esp32c6","image_info",str(binary)],
                     capture_output=True,text=True,timeout=60)
    elf.with_name("image_info.log").write_text(p.stdout+p.stderr)
    print(p.stdout+p.stderr,flush=True)
    if p.returncode: raise SystemExit(p.returncode)
    data=binary.read_bytes()
    if data[0x20:0x24] != bytes.fromhex("3254cdab"):
        raise RuntimeError("App description is not the first image payload; do not flash this image.")
    digest=hashlib.sha256(elf.read_bytes()).hexdigest()
    if data[0xb0:0xd0].hex()!=digest:
        raise RuntimeError("ELF identity is not embedded at the expected app-description offset.")
    item.update(binary=str(binary),elf_sha256=digest,
                binary_sha256=hashlib.sha256(data).hexdigest(),binary_bytes=len(data),
                image_info_returncode=p.returncode)
    (out/"results.json").write_text(json.dumps(results,indent=2))
