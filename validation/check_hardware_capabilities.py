import sys,json
sys.path.append(r"C:\Users\ronal\AppData\Local\Programs\Python\Python312\Lib\site-packages")
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import serial
from riftv.adaptive_protocol import DynamicClient, ProtocolError
from riftv.config import SerialConfig
out=Path("validation/hardware_capabilities.json")
report={"port":"COM3","new_firmware_tested":False,"bit_flip_groups_evaluated":0}
try:
    with serial.Serial("COM3",460800,timeout=.1) as stream:
        client=DynamicClient(stream,SerialConfig(boot_timeout_s=5,job_timeout_max_s=5))
        caps=client.handshake()
        report["capabilities"]=caps
        client.required_max_faults=4
        try:
            client.handshake()
            report["requested_capacity_4"]="accepted"
        except ProtocolError as exc:
            report["requested_capacity_4"]="rejected_as_expected" if caps["max_faults"]<4 else "protocol_error"
            report["detail"]=str(exc)
except Exception as exc:
    report["error"]=str(exc)
out.write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True)
