"""Verify and summarize existing device evidence; never opens a serial port."""
import hashlib
import json
from pathlib import Path

base = Path(__file__).resolve().parent
out = base / "hardware_application_smoke"
report = json.loads((out / "application_report.json").read_text())
protocol = [json.loads(line) for line in (out / "protocol.jsonl").read_text().splitlines()]
rows = report["rows"]
firmware_hash = report["firmware_build"]["elf_sha256"]
assert report["complete"] and len(rows) == 10
assert report["capabilities"]["max_faults"] == 5
assert report["capabilities"]["firmware_hash"] == firmware_hash
assert {r["cardinality"] for r in rows} == set(range(1, 6))
summary = []
for size in range(1, 6):
    selected = [r for r in rows if r["cardinality"] == size]
    assert len(selected) == 2
    full = []
    for row in selected:
        assert row["firmware_hash"] == firmware_hash and row["dispatched"]
        assert any(e.get("cmd") == "run_dynamic" and e.get("seq") == row["seq"]
                   and e.get("group_id") == row["group_id"] for e in protocol)
        if row["status"] == "ok":
            assert row["result_seen"] and row["job_ack_seen"]
            assert row["applied_mask"] == (1 << size) - 1
            assert row["applied_count"] == row["fault_count"] == size
            assert any(e.get("event") == "result" and e.get("seq") == row["seq"]
                       and e.get("applied_mask") == row["applied_mask"] for e in protocol)
            full.append(row)
        elif row["status"] == "crash":
            assert row["boot_seen"] and not row["result_seen"]
            assert row["recovery_method"] == "natural_boot"
            assert any(e.get("event") == "boot" and e.get("boot_id") == row["boot_id"]
                       for e in protocol)
        else:
            raise AssertionError(f"Unexpected observation: {row}")
    summary.append({"cardinality": size, "attempts": len(selected),
                    "full_application_results": len(full),
                    "masks": [r["applied_mask"] for r in selected],
                    "statuses": [r["status"] for r in selected]})
assert protocol[-1]["event"] == "clear_ack"
result = {"status": "completed_with_one_observed_crash_and_recovery",
          "authorization": "User explicitly replied 'autorizo' to flashing COM3 and testing groups 1 through 5.",
          "firmware_hash": firmware_hash, "groups_tested": 5, "inference_attempts": len(rows),
          "full_application_results": sum(r["status"] == "ok" for r in rows),
          "crashes": sum(r["status"] == "crash" for r in rows),
          "by_cardinality": summary, "final_clear_ack": protocol[-1],
          "non_json_lines_ignored": sum(e.get("event") == "malformed" for e in protocol),
          "scope": report["scope"], "historical_search_ready": report["historical_search_ready"],
          "notes": ["Crash mask 0 means no application evidence returned; it does not prove no injection occurred.",
                    "No adaptive search, holdout result or algorithm comparison was performed.",
                    "Raw non-JSON content is not retained; no UART integrity claim is made."],
          "evidence_sha256": {name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                              for name in ("application_report.json", "protocol.jsonl", "observations.jsonl")}}
(out / "verification_summary.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
