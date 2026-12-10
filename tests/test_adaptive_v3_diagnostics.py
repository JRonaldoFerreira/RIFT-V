import json

import pytest

from riftv.adaptive_diagnostics import run_diagnostic, diagnostic_reports
from riftv.adaptive_protocol import ProtocolError
from riftv.adaptive_search import RegisterFault
from test_adaptive_protocol import FirmwareMock, connect


class DiagnosticMock(FirmwareMock):
    def emit(self, event):
        if event.get("event") == "capabilities":
            event["injection_equivalence"] = 1
        if event.get("event") == "result" and event.get("phase") != "golden":
            event["injection_path"] = self.commands[-1].get("injection_path", "dynamic")
            event["device_execution_us"] = 120
            event["delay_us"] = 50
        super().emit(event)


def test_paired_paths_repetitions_and_identity(tmp_path):
    client = connect(DiagnosticMock())
    report = run_diagnostic(client, [RegisterFault(3, 0, 1, 16, 6)], [0, 1], 3, tmp_path)
    assert report["observations"] == report["physical_dispatched"] == 12
    assert report["paired_trials"] == 6
    assert report["unique_fault_image_pairs"] == 2
    assert not report["hil_executed"]
    rows = [json.loads(s) for s in (tmp_path / "diagnostic_observations.jsonl").read_text().splitlines()]
    assert [r["injection_path"] for r in rows[:4]] == ["static_single", "dynamic", "dynamic", "static_single"]
    assert (tmp_path / "injection_equivalence.csv").exists()
    assert (tmp_path / "repeatability_report.csv").exists()
    with pytest.raises(FileExistsError):
        run_diagnostic(client, [RegisterFault(3, 0, 1, 16, 6)], [0], 1, tmp_path)


def test_diagnostic_fails_closed_on_old_firmware():
    client = connect(FirmwareMock())
    with pytest.raises(ProtocolError, match="compatible firmware"):
        client.run_image([RegisterFault(3, 0, 1, 16, 6)], 0, "static_single")


def test_unavailable_is_not_classification_difference(tmp_path):
    row = dict(fault_signature="f", image_id=0, repetition=0, pred_class=1, status="ok", applied_mask=1, delay_us=50)
    rows = [{**row, "injection_path": "static_single"},
            {**row, "injection_path": "dynamic", "status": "timeout", "pred_class": -1, "delay_us": None}]
    report = diagnostic_reports(rows, tmp_path, {})
    assert report["paired_trials"] == 1
    import pandas as pd
    pair = pd.read_csv(tmp_path / "injection_equivalence.csv").iloc[0]
    assert pair.availability_disagreement
    assert pd.isna(pair.classification_disagreement)
    assert report["diagnosis"]["nominal_delay_mismatches"] == 0
    assert report["diagnosis"]["nominal_delay_unavailable_pairs"] == 1


def test_completed_nominal_delay_mismatch_is_preserved(tmp_path):
    row = dict(fault_signature="f", image_id=0, repetition=0, pred_class=1, status="ok", applied_mask=1)
    report = diagnostic_reports([{**row, "injection_path": "static_single", "delay_us": 50},
                                 {**row, "injection_path": "dynamic", "delay_us": 51}], tmp_path, {})
    assert report["diagnosis"]["nominal_delay_mismatches"] == 1
