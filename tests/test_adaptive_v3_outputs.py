import pytest

from riftv.output_metrics import output_delta, summarize_outputs, validate_output
from test_adaptive_v3_diagnostics import DiagnosticMock
from test_adaptive_protocol import connect, group


def tensor(values=None, **kwargs):
    return {"output_int8": values or [127, -128] + [-120] * 8,
            "output_scale": 1/256, "output_zero_point": -128,
            "pred_class": 0, "status": "ok", **kwargs}


def test_exact_int8_and_continuous_changes_without_class_change():
    golden = tensor()
    changed = tensor([126, -100] + [-120] * 8)
    metrics = output_delta(golden, changed)
    assert metrics["output_l1_int8"] == 29
    assert metrics["original_class_output_delta"] == -1/256
    assert metrics["output_changed_same_class"] and not metrics["class_changed"]
    summary = summarize_outputs([metrics, output_delta(golden, golden)])
    assert summary["output_changed_same_class_rate"] == .5
    assert output_delta({}, changed) == {}
    validate_output({})  # Old protocol remains valid.


@pytest.mark.parametrize("update", [{"output_int8": [128]*10}, {"output_int8": [True]*10},
    {"output_int8": [0]*9}, {"output_scale": float("nan")}, {"output_scale": 0}, {"output_zero_point": -129}])
def test_invalid_tensor_rejected(update):
    with pytest.raises(ValueError):
        validate_output(tensor(**update))


class VectorMock(DiagnosticMock):
    def write(self, data):
        import json
        command = json.loads(data)
        if command["cmd"] == "set_diagnostics":
            self.commands.append(command)
            self.emit(dict(event="diagnostics_ack", seq=command["seq"], output_vector=command["output_vector"]))
        else:
            super().write(data)

    def emit(self, event):
        if event.get("event") == "capabilities":
            event["output_vector"] = 1
        if event.get("event") == "result":
            pred = event["pred_class"]
            event.update(output_int8=[127 if i == pred else -128 for i in range(10)],
                         output_scale=1/256, output_zero_point=-128)
        super().emit(event)


def test_vector_roundtrip_golden_faulted_and_recovery():
    mock = VectorMock()
    client = connect(mock)
    client.configure_diagnostics(True)
    client.run_golden()
    row = client.run_image(group(), 0)
    assert row["output_int8"][8] == 127 and row["output_int8"][1] == -128
    assert row["output_l1_int8"] == 510
    assert row["class_changed"] and row["output_wire_bytes"] > 0
    mock.reset_on_run = True
    assert client.run_image(group(), 0)["status"] == "crash"
    assert client.output_vector_enabled
    assert client.run_image(group(), 0)["class_changed"]
