"""Regression for lost golden rows after a confirmed reboot; no physical serial."""
import json

import pytest

from riftv.adaptive_protocol import DynamicClient, IncompleteGolden, ProtocolError
from riftv.config import SerialConfig
from test_adaptive_protocol import FirmwareMock, group
from test_adaptive_progress import RecordingProgress
from test_adaptive_campaign import CampaignMock
from riftv.adaptive_campaign import AdaptiveCampaign


class LossyGolden(FirmwareMock):
    def __init__(self, losses, count=300):
        super().__init__()
        self.losses, self.count = losses, count
        self.passes = self.read_calls = 0
        self.change = False
        self.no_done = False

    @property
    def in_waiting(self):
        return len(self.buffer)

    def read(self, n):
        self.read_calls += 1
        return super().read(n)

    def write(self, data):
        cmd = json.loads(data)
        if cmd['cmd'] == 'capabilities':
            self.commands.append(cmd)
            self.emit(dict(event='capabilities', seq=cmd['seq'], protocol_version=1,
                           dynamic_group=True, max_faults=2, image_count=self.count))
        elif cmd['cmd'] == 'run_golden':
            self.commands.append(cmd)
            skipped = self.losses[min(self.passes, len(self.losses) - 1)]
            self.passes += 1
            for image in range(self.count):
                if image in skipped:
                    continue
                label = 1 if image == 0 else 0
                pred = 9 if self.change and self.passes > 1 else label
                self.emit(dict(event='result', phase='golden', image_id=image,
                               label=label, pred_class=pred, status='ok'))
            if not self.no_done:
                self.emit(dict(event='golden_done'))
        else:
            super().write(data)


def client_for(mock, attempts=3):
    client = DynamicClient(mock, SerialConfig(job_timeout_max_s=.2, boot_timeout_s=.2,
                                            adaptive_golden_max_attempts=attempts))
    client.handshake()
    return client


def test_repeats_whole_300_image_pass_after_observed_295_of_300():
    mock = LossyGolden([set(range(284, 289)), set()])
    client = client_for(mock)
    assert set(client.run_golden()) == set(range(300))
    assert mock.passes == 2
    assert not any(c['cmd'] == 'run_dynamic' for c in mock.commands)
    assert len([c for c in mock.commands if c['cmd'] == 'clear_group']) == 2
    assert mock.read_calls < 100  # Buffered serial bursts, not one driver call per byte.


def test_partial_passes_are_never_combined_and_attempts_are_bounded():
    mock = LossyGolden([{0}, {1}], count=2)
    client = client_for(mock)
    with pytest.raises(IncompleteGolden, match=r'received 1/2; missing image IDs=\[1\]') as caught:
        client.run_golden()
    assert caught.value.received == 1 and mock.passes == 3
    assert client.golden == {} and client.golden_reference is None


def test_retry_must_match_partial_observations_and_original_reference():
    mock = LossyGolden([{1}, set()], count=2)
    mock.change = True
    client = client_for(mock)
    with pytest.raises(ProtocolError, match='changed'):
        client.run_golden()
    assert mock.passes == 2 and client.golden == {}


def test_no_done_timeout_does_not_start_uncorrelated_second_pass():
    mock = LossyGolden([set()], count=2)
    mock.no_done = True
    client = client_for(mock)
    with pytest.raises(TimeoutError):
        client.run_golden()
    assert mock.passes == 1 and client.golden == {}


def test_recovery_preserves_crash_after_retry_and_validates_all_references():
    mock = LossyGolden([set(), {1}, set()], count=2)
    client = client_for(mock)
    client.run_golden()
    mock.reset_on_run = True
    row = client.run_image(group(), 0)
    assert row['status'] == 'crash' and row['confirmed_crash']
    assert row['recovery_method'] == 'natural_boot'
    assert mock.passes == 3 and len(client.golden) == 2
    client.run_image(group(), 1)


def test_default_is_one_pass_and_legacy_configuration_stays_opt_out():
    mock = LossyGolden([{0}], count=2)
    client = client_for(mock, attempts=1)
    with pytest.raises(IncompleteGolden):
        client.run_golden()
    assert mock.passes == 1
    assert SerialConfig().adaptive_golden_max_attempts == 1


@pytest.mark.parametrize('value', [0, -1, 6, True, '3', 1.5])
def test_golden_retry_limit_is_validated(value):
    with pytest.raises(ValueError, match='adaptive_golden_max_attempts'):
        SerialConfig(adaptive_golden_max_attempts=value)


@pytest.mark.parametrize('enabled', [False, True])
def test_startup_shows_effective_crash_policy(adaptive_fixture, tmp_path, enabled):
    cfg, _, _ = adaptive_fixture
    cfg.adaptive.crash_policy.enabled = enabled
    cfg.serial.adaptive_golden_max_attempts = 3
    progress = RecordingProgress()
    campaign = AdaptiveCampaign(cfg, tmp_path / 'policy', DynamicClient(CampaignMock(cfg), cfg.serial), progress)
    campaign._progress_header('search', [])
    text = progress.output.getvalue()
    assert ('[CRASH POLICY] ENABLED' if enabled else 'CRASH POLICY DISABLED') in text
    assert 'up to 3 complete passes' in text
