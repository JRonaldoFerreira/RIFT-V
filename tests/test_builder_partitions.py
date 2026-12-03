"""Custom flash layouts must reach both PlatformIO and ESP-IDF."""
import csv
from pathlib import Path

import pytest
import yaml

from riftv.builder import _context_fingerprint, _generate_ini
from riftv.config import load_config


def test_partition_csv_reaches_pio_and_idf_with_spaces(adaptive_fixture, tmp_path):
    cfg, _, raw = adaptive_fixture
    project = tmp_path / "project with spaces"
    (project / "src").mkdir(parents=True)
    (project / "platformio.ini").write_text("[env:registerfi]\n")
    csv_path = project / "partitions.csv"
    csv_path.write_text("factory,app,factory,0x10000,0x3f0000,\n")
    raw["firmware"].update(src_dir=str(project / "src"), partitions="partitions.csv", flash_size="4MB")
    config_path = tmp_path / "custom.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    cfg = load_config(config_path)

    ini = _generate_ini(cfg, project, "registerfi").read_text()
    assert f"board_build.partitions = {csv_path.as_posix()}" in ini
    runtime = (project / ".riftv/sdkconfig.runtime.registerfi").read_text()
    assert "CONFIG_PARTITION_TABLE_CUSTOM=y" in runtime
    assert f'CONFIG_PARTITION_TABLE_CUSTOM_FILENAME="{csv_path.as_posix()}"' in runtime
    fingerprint = _context_fingerprint(cfg, "registerfi")
    cfg.firmware.src_dir = str(project)
    assert _context_fingerprint(cfg, "registerfi") == fingerprint
    cfg.firmware.src_dir = str(project / "src")
    csv_path.write_text("factory,app,factory,0x10000,0x300000,\n")
    assert _context_fingerprint(cfg, "registerfi") != fingerprint


def test_default_partition_layout_remains_opt_in(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    ini = _generate_ini(cfg, tmp_path, "registerfi").read_text()
    runtime = (tmp_path / ".riftv/sdkconfig.runtime.registerfi").read_text()
    assert "board_build.partitions" not in ini
    assert "CONFIG_PARTITION_TABLE_CUSTOM" not in runtime


def test_missing_partition_csv_fails_before_build(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    (tmp_path / "platformio.ini").write_text("[env:registerfi]\n")
    cfg.firmware.partitions = "missing.csv"
    with pytest.raises(FileNotFoundError, match="firmware.partitions CSV not found"):
        _context_fingerprint(cfg, "registerfi")


def test_validation_campaign_layout_fits_4mb_and_failed_firmware():
    repo = Path(__file__).resolve().parents[1]
    cfg = load_config(repo / "configs/registerfi_adaptive_com3_20261202.yaml")
    layout = cfg.firmware_src_path.parent / cfg.firmware.partitions
    with layout.open() as fh:
        rows = list(csv.reader(line for line in fh if not line.startswith("#")))
    entries = {row[0].strip(): row for row in rows}
    previous_end = 0x9000  # End of bootloader + partition-table reservation.
    for row in rows:
        offset, size = int(row[3], 0), int(row[4], 0)
        assert offset >= previous_end
        previous_end = offset + size
        assert previous_end <= 4 * 1024 * 1024
    factory = entries["factory"]
    assert factory[1].strip() == "app" and factory[2].strip() == "factory"
    assert int(factory[3], 0) % 0x10000 == 0
    assert int(factory[4], 0) > 1603910  # Firmware size that exceeded the 1 MB default.
    assert int(entries["nvs"][3], 0) == 0x9000
    assert int(entries["phy_init"][3], 0) == 0xf000
