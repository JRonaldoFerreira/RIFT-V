import os
import stat

import pytest

from riftv.builder import _clear_managed_component_readonly


@pytest.mark.skipif(os.name != "nt", reason="Windows file attributes")
def test_managed_component_cache_can_be_replaced(tmp_path):
    managed = tmp_path / "managed_components"
    component = managed / "espressif__esp-nn"
    include = component / "include"
    include.mkdir(parents=True)
    header = include / "esp_nn.h"
    header.write_text("cached component")
    for path in (header, include, component):
        path.chmod(stat.S_IREAD)
    assert include.stat().st_file_attributes & stat.FILE_ATTRIBUTE_READONLY
    _clear_managed_component_readonly(tmp_path)
    for path in (header, include, component):
        assert not path.stat().st_file_attributes & stat.FILE_ATTRIBUTE_READONLY
