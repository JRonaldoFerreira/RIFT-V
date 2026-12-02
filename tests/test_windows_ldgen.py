"""A real child process verifies argument preservation beyond Windows limits."""
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from riftv.pio_windows_ldgen import install


def test_ldgen_long_arguments_use_file_without_changing_compiler_environment(tmp_path, monkeypatch):
    sdk_script = tmp_path / "sdk linker script.py"
    output = tmp_path / "received args.json"
    sdk_script.write_text(
        "import json,sys\nfrom pathlib import Path\n"
        "Path(sys.argv[1]).write_text(json.dumps(sys.argv[2:]),encoding='utf-8')\n",
        encoding="utf-8",
    )
    arguments = [str(tmp_path / ("fragment with spaces_" + "nested_" * 12 + str(i) + ".lf")) for i in range(350)]
    arguments += ['literal "quotes"', "literal $(text)"]
    assert sum(map(len, arguments)) > 32767
    command = [f'"{sys.executable}"', f'"{sdk_script}"', f'"{output}"',
               *[f'"{arg}"' if '"' not in arg else arg for arg in arguments]]
    original = SimpleNamespace(process=lambda *args: ([command], False, False))
    executor = SimpleNamespace(get_action_list=lambda: [original], cleanup=lambda: None)
    executor.set_action_list = lambda action: setattr(executor, "action", action)
    node = SimpleNamespace(has_builder=lambda: True, get_executor=lambda: executor)
    # No Replace()/SPAWN hook is offered: only this target may change.
    environment = SimpleNamespace(
        File=lambda name: node,
        subst=lambda name: str(tmp_path / "sections.ld") if name.endswith("sections.ld") else str(tmp_path),
        get=lambda key, default: default,
    )
    package = ModuleType("SCons")
    actions = ModuleType("SCons.Action")
    actions.Action = lambda callback, description: callback
    monkeypatch.setitem(sys.modules, "SCons", package)
    monkeypatch.setitem(sys.modules, "SCons.Action", actions)
    install(environment)
    assert executor.action([], [], environment) == 0
    assert json.loads(output.read_text(encoding="utf-8")) == arguments
    assert not list(Path(tmp_path).glob("riftv_ldgen_*.json"))
