"""PlatformIO post script: avoid cmd.exe's 8191-character ldgen limit.

Only the linker-script action is replaced; compiler environments stay intact.
SDK arguments are passed through a temporary JSON file, without shell parsing.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile


def install(environment):
    from SCons.Action import Action

    node = environment.File(environment.subst("$BUILD_DIR/sections.ld"))
    if not node.has_builder():
        return
    executor = node.get_executor()
    actions = executor.get_action_list()
    if len(actions) != 1 or not hasattr(actions[0], "process"):
        return
    original = actions[0]
    runner = (
        "import json,runpy,sys;from pathlib import Path;"
        "a=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'));"
        "sys.argv=a;sys.path.insert(0,str(Path(a[0]).parent));"
        "runpy.run_path(a[0],run_name='__main__')"
    )

    def generate(target, source, env):
        commands, ignore, _ = original.process(target, source, env)
        runtime = Path(env.subst("$BUILD_DIR"))
        process_env = os.environ.copy()
        for key, value in env.get("ENV", {}).items():
            process_env[str(key)] = os.pathsep.join(map(str, value)) if isinstance(value, list) else str(value)
        for command in commands:
            if not command:
                continue
            # SCons retains the explicit shell quotes from the SDK command.
            # subprocess receives individual arguments, so remove that layer.
            argv = []
            for arg in command:
                value = str(arg)
                if len(value) > 1 and value[0] == value[-1] == '"':
                    value = value[1:-1]
                argv.append(value)
            fd, name = tempfile.mkstemp(prefix="riftv_ldgen_", suffix=".json", dir=runtime)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(argv[1:], fh)
                result = subprocess.run([argv[0], "-c", runner, name], env=process_env)
                if result.returncode and not ignore:
                    return result.returncode
            finally:
                Path(name).unlink(missing_ok=True)
        return 0

    executor.set_action_list(Action(generate, "Generating project linker script $TARGET (argument file)"))
    executor.cleanup()


try:
    Import("env")  # noqa: F821 - injected by PlatformIO/SCons
except NameError:
    pass
else:
    install(env)  # noqa: F821
