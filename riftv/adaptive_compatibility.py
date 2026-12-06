"""Exact source allowlist for the reviewed observability-only patch.

No general hash exemption: both sides of each changed file must be listed,
every other source must match, and the complete scientific context must hash
to the original identity. The actual runtime hashes remain in the manifest.
"""
from __future__ import annotations

import hashlib
import json

# LF/CRLF variants are generated from the reviewed before/after source bytes.
OBSERVABILITY_BEFORE = {'adaptive_campaign.py': ('87ac3541f88b70c0e42061bb400116bfb9d983b9b560dad645e785bb3fcd7fe0',
                          '2b9dc6fde1c9b36bdaa6f3ec71eedfa6013c7e3278ad530b8c12d195d6339efb'),
 'adaptive_protocol.py': ('c759948cd7f5f4eea78d35ddd385b6ae355135b459cd0e467ae178f40108f921',
                          '689d757f29f822736124935411b0bf7773e7b7882f6c1345e44dae8394e191f4'),
 'adaptive_sfi.py': ('db26db5698cd14acfd4878b4fd01206be343d1cbde155b395f874b00b0f9de9c',
                     'a64c619cb76b78b1d59147f63a8d9ddf446bdb7a80103c1aa33b933db95d5935'),
 'transition_discovery.py': ('56736e3f2255b6dbb080630c488b909b75d15cfc5e2ff69bebf03c51ab0a68b0',
                             '7e062a7b10fc99ec03279f82cb12ac6dd2376a048b3dd3ae35260f63e1ac9639'),
 'adaptive_storage.py': ('ad80524a22adaed3d13d764e84f5ae6d3e69fc11be856257c4b72aad7a3639db',
                         'cc3b8fc0ebec2c0c27fadcb7ab49ffc702ea01fd69c764bd11f47bcb89e6e83a')}
OBSERVABILITY_AFTER = {'adaptive_campaign.py': ('4a09b8b3a77ca304c53b89005e5f2a5e1ee9edb691d0e96790fe31659d31ae5e',
                          '7c2ecc091a68c25ec24046186ac3a3cf030731cfbc4ef27da59c5432a05fb14f'),
 'adaptive_protocol.py': ('d06c3ba82fc291a2c79a39e8ed97d560cec390a6d005c02a4b8588c28e960513',
                          '45db2471b0aeb9efdb1c345bbcf8d207b38aeffea998347854d5966466f2ce94'),
 'adaptive_sfi.py': ('db55c81b74f8f8cecea7241d7d15eee3896acd8a49bb24b1a9554c6efb8ca3fa',
                     'feb3f649f57b2f57add6220791d145790ef73a83fdfa88b2b724c9219d3c421b'),
 'transition_discovery.py': ('b469ff03ceff09125f5587fc674d685677eaca71822128a3b80399324003dac7',
                             '7dcd8cb5a3a580b1a28efd4ef14cc9845320085b2a0e783d1d436a3adaed11a2'),
 'adaptive_storage.py': ('01d69944d0d1a61139bdd4d9d70978cedf1c96a8acf5657f93f7b2e0bbe7dcec',
                         '94c577235b0f1832c35b7a0b8d77c42a8b96d16cdb09c97879d8d20e5a907f65')}


def observability_compatible_context(current, previous):
    old = previous.get("host_code_sha256", {})
    new = current["host_code_sha256"]
    if set(old) != set(new):
        return current
    changed = {name for name in old if old[name] != new[name]}
    if not changed or not changed <= set(OBSERVABILITY_BEFORE):
        return current
    if any(old[name] not in OBSERVABILITY_BEFORE[name]
           or new[name] not in OBSERVABILITY_AFTER[name] for name in changed):
        return current
    compatible = {**current, "host_code_sha256": old}
    digest = hashlib.sha256(json.dumps(compatible, sort_keys=True).encode()).hexdigest()
    return compatible if digest == previous.get("context") else current
