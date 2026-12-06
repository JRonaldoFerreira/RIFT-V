"""Compile and exercise the production bounded firmware parser on the host."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("capacity", [1, 2, 3, 4, 5, 32])
def test_native_firmware_parser(tmp_path, capacity):
    repo = Path(__file__).resolve().parents[1]
    compiler = shutil.which("g++")
    candidates = [repo / "firmware/.platformio-core/packages/framework-espidf/components/json/cJSON"]
    if os.environ.get("IDF_PATH"):
        candidates.append(Path(os.environ["IDF_PATH"]) / "components/json/cJSON")
    cjson = next((p for p in candidates if (p / "cJSON.c").exists()), None)
    if not compiler or not cjson:
        pytest.skip("Native C++ compiler and ESP-IDF cJSON sources required")
    harness = tmp_path / "harness.cpp"
    harness.write_text(r'''
#include "adaptive_protocol.h"
#include <cassert>
#include <string>
int main() {
  auto parse = [](const std::string& s) { return parse_dynamic_request(s.c_str(), (1u << 3) | (1u << 6)); };
  assert(parse(R"({"cmd":"set_diagnostics","seq":1,"output_vector":true})").command == DynamicCommand::Diagnostics);
  assert(parse(R"({"cmd":"set_diagnostics","seq":1,"output_vector":1})").command == DynamicCommand::Invalid);
  assert(parse(R"({"cmd":"run_dynamic","seq":1,"group_id":2,"img":0,"injection_path":"bad"})").command == DynamicCommand::Invalid);
  assert(parse(R"({"cmd":"run_dynamic","seq":1,"group_id":2,"img":0,"injection_path":"static_single"})").static_single);
  auto inter = parse(R"({"cmd":"set_group","seq":1,"group_id":2,"domain":"inter_operator","faults":[{"op":3,"slot":0,"slots":1,"reg":16,"bit":6},{"op":6,"slot":1,"slots":2,"reg":16,"bit":6}]})");
  assert((inter.command == DynamicCommand::SetGroup) == (kDynamicMaxFaults >= 2));
  assert(parse(R"({"cmd":"set_group","seq":1,"group_id":2,"faults":[{"op":3,"slot":0,"slots":1,"reg":16,"bit":6},{"op":6,"slot":0,"slots":1,"reg":16,"bit":6}]})").command == DynamicCommand::Invalid);
  assert(parse(R"({"cmd":"set_group","seq":1,"group_id":2,"domain":"inter_operator","faults":[{"op":3,"slot":0,"slots":1,"reg":16,"bit":6},{"op":3,"slot":0,"slots":1,"reg":16,"bit":7}]})").command == DynamicCommand::Invalid);
  auto golden = parse(R"({"cmd":"run_golden","seq":1,"image_start":400,"image_count":200})");
  assert(golden.command == DynamicCommand::Legacy && golden.golden_start == 400 && golden.golden_count == 200);
  assert(parse(R"({"cmd":"run_golden"})").golden_count == -1);
  for (const auto& command : {
      R"({"cmd":"run_golden","image_start":0})",
      R"({"cmd":"run_golden","image_start":0,"image_count":0})",
      R"({"cmd":"run_golden","image_start":-1,"image_count":100})",
      R"({"cmd":"run_golden","image_start":0,"image_count":true})",
      R"({"cmd":"run_golden","image_start":0,"image_count":1.5})",
      R"({"cmd":"run_golden","image_start":0,"image_start":1,"image_count":100})"})
    assert(parse(command).command == DynamicCommand::Invalid);
  const std::string prefix = R"({"cmd":"set_group","seq":2,"group_id":4,"faults":[)";
  const std::string good = R"({"op":3,"slot":0,"slots":1,"reg":16,"bit":6})";
  auto one = parse(prefix + good + "]}");
  assert(one.command == DynamicCommand::SetGroup && one.count == 1);
  auto two = parse(prefix + good + R"(,{"op":3,"slot":0,"slots":1,"reg":16,"bit":7}]})");
  if (kDynamicMaxFaults >= 2)
    assert(two.command == DynamicCommand::SetGroup && two.count == 2);
  else assert(two.command == DynamicCommand::Invalid);
  for (int count = 1; count <= kDynamicMaxFaults + 1; ++count) {
    std::string members;
    for (int i = 0; i < count; ++i) {
      if (i) members += ",";
      members += "{\"op\":3,\"slot\":0,\"slots\":1,\"reg\":"
          + std::to_string(16 + i / 32) + ",\"bit\":" + std::to_string(i % 32) + "}";
    }
    auto group = parse(prefix + members + "]}");
    assert((group.command == DynamicCommand::SetGroup) == (count <= kDynamicMaxFaults));
    if (count <= kDynamicMaxFaults) assert(group.count == count);
  }
  assert(dynamic_expected_mask(32) == UINT32_MAX);
  assert(dynamic_expected_mask(1) == 1u);
  if (kDynamicMaxFaults >= 3) {
    assert(parse(prefix + good + R"(,{"op":3,"slot":0,"slots":1,"reg":16,"bit":7},{"op":3,"slot":0,"slots":1,"reg":16,"bit":7}]})").command == DynamicCommand::Invalid);
  }
  const std::string invalid[] = {
    prefix + "]}", prefix + good + "," + good + "]}",
    prefix + R"({"op":3,"slot":0,"slots":1,"reg":31,"bit":0}]})",
    prefix + R"({"op":3,"slot":0,"slots":1,"reg":16,"bit":32}]})",
    prefix + R"({"op":3,"slot":1,"slots":1,"reg":16,"bit":6}]})",
    prefix + R"({"op":2,"slot":0,"slots":1,"reg":16,"bit":6}]})",
    prefix + R"({"op":3,"slot":0,"slots":1,"reg":1,"bit":6}]})",
    prefix + R"({"op":3,"slot":0,"slots":1,"reg":16.5,"bit":6}]})",
    R"({"cmd":"capabilities","seq":1,"seq":2})",
    R"({"cmd":"capabilities","seq":true})",
    R"({"cmd":"set_group","seq":1,"faults":[)", std::string(kDynamicLineBytes, 'x'),
    R"({"cmd":"capabilities","seq":1} trailing)"
  };
  for (const auto& s : invalid) assert(parse(s).command == DynamicCommand::Invalid);
  assert(parse(R"({"cmd":"capabilities","seq":3})").command == DynamicCommand::Capabilities);
  assert(parse(R"({"cmd":"run_dynamic","seq":4,"group_id":4,"img":0})").command == DynamicCommand::Run);
  assert(parse(R"({"cmd":"run_job","fi":1,"img":0})").command == DynamicCommand::Legacy);
}
''', encoding="utf-8")
    exe = tmp_path / ("firmware_parser.exe" if os.name == "nt" else "firmware_parser")
    result = subprocess.run([compiler, "-std=c++17", "-DFI_DYNAMIC_GROUP=1", f"-DMULTI_FI_MAX_COUNT={capacity}", "-Wall", "-Wextra", "-Werror",
                             "-I", str(repo / "firmware/src"), "-I", str(cjson), str(harness),
                             str(repo / "firmware/src/adaptive_protocol.cc"), str(cjson / "cJSON.c"), "-o", str(exe)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    result = subprocess.run([str(exe)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
