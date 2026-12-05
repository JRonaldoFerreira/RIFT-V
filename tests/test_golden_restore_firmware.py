"""Execute the production firmware cache parser, including malformed inputs."""
import shutil
import subprocess
from pathlib import Path

import pytest


def test_native_golden_restore_parser(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    compiler = shutil.which("g++")
    cjson = repo / "firmware/.platformio-core/packages/framework-espidf/components/json/cJSON"
    if not compiler or not (cjson / "cJSON.c").exists():
        pytest.skip("Native C++ compiler and ESP-IDF cJSON sources required")
    harness = tmp_path / "golden.cpp"
    harness.write_text(r'''
#include "golden_restore.h"
#include <cassert>
#include <string>
int main() {
  const std::string hash(64, 'a');
  GoldenRestoreRequest r{};
  auto command = [&](std::string profiles, std::string predictions, int start=0, int count=2) {
    return std::string("{\"cmd\":\"restore_golden\",\"seq\":5,\"firmware_hash\":\"") + hash +
      "\",\"image_start\":" + std::to_string(start) + ",\"image_count\":" + std::to_string(count) +
      ",\"profiles\":" + profiles + ",\"predictions_hex\":\"" + predictions + "\"}";
  };
  auto parse = [&](const std::string& s, uint32_t mask=8) {
    return parse_golden_restore(s.c_str(), hash.c_str(), mask, 600, &r);
  };
  assert(parse(command("[[3,1837,400]]", "00010009", 400)));
  assert(r.seq == 5 && r.start == 400 && r.count == 2 && r.profile_count == 1);
  assert(r.profiles[3].mean_us == 1837 && r.profiles[3].samples == 400);
  assert(r.predictions[0] == 1 && r.predictions[1] == 9);
  const std::string invalid[] = {
    command("[]", "00010009"), command("[[3,0,400]]", "00010009"),
    command("[[3,1,0]]", "00010009"), command("[[3,-1,400]]", "00010009"),
    command("[[3,1.5,400]]", "00010009"), command("[[3,true,400]]", "00010009"),
    command("[[3,2147483648,400]]", "00010009"), command("[[3,1,400,0]]", "00010009"),
    command("[[3,1,400],[3,1,400]]", "00010009"), command("[[32,1,400]]", "00010009"),
    command("[[2,1,400]]", "00010009"), command("[[3,1,400]]", "0001zzzz"),
    command("[[3,1,400]]", "0001"), command("[[3,1,400]]", "00010009", 599),
    command("[[3,1,400]]", "", 0, 0), command("[[3,1,400]]", "00010009") + " trailing",
    std::string(4096, 'x'), "{\"cmd\":\"restore_golden\",\"cmd\":\"restore_golden\"}",
    "{\"profiles\":[[[[[[[[]]]]]]]]}"
  };
  for (const auto& s : invalid) assert(!parse(s));
  auto wrong_hash = command("[[3,1,400]]", "00010009");
  wrong_hash.replace(wrong_hash.find(hash), 64, std::string(64, 'b'));
  assert(!parse(wrong_hash));
  for (const auto& pair : {std::make_pair(std::string("\"seq\":5"), std::string("\"seq\":true")),
                           std::make_pair(std::string("\"seq\":5"), std::string("\"seq\":5,\"seq\":6"))}) {
    auto bad = command("[[3,1,400]]", "00010009");
    bad.replace(bad.find(pair.first), pair.first.size(), pair.second);
    assert(!parse(bad));
  }
  std::string all_profiles = "[";
  for (int op = 0; op < 32; ++op) {
    if (op) all_profiles += ",";
    all_profiles += "[" + std::to_string(op) + ",2147483647,2147483647]";
  }
  all_profiles += "]";
  std::string predictions;
  for (int i = 0; i < 600; ++i) predictions += "0009";
  const auto full = command(all_profiles, predictions, 0, 600);
  assert(full.size() + 1 <= kGoldenRestoreLineBytes && parse(full, UINT32_MAX));
  assert(r.count == 600 && r.profile_count == 32 && r.predictions[599] == 9);
  assert(r.profiles[31].mean_us == 2147483647u && r.profiles[31].samples == 2147483647u);
}
''', encoding="utf-8")
    exe = tmp_path / "golden_parser.exe"
    built = subprocess.run([compiler, "-std=c++17", "-DFI_CAMPAIGN_REGISTER=1", "-Wall", "-Wextra", "-Werror",
                            "-I", str(repo / "firmware/src"), "-I", str(cjson), str(harness),
                            str(repo / "firmware/src/golden_restore.cc"), str(cjson / "cJSON.c"), "-o", str(exe)],
                           capture_output=True, text=True)
    assert built.returncode == 0, built.stdout + built.stderr
    ran = subprocess.run([str(exe)], capture_output=True, text=True)
    assert ran.returncode == 0, ran.stdout + ran.stderr
