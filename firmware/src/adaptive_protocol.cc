#if defined(FI_DYNAMIC_GROUP)
#include "adaptive_protocol.h"
#include <limits.h>
#include <math.h>
#include <string.h>
#include "cJSON.h"

namespace {
bool unique_keys(const cJSON* object) {
  for (const cJSON* a = object->child; a; a = a->next)
    for (const cJSON* b = a->next; b; b = b->next)
      if (a->string && b->string && !strcmp(a->string, b->string)) return false;
  return true;
}
bool get_int(const cJSON* object, const char* key, int32_t* value) {
  const cJSON* item = cJSON_GetObjectItemCaseSensitive(object, key);
  if (!cJSON_IsNumber(item) || !isfinite(item->valuedouble) ||
      floor(item->valuedouble) != item->valuedouble ||
      item->valuedouble < 0 || item->valuedouble > INT32_MAX) return false;
  // Reject duplicate keys, including duplicate cmd/identity fields.
  int matches = 0;
  for (const cJSON* p = object->child; p; p = p->next)
    if (p->string && strcmp(p->string, key) == 0) ++matches;
  if (matches != 1) return false;
  *value = static_cast<int32_t>(item->valuedouble);
  return true;
}
}

DynamicRequest parse_dynamic_request(const char* line, uint32_t allowed_op_mask) {
  DynamicRequest r{};
  r.command = DynamicCommand::Invalid;
  r.seq = r.group_id = r.image_id = -1;
  r.golden_start = r.golden_count = -1;
  r.error = "malformed_command";
  if (!line || strlen(line) >= kDynamicLineBytes) return r;
  // Bound recursive parser depth before allocating a cJSON tree.
  int depth = 0;
  bool quoted = false, escaped = false;
  for (const char* p = line; *p; ++p) {
    if (escaped) { escaped = false; continue; }
    if (quoted && *p == '\\') { escaped = true; continue; }
    if (*p == '"') { quoted = !quoted; continue; }
    if (!quoted && (*p == '{' || *p == '[') && ++depth > 8) return r;
    if (!quoted && (*p == '}' || *p == ']') && --depth < 0) return r;
  }
  if (depth || quoted) return r;
  cJSON* root = cJSON_ParseWithOpts(line, nullptr, true);
  if (!root) return r;
  const cJSON* cmd = cJSON_GetObjectItemCaseSensitive(root, "cmd");
  if (!cJSON_IsObject(root) || !cJSON_IsString(cmd) || !unique_keys(root)) { cJSON_Delete(root); return r; }
  int cmd_count = 0;
  for (const cJSON* p = root->child; p; p = p->next)
    if (p->string && strcmp(p->string, "cmd") == 0) ++cmd_count;
  if (cmd_count != 1) { cJSON_Delete(root); return r; }
  const char* name = cmd->valuestring;
  if (!strcmp(name, "run_golden") &&
      (cJSON_GetObjectItemCaseSensitive(root, "image_start") ||
       cJSON_GetObjectItemCaseSensitive(root, "image_count"))) {
    if (!get_int(root, "image_start", &r.golden_start) ||
        !get_int(root, "image_count", &r.golden_count) || r.golden_count < 1) {
      cJSON_Delete(root);
      return r;
    }
  }
  if (!strcmp(name, "run_golden") || !strcmp(name, "skip_golden") || !strcmp(name, "restore_golden") ||
      !strcmp(name, "run_job") || !strcmp(name, "get_overhead") ||
      !strcmp(name, "measure_overhead") || !strcmp(name, "done")) {
    r.command = DynamicCommand::Legacy;
    r.error = nullptr;
    cJSON_Delete(root);
    return r;
  }
  if (!get_int(root, "seq", &r.seq) || r.seq < 1) { cJSON_Delete(root); return r; }
  if (!strcmp(name, "capabilities")) r.command = DynamicCommand::Capabilities;
  else if (!strcmp(name, "set_diagnostics")) {
    const cJSON* enabled = cJSON_GetObjectItemCaseSensitive(root, "output_vector");
    if (cJSON_IsBool(enabled)) {
      r.output_vector = cJSON_IsTrue(enabled);
      r.command = DynamicCommand::Diagnostics;
    }
  }
  else if (!strcmp(name, "clear_group")) r.command = DynamicCommand::Clear;
  else if (!strcmp(name, "set_group") || !strcmp(name, "run_dynamic")) {
    if (!get_int(root, "group_id", &r.group_id)) { cJSON_Delete(root); return r; }
    if (!strcmp(name, "run_dynamic")) {
      const cJSON* path = cJSON_GetObjectItemCaseSensitive(root, "injection_path");
      bool valid_path = !path || (cJSON_IsString(path) &&
          (!strcmp(path->valuestring, "static_single") || !strcmp(path->valuestring, "dynamic")));
      r.static_single = path && cJSON_IsString(path) && !strcmp(path->valuestring, "static_single");
      if (valid_path && get_int(root, "img", &r.image_id)) r.command = DynamicCommand::Run;
    } else {
      const cJSON* faults = cJSON_GetObjectItemCaseSensitive(root, "faults");
      int count = cJSON_IsArray(faults) ? cJSON_GetArraySize(faults) : 0;
      const cJSON* domain = cJSON_GetObjectItemCaseSensitive(root, "domain");
      const bool inter = cJSON_IsString(domain) && !strcmp(domain->valuestring, "inter_operator");
      const bool valid_domain = !domain || (cJSON_IsString(domain) &&
          (inter || !strcmp(domain->valuestring, "intra_operator")));
#if defined(FI_CAMPAIGN_REGISTER) && !defined(FI_FAULT_TRANSIENT)
      if (inter) { cJSON_Delete(root); return r; }
#endif
      r.error = "invalid_group";
      if (valid_domain && count >= 1 && count <= kDynamicMaxFaults && (!inter || count <= 2)) {
        bool valid = true;
        for (int i = 0; i < count && valid; ++i) {
          const cJSON* f = cJSON_GetArrayItem(faults, i);
          DynamicFault& out = r.faults[i];
          valid = cJSON_IsObject(f) && unique_keys(f) && get_int(f, "op", &out.op) &&
              get_int(f, "slot", &out.slot) && get_int(f, "slots", &out.slots) &&
              get_int(f, "reg", &out.reg) && get_int(f, "bit", &out.bit);
          valid = valid && out.op < 32 && (allowed_op_mask & (1u << out.op)) &&
              out.slots > 0 && out.slots <= 255 && out.slot < out.slots &&
              out.reg >= 3 && out.reg <= 30 && out.bit <= 31;
          if (i) {
            const DynamicFault& first = r.faults[0];
            valid = valid && (inter ? out.op != first.op :
                out.op == first.op && out.slot == first.slot && out.slots == first.slots);
            for (int j = 0; j < i; ++j)
              valid = valid && !(out.op == r.faults[j].op && out.slot == r.faults[j].slot &&
                  out.slots == r.faults[j].slots && out.reg == r.faults[j].reg && out.bit == r.faults[j].bit);
          }
        }
        if (valid) { r.count = static_cast<uint8_t>(count); r.command = DynamicCommand::SetGroup; }
      }
    }
  }
  if (r.command != DynamicCommand::Invalid) r.error = nullptr;
  cJSON_Delete(root);
  return r;
}
#endif
