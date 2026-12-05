#if defined(FI_CAMPAIGN_REGISTER)
#include "golden_restore.h"
#include <limits.h>
#include <math.h>
#include <string.h>
#include "cJSON.h"

namespace {
bool integer(const cJSON* value, uint32_t* out) {
  if (!cJSON_IsNumber(value) || !isfinite(value->valuedouble) ||
      floor(value->valuedouble) != value->valuedouble || value->valuedouble < 0 ||
      value->valuedouble > INT32_MAX) return false;
  *out = static_cast<uint32_t>(value->valuedouble);
  return true;
}
bool unique(const cJSON* root) {
  for (const cJSON* a = root->child; a; a = a->next)
    for (const cJSON* b = a->next; b; b = b->next)
      if (a->string && b->string && !strcmp(a->string, b->string)) return false;
  return true;
}
int hex(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  return -1;
}
}

bool parse_golden_restore(const char* line, const char* firmware_hash,
                          uint32_t allowed_ops, uint32_t image_count, GoldenRestoreRequest* out) {
  if (!line || !out || !firmware_hash || !allowed_ops || strlen(line) >= kGoldenRestoreLineBytes) return false;
  // Bound cJSON recursion before allocating; this protocol needs only depth 3.
  int depth = 0;
  bool quoted = false, escaped = false;
  for (const char* p = line; *p; ++p) {
    if (escaped) { escaped = false; continue; }
    if (quoted && *p == '\\') { escaped = true; continue; }
    if (*p == '"') { quoted = !quoted; continue; }
    if (!quoted && (*p == '{' || *p == '[') && ++depth > 4) return false;
    if (!quoted && (*p == '}' || *p == ']') && --depth < 0) return false;
  }
  if (depth || quoted) return false;
  cJSON* root = cJSON_ParseWithOpts(line, nullptr, true);
  if (!root) return false;
  bool valid = false;
  do {
    if (!cJSON_IsObject(root) || !unique(root)) break;
    const cJSON* cmd = cJSON_GetObjectItemCaseSensitive(root, "cmd");
    const cJSON* hash = cJSON_GetObjectItemCaseSensitive(root, "firmware_hash");
    const cJSON* predictions = cJSON_GetObjectItemCaseSensitive(root, "predictions_hex");
    const cJSON* profiles = cJSON_GetObjectItemCaseSensitive(root, "profiles");
    uint32_t seq, start, count;
    if (!cJSON_IsString(cmd) || strcmp(cmd->valuestring, "restore_golden") ||
        !cJSON_IsString(hash) || strcmp(hash->valuestring, firmware_hash) ||
        !integer(cJSON_GetObjectItemCaseSensitive(root, "seq"), &seq) || !seq ||
        !integer(cJSON_GetObjectItemCaseSensitive(root, "image_start"), &start) ||
        !integer(cJSON_GetObjectItemCaseSensitive(root, "image_count"), &count) || !count ||
        start >= image_count || count > image_count - start || count > kGoldenRestoreMaxImages ||
        !cJSON_IsString(predictions) || strlen(predictions->valuestring) != 4 * count ||
        !cJSON_IsArray(profiles) || cJSON_GetArraySize(profiles) > 32) break;
    uint32_t mask = 0;
    bool good = true;
    memset(out->profiles, 0, sizeof(out->profiles));
    for (const cJSON* row = profiles->child; row; row = row->next) {
      uint32_t op, mean, samples;
      if (!cJSON_IsArray(row) || cJSON_GetArraySize(row) != 3 ||
          !integer(cJSON_GetArrayItem(row, 0), &op) || op >= 32 ||
          !(allowed_ops & (1u << op)) || (mask & (1u << op)) ||
          !integer(cJSON_GetArrayItem(row, 1), &mean) || !mean ||
          !integer(cJSON_GetArrayItem(row, 2), &samples) || !samples) { good = false; break; }
      mask |= 1u << op;
      out->profiles[op] = {mean, samples};
    }
    if (!good || mask != allowed_ops) break;
    for (uint32_t i = 0; i < count && good; ++i) {
      uint16_t value = 0;
      for (uint32_t j = 0; j < 4; ++j) {
        const int digit = hex(predictions->valuestring[4 * i + j]);
        if (digit < 0) { good = false; break; }
        value = static_cast<uint16_t>((value << 4) | digit);
      }
      out->predictions[i] = value;
    }
    if (!good) break;
    out->seq = static_cast<int32_t>(seq);
    out->start = start;
    out->count = count;
    out->profile_count = static_cast<uint32_t>(cJSON_GetArraySize(profiles));
    valid = true;
  } while (false);
  cJSON_Delete(root);
  return valid;
}
#endif
