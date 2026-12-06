#pragma once
#include <stddef.h>
#include <stdint.h>

// uint32_t evidence supports exactly 32 members. Independent of ESP-IDF.
#ifndef MULTI_FI_MAX_COUNT
#define MULTI_FI_MAX_COUNT 2  // Native parser default; production build supplies YAML capacity.
#endif
static_assert(MULTI_FI_MAX_COUNT >= 1 && MULTI_FI_MAX_COUNT <= 32,
              "Dynamic groups require a capacity in 1..32");
constexpr size_t kDynamicLineBytes = 4096;
constexpr uint8_t kDynamicMaxFaults = MULTI_FI_MAX_COUNT;
constexpr uint32_t dynamic_expected_mask(uint8_t count) {
  return count == 32 ? UINT32_MAX : ((uint32_t{1} << count) - 1u);
}
static_assert(kDynamicLineBytes >= 128 + 64 * kDynamicMaxFaults,
              "Command buffer must fit every member without truncation");
enum class DynamicCommand { Invalid, Legacy, Capabilities, SetGroup, Run, Clear, Diagnostics };
struct DynamicFault {
  int32_t op, slot, slots, reg, bit;
};
struct DynamicRequest {
  DynamicCommand command;
  int32_t seq, group_id, image_id;
  int32_t golden_start, golden_count;
  uint8_t count;
  bool static_single;  // Diagnostic only: execute the single-fault hook path.
  bool output_vector;
  DynamicFault faults[kDynamicMaxFaults];
  const char* error;
};
DynamicRequest parse_dynamic_request(const char* line, uint32_t allowed_op_mask);
