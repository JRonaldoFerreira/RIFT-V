#pragma once
#include <stddef.h>
#include <stdint.h>

// Bounded pilot domain. Kept independent of ESP-IDF for native parser tests.
constexpr size_t kDynamicLineBytes = 1024;
constexpr uint8_t kDynamicMaxFaults = 2;
enum class DynamicCommand { Invalid, Legacy, Capabilities, SetGroup, Run, Clear };
struct DynamicFault {
  int32_t op, slot, slots, reg, bit;
};
struct DynamicRequest {
  DynamicCommand command;
  int32_t seq, group_id, image_id;
  uint8_t count;
  DynamicFault faults[kDynamicMaxFaults];
  const char* error;
};
DynamicRequest parse_dynamic_request(const char* line, uint32_t allowed_op_mask);
