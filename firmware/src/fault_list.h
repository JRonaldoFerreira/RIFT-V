#pragma once
#include <stdint.h>

typedef struct {
  int32_t fault_id;
  uint32_t op_index;
  uint32_t tensor_index;
  uint32_t tensor_offset;
  uint32_t tensor_length;
  uint32_t byte_in_tensor;
  uint32_t global_byte_offset;
  uint8_t bit_index;
} memory_fault_t;

static const memory_fault_t g_fault_list[] = {
  {432, 0u, 13u, 616u, 150u, 54u, 670u, 0u},
  {20432, 3u, 11u, 816u, 2400u, 2380u, 3196u, 0u},
  {168363, 6u, 9u, 3304u, 48000u, 18407u, 21711u, 3u},
  {486443, 12u, 7u, 51808u, 10080u, 9687u, 61495u, 3u},
  {497150, 14u, 5u, 62248u, 840u, 609u, 62857u, 6u},
};
static const uint32_t g_fault_list_count = 5u;
