#pragma once
#include <stddef.h>
#include <stdint.h>

constexpr size_t kGoldenRestoreLineBytes = 4096;
constexpr size_t kGoldenRestoreMaxImages = 1024;
struct GoldenRestoreProfile {
  uint32_t mean_us, samples;
};
struct GoldenRestoreRequest {
  int32_t seq;
  uint32_t start, count, profile_count;
  GoldenRestoreProfile profiles[32];
  uint16_t predictions[kGoldenRestoreMaxImages];
};

// Validate the complete request before changing live profiling/golden state.
bool parse_golden_restore(const char* line, const char* firmware_hash,
                          uint32_t allowed_ops, uint32_t image_count, GoldenRestoreRequest* out);
