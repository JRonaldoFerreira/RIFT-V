#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "driver/uart.h"
#if defined(FI_TRANSPORT_USB_SERIAL_JTAG)
#include "driver/usb_serial_jtag.h"
#endif
#include "esp_attr.h"
#include "esp_app_desc.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_random.h"
#include "esp_task_wdt.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "model_data.h"
#include "mnist_subset.h"

#include "fi_cycles.h"

#if defined(FI_CAMPAIGN_REGISTER) && defined(FI_CAMPAIGN_MEMORY)
#error "Define only one campaign: FI_CAMPAIGN_REGISTER or FI_CAMPAIGN_MEMORY"
#endif

#if !defined(FI_CAMPAIGN_REGISTER) && !defined(FI_CAMPAIGN_MEMORY)
#error "Define one campaign: FI_CAMPAIGN_REGISTER or FI_CAMPAIGN_MEMORY"
#endif

#if defined(FI_CAMPAIGN_REGISTER)
#include "register_fault_list.h"
#include "register_fi.h"
#include "register_operator_map.h"
#include "golden_restore.h"
#endif

#if defined(FI_CAMPAIGN_MEMORY)
#include "fault_list.h"
#include "memory_fi.h"
#include "tensor_map.h"
#endif

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "resolver_ops.h"

#if defined(FI_DYNAMIC_GROUP)
#include "adaptive_protocol.h"
#include "adaptive_identity.h"
// Older generated identities remain usable when independent validation is off.
#ifndef FI_VALIDATION_SHA256
#define FI_VALIDATION_SHA256 ""
#endif
#include "esp_app_desc.h"
#include "esp_random.h"
static register_fault_t g_dynamic_pool[kDynamicMaxFaults];
static uint16_t g_dynamic_indices[kDynamicMaxFaults] = {};
static uint8_t g_dynamic_count = 0;
static int32_t g_dynamic_group_id = -1;
#endif

// Shared boot identity also correlates conventional golden-cache restoration.
static uint32_t g_dynamic_boot_id;
static char g_dynamic_firmware_hash[65];

namespace {

#if defined(FI_CAMPAIGN_REGISTER)
constexpr const char* kTag = "registerfi";
#else
constexpr const char* kTag = "memoryfi";
#endif

#if defined(FI_CAMPAIGN_REGISTER)
constexpr uint32_t kRegisterTimerMinDelayUs = 25u;
constexpr uint32_t kRegisterTimerGuardUs = 8u;
#endif

static uint8_t* g_tensor_arena = nullptr;
static size_t g_tensor_arena_size = 0;

constexpr size_t kArenaHeapReserveBytes = 16 * 1024;
#if defined(FI_CAMPAIGN_MEMORY)
static uint8_t* g_model_ram = nullptr;
#endif

#if defined(FI_CAMPAIGN_REGISTER)
static register_fi_context_t g_register_fi_ctx;
#endif

#if defined(FI_CAMPAIGN_MEMORY)
static memory_fi_context_t g_memory_fi_ctx;
#endif

// -------------------------------------------------------------------
// Protocol transport — abstracts UART0 vs USB Serial/JTAG.
// When FI_TRANSPORT_USB_SERIAL_JTAG is defined the firmware talks
// through the chip's built-in USB Serial/JTAG controller (ESP32-C3,
// C5, C6, H2, P4 boards whose USB connector is wired to the native
// USB pins).  Otherwise the classic UART0 path is used.
// -------------------------------------------------------------------
#ifndef FI_PROTOCOL_BAUD
#define FI_PROTOCOL_BAUD 460800
#endif

#if defined(FI_DYNAMIC_GROUP)
constexpr size_t kProtocolCommandBytes = kDynamicLineBytes;
#elif defined(FI_CAMPAIGN_REGISTER)
constexpr size_t kProtocolCommandBytes = kGoldenRestoreLineBytes;
#else
constexpr size_t kProtocolCommandBytes = 256;
#endif

static char g_proto_buf[2048];

static void protocol_init_uart(void) {
#if defined(FI_TRANSPORT_USB_SERIAL_JTAG)
  usb_serial_jtag_driver_config_t usb_cfg = {
      .tx_buffer_size = 2048,
      .rx_buffer_size = kProtocolCommandBytes,
  };
  ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&usb_cfg));
#else
  const uart_config_t ucfg = {
      .baud_rate  = FI_PROTOCOL_BAUD,
      .data_bits  = UART_DATA_8_BITS,
      .parity     = UART_PARITY_DISABLE,
      .stop_bits  = UART_STOP_BITS_1,
      .flow_ctrl  = UART_HW_FLOWCTRL_DISABLE,
      .source_clk = UART_SCLK_DEFAULT,
  };
  ESP_ERROR_CHECK(uart_param_config(UART_NUM_0, &ucfg));
  ESP_ERROR_CHECK(uart_driver_install(UART_NUM_0, kProtocolCommandBytes, 2048, 0, NULL, 0));
#endif
}

static void proto_printf(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(g_proto_buf, sizeof(g_proto_buf), fmt, ap);
  va_end(ap);
  if (n > 0) {
    if (n >= static_cast<int>(sizeof(g_proto_buf))) n = sizeof(g_proto_buf) - 1;
#if defined(FI_TRANSPORT_USB_SERIAL_JTAG)
    usb_serial_jtag_write_bytes(g_proto_buf, n, pdMS_TO_TICKS(1000));
#else
    uart_write_bytes(UART_NUM_0, g_proto_buf, n);
#endif
  }
}

static int proto_read_byte(uint8_t *byte, TickType_t timeout) {
#if defined(FI_TRANSPORT_USB_SERIAL_JTAG)
  return usb_serial_jtag_read_bytes(byte, 1, timeout);
#else
  return uart_read_bytes(UART_NUM_0, byte, 1, timeout);
#endif
}

float dequantize_value(int8_t q, float scale, int32_t zero_point) {
  return (static_cast<int32_t>(q) - zero_point) * scale;
}

struct InferenceSummary {
  int pred_class;
  float top1_prob;
  bool ok;
  const char* injection_status;
#if defined(FI_CAMPAIGN_REGISTER)
  uint32_t delay_us;
  uint8_t register_id;
  const char* register_name;
  uint8_t time_slot_index;
  uint8_t time_slot_count;
#endif
};

#if defined(FI_DYNAMIC_GROUP)
// Fixed MNIST diagnostic snapshot, copied after Invoke, never inside the ISR.
static bool g_output_vector_enabled = false;
static int8_t g_output_int8[10];
static uint8_t g_output_count = 0;
static float g_output_scale;
static int32_t g_output_zero;
static uint32_t g_output_capture_us;
static uint64_t g_last_invoke_us;

void protocol_output_fields() {
  if (!g_output_vector_enabled || g_output_count != 10) return;
  proto_printf(",\"output_int8\":[");
  for (uint8_t i = 0; i < g_output_count; ++i)
    proto_printf("%s%d", i ? "," : "", static_cast<int>(g_output_int8[i]));
  proto_printf("],\"output_scale\":%.9g,\"output_zero_point\":%ld,\"output_capture_us\":%lu",
               static_cast<double>(g_output_scale), static_cast<long>(g_output_zero),
               static_cast<unsigned long>(g_output_capture_us));
}
#endif

InferenceSummary run_inference(tflite::MicroInterpreter* interpreter,
                               const float* image_ptr,
                               uint32_t image_size,
                               int32_t fault_index) {
#if defined(FI_DYNAMIC_GROUP)
  g_output_count = 0;  // A failed Invoke must never export the preceding image.
  g_last_invoke_us = 0;
#endif
  TfLiteTensor* input = interpreter->input(0);
  if (input == nullptr || input->type != kTfLiteInt8) {
    ESP_LOGE(kTag, "Input tensor is not int8.");
#if defined(FI_CAMPAIGN_REGISTER)
    return {-1, 0.0f, false, "input_not_int8", 0u, 0u, "", 0u, 0u};
#else
    return {-1, 0.0f, false, "input_not_int8"};
#endif
  }

  const float scale = input->params.scale;
  const int32_t zero = input->params.zero_point;
  for (uint32_t i = 0; i < image_size; ++i) {
    int32_t q = static_cast<int32_t>(roundf(image_ptr[i] / scale)) + zero;
    if (q < -128) {
      q = -128;
    }
    if (q > 127) {
      q = 127;
    }
    input->data.int8[i] = static_cast<int8_t>(q);
  }

#if defined(FI_CAMPAIGN_REGISTER)
  uint8_t register_id = 0u;
  const char* register_name = "";
  uint8_t time_slot_index = 0u;
  uint8_t time_slot_count = 0u;

  if (fault_index >= 0 && static_cast<uint32_t>(fault_index) < g_register_fi_ctx.fault_count) {
    const register_fault_t* fault = &g_register_fi_ctx.fault_list[fault_index];
    register_id = fault->register_id;
    register_name = register_fi_register_name(fault->register_id);
    time_slot_index = fault->time_slot_index;
    time_slot_count = fault->time_slot_count;
  }

  register_fi_begin_inference(&g_register_fi_ctx, fault_index);
#if defined(FI_DYNAMIC_GROUP)
  const int64_t invoke_start_us = esp_timer_get_time();
#endif
  const TfLiteStatus status = interpreter->Invoke();
#if defined(FI_DYNAMIC_GROUP)
  g_last_invoke_us = static_cast<uint64_t>(esp_timer_get_time() - invoke_start_us);
#endif

  const register_fi_injection_status_t reg_status = register_fi_get_last_status(&g_register_fi_ctx);
  const uint32_t delay_us = register_fi_get_current_delay_us(&g_register_fi_ctx);
  register_fi_end_inference(&g_register_fi_ctx);

  if (status != kTfLiteOk) {
    return {-1, 0.0f, false, register_fi_status_name(reg_status), delay_us, register_id, register_name,
            time_slot_index, time_slot_count};
  }
#endif

#if defined(FI_CAMPAIGN_MEMORY)
  memory_fi_begin_inference(&g_memory_fi_ctx, fault_index);

#if defined(FI_FAULT_TRANSIENT)
  const TfLiteStatus status = interpreter->Invoke();
  const bool was_injected = g_memory_fi_ctx.injected_this_inference;
  memory_fi_end_inference(&g_memory_fi_ctx);

  if (status != kTfLiteOk) {
    return {-1, 0.0f, false, was_injected ? "injected" : "idle"};
  }
#else
  uint8_t* injected_addr = nullptr;
  uint8_t saved_byte = 0u;
  bool injected = false;
  if (fault_index >= 0 && static_cast<uint32_t>(fault_index) < g_memory_fi_ctx.fault_count) {
    const memory_fault_t* fault = &g_memory_fi_ctx.fault_list[fault_index];
    injected_addr = memory_fi_resolve_addr(&g_memory_fi_ctx, fault);
    saved_byte = *injected_addr;
    g_memory_fi_ctx.saved_original_byte = saved_byte;
    *injected_addr ^= static_cast<uint8_t>(1u << fault->bit_index);
    injected = true;
  }

  const TfLiteStatus status = interpreter->Invoke();

  if (injected && injected_addr != nullptr) {
    *injected_addr = saved_byte;
  }

  memory_fi_end_inference(&g_memory_fi_ctx);

  if (status != kTfLiteOk) {
    return {-1, 0.0f, false, injected ? "injected" : "idle"};
  }
#endif
#endif

  TfLiteTensor* output = interpreter->output(0);
  if (output == nullptr || output->type != kTfLiteInt8) {
    ESP_LOGE(kTag, "Output tensor is not int8.");
#if defined(FI_CAMPAIGN_REGISTER)
    return {-1, 0.0f, false, "output_not_int8", 0u, 0u, "", 0u, 0u};
#else
    return {-1, 0.0f, false, "output_not_int8"};
#endif
  }

  const float out_scale = output->params.scale;
  const int32_t out_zero = output->params.zero_point;
#if defined(FI_DYNAMIC_GROUP)
  if (g_output_vector_enabled && output->bytes == sizeof(g_output_int8)) {
    const int64_t capture_start = esp_timer_get_time();
    memcpy(g_output_int8, output->data.int8, sizeof(g_output_int8));
    g_output_scale = out_scale;
    g_output_zero = out_zero;
    g_output_count = 10;
    g_output_capture_us = static_cast<uint32_t>(esp_timer_get_time() - capture_start);
  }
#endif
  int pred_class = 0;
  float top1 = -1e30f;
  for (int i = 0; i < output->dims->data[output->dims->size - 1]; ++i) {
    const float value = dequantize_value(output->data.int8[i], out_scale, out_zero);
    if (value > top1) {
      top1 = value;
      pred_class = i;
    }
  }

#if defined(FI_CAMPAIGN_REGISTER)
  return {pred_class, top1, true, register_fi_status_name(reg_status), delay_us, register_id, register_name,
          time_slot_index, time_slot_count};
#else
#if defined(FI_FAULT_TRANSIENT)
  return {pred_class, top1, true, was_injected ? "injected" : "idle"};
#else
  const bool fault_selected =
      (fault_index >= 0 && static_cast<uint32_t>(fault_index) < g_memory_fi_ctx.fault_count);
  return {pred_class, top1, true, fault_selected ? "injected" : "idle"};
#endif
#endif
}

}  // namespace

extern "C" {

void protocol_send_boot(void) {
#if defined(FI_DYNAMIC_GROUP)
  proto_printf("{\"event\":\"boot\",\"status\":\"ready\",\"boot_id\":%lu,"
               "\"firmware_hash\":\"%s\",\"protocol_version\":1,\"golden_restore\":1}\n",
               static_cast<unsigned long>(g_dynamic_boot_id), g_dynamic_firmware_hash);
#else
  char firmware_hash[65];
  const esp_app_desc_t* desc = esp_app_get_description();
  for (size_t i = 0; i < 32; ++i)
    snprintf(&firmware_hash[2 * i], 3, "%02x", desc->app_elf_sha256[i]);
  proto_printf("{\"event\":\"boot\",\"status\":\"ready\",\"firmware_hash\":\"%s\",\"boot_id\":%lu"
#if defined(FI_CAMPAIGN_REGISTER)
               ",\"golden_restore\":1"
#endif
               "}\n", firmware_hash, static_cast<unsigned long>(g_dynamic_boot_id));
#endif
}


void protocol_send_golden_result(int32_t image_id,
                                 int32_t label,
                                 int32_t pred_class,
                                 float top1_prob,
                                 const char* status) {
  proto_printf(
      "{\"event\":\"result\",\"phase\":\"golden\",\"mode\":\"golden\","
      "\"fault_model\":\"none\",\"fault_id\":-1,\"image_id\":%ld,\"label\":%ld,"
      "\"pred_class\":%ld,\"top1_prob\":%.6f,\"status\":\"%s\",\"injection_status\":\"none\"",
      static_cast<long>(image_id), static_cast<long>(label), static_cast<long>(pred_class), top1_prob, status);
#if defined(FI_DYNAMIC_GROUP)
  protocol_output_fields();
#endif
  proto_printf("}\n");
}

#if defined(FI_CAMPAIGN_REGISTER)
void protocol_send_fault_result(int32_t fault_id,
                                int32_t image_id,
                                int32_t label,
                                int32_t pred_class,
                                float top1_prob,
                                int32_t golden_pred_class,
                                float golden_top1_prob,
                                uint32_t operator_index,
                                uint8_t register_id,
                                const char* register_name,
                                uint8_t time_slot_index,
                                uint8_t time_slot_count,
                                uint32_t delay_us,
                                uint8_t bit_index,
                                const char* status,
                                const char* injection_status) {
  proto_printf(
      "{\"event\":\"result\",\"phase\":\"fault\",\"mode\":\"fault\","
      "\"fault_model\":\"register\","
      "\"fault_id\":%ld,\"image_id\":%ld,\"label\":%ld,\"pred_class\":%ld,"
      "\"top1_prob\":%.6f,\"golden_pred_class\":%ld,\"golden_top1_prob\":%.6f,"
      "\"operator_index\":%lu,\"register_id\":%u,\"register_name\":\"%s\","
      "\"time_slot_index\":%u,\"time_slot_count\":%u,\"delay_us\":%lu,\"bit_index\":%u,"
      "\"status\":\"%s\",\"injection_status\":\"%s\"}\n",
      static_cast<long>(fault_id), static_cast<long>(image_id), static_cast<long>(label),
      static_cast<long>(pred_class), top1_prob, static_cast<long>(golden_pred_class),
      golden_top1_prob, static_cast<unsigned long>(operator_index), static_cast<unsigned>(register_id),
      register_name, static_cast<unsigned>(time_slot_index), static_cast<unsigned>(time_slot_count),
      static_cast<unsigned long>(delay_us), static_cast<unsigned>(bit_index), status, injection_status);
}

void protocol_send_operator_profile(uint32_t operator_index,
                                    const char* op_name,
                                    uint32_t mean_duration_us,
                                    uint32_t samples) {
  proto_printf(
      "{\"event\":\"op_profile\",\"fault_model\":\"register\",\"operator_index\":%lu,"
      "\"operator_name\":\"%s\",\"mean_duration_us\":%lu,\"samples\":%lu}\n",
      static_cast<unsigned long>(operator_index), op_name, static_cast<unsigned long>(mean_duration_us),
      static_cast<unsigned long>(samples));
}
#endif

#if defined(FI_CAMPAIGN_MEMORY)
void protocol_send_fault_result(int32_t fault_id,
                                int32_t image_id,
                                int32_t label,
                                int32_t pred_class,
                                float top1_prob,
                                int32_t golden_pred_class,
                                float golden_top1_prob,
                                uint32_t operator_index,
                                uint32_t tensor_index,
                                uint32_t byte_in_tensor,
                                uint8_t bit_index,
                                const char* status,
                                const char* injection_status) {
  proto_printf(
      "{\"event\":\"result\",\"phase\":\"fault\",\"mode\":\"fault\","
      "\"fault_model\":\"memory\","
      "\"fault_id\":%ld,\"image_id\":%ld,\"label\":%ld,\"pred_class\":%ld,"
      "\"top1_prob\":%.6f,\"golden_pred_class\":%ld,\"golden_top1_prob\":%.6f,"
      "\"operator_index\":%lu,\"tensor_index\":%lu,\"byte_in_tensor\":%lu,\"bit_index\":%u,"
      "\"status\":\"%s\",\"injection_status\":\"%s\"}\n",
      static_cast<long>(fault_id), static_cast<long>(image_id), static_cast<long>(label),
      static_cast<long>(pred_class), top1_prob, static_cast<long>(golden_pred_class),
      golden_top1_prob, static_cast<unsigned long>(operator_index), static_cast<unsigned long>(tensor_index),
      static_cast<unsigned long>(byte_in_tensor), static_cast<unsigned>(bit_index), status, injection_status);
}
#endif

#if defined(MULTI_FI_MAX_COUNT) && !defined(FI_DYNAMIC_GROUP)
#if defined(FI_CAMPAIGN_REGISTER)
void protocol_send_multi_fault_result_register(
    int32_t group_id,
    uint8_t fault_count,
    int32_t image_id,
    int32_t label,
    int32_t pred_class,
    float top1_prob,
    int32_t golden_pred_class,
    float golden_top1_prob,
    const char* status,
    const char* injection_status) {
  proto_printf(
      "{\"event\":\"result\",\"phase\":\"fault\",\"mode\":\"multi_fault\","
      "\"fault_model\":\"register\","
      "\"group_id\":%ld,\"fault_count\":%u,\"image_id\":%ld,\"label\":%ld,"
      "\"pred_class\":%ld,\"top1_prob\":%.6f,"
      "\"golden_pred_class\":%ld,\"golden_top1_prob\":%.6f,"
      "\"status\":\"%s\",\"injection_status\":\"%s\"}\n",
      static_cast<long>(group_id), static_cast<unsigned>(fault_count),
      static_cast<long>(image_id), static_cast<long>(label),
      static_cast<long>(pred_class), top1_prob,
      static_cast<long>(golden_pred_class), golden_top1_prob,
      status, injection_status);
}
#endif

#if defined(FI_CAMPAIGN_MEMORY)
void protocol_send_multi_fault_result_memory(
    int32_t group_id,
    uint8_t fault_count,
    int32_t image_id,
    int32_t label,
    int32_t pred_class,
    float top1_prob,
    int32_t golden_pred_class,
    float golden_top1_prob,
    const char* status,
    const char* injection_status) {
  proto_printf(
      "{\"event\":\"result\",\"phase\":\"fault\",\"mode\":\"multi_fault\","
      "\"fault_model\":\"memory\","
      "\"group_id\":%ld,\"fault_count\":%u,\"image_id\":%ld,\"label\":%ld,"
      "\"pred_class\":%ld,\"top1_prob\":%.6f,"
      "\"golden_pred_class\":%ld,\"golden_top1_prob\":%.6f,"
      "\"status\":\"%s\",\"injection_status\":\"%s\"}\n",
      static_cast<long>(group_id), static_cast<unsigned>(fault_count),
      static_cast<long>(image_id), static_cast<long>(label),
      static_cast<long>(pred_class), top1_prob,
      static_cast<long>(golden_pred_class), golden_top1_prob,
      status, injection_status);
}
#endif
#endif  // MULTI_FI_MAX_COUNT

void protocol_send_progress(const char* phase, uint32_t current, uint32_t total) {
  proto_printf("{\"event\":\"progress\",\"phase\":\"%s\",\"current\":%lu,\"total\":%lu}\n",
               phase, static_cast<unsigned long>(current), static_cast<unsigned long>(total));
}

void protocol_send_done(void) {
  proto_printf("{\"event\":\"done\"}\n");
}

#if defined(FI_CAMPAIGN_REGISTER)
void protocol_send_overhead_summary_register(const register_fi_overhead_t* o) {
  if (o == nullptr) return;
  const uint32_t hz = g_fi_cpu_freq_hz ? g_fi_cpu_freq_hz : 1u;
  const double cycles_per_us = static_cast<double>(hz) / 1e6;
  const uint64_t total = o->before_op_cycles + o->after_op_cycles +
                         o->isr_cycles + o->isr_entry_cycles;
  const double total_per_inj = (o->injections > 0u)
      ? static_cast<double>(total) / static_cast<double>(o->injections)
      : 0.0;
  const double total_us_per_inj = (cycles_per_us > 0.0) ? total_per_inj / cycles_per_us : 0.0;
  /* JSON layout is split into two `proto_printf` calls because the
   * full payload (legacy fields + fine-grained breakdown) exceeds the
   * 256-byte vargs buffer some IDF builds use for `vsnprintf` in
   * `proto_printf`.  Emitting the line in two halves keeps the parser
   * happy because the framing is line-based (`\n` terminator). */
  proto_printf(
      "{\"event\":\"overhead_summary\",\"fault_model\":\"register\","
      "\"cpu_freq_hz\":%lu,\"injections\":%lu,"
      "\"before_op_cycles\":%lu,\"before_op_count\":%lu,"
      "\"after_op_cycles\":%lu,\"after_op_count\":%lu,"
      "\"isr_cycles\":%lu,\"isr_count\":%lu,"
      "\"isr_entry_cycles\":%lu,\"isr_entry_count\":%lu,"
      "\"before_fast_cycles\":%lu,\"before_fast_count\":%lu,"
      "\"before_slow_cycles\":%lu,\"before_slow_count\":%lu,"
      "\"timer_arm_cycles\":%lu,\"timer_arm_count\":%lu,"
      "\"after_fast_cycles\":%lu,\"after_fast_count\":%lu,"
      "\"timer_stop_cycles\":%lu,\"timer_stop_count\":%lu,"
      "\"total_cycles\":%llu,"
      "\"cycles_per_injection\":%.2f,\"us_per_injection\":%.3f}\n",
      static_cast<unsigned long>(hz),
      static_cast<unsigned long>(o->injections),
      static_cast<unsigned long>(o->before_op_cycles),
      static_cast<unsigned long>(o->before_op_count),
      static_cast<unsigned long>(o->after_op_cycles),
      static_cast<unsigned long>(o->after_op_count),
      static_cast<unsigned long>(o->isr_cycles),
      static_cast<unsigned long>(o->isr_count),
      static_cast<unsigned long>(o->isr_entry_cycles),
      static_cast<unsigned long>(o->isr_entry_count),
      static_cast<unsigned long>(o->before_fast_cycles),
      static_cast<unsigned long>(o->before_fast_count),
      static_cast<unsigned long>(o->before_slow_cycles),
      static_cast<unsigned long>(o->before_slow_count),
      static_cast<unsigned long>(o->timer_arm_cycles),
      static_cast<unsigned long>(o->timer_arm_count),
      static_cast<unsigned long>(o->after_fast_cycles),
      static_cast<unsigned long>(o->after_fast_count),
      static_cast<unsigned long>(o->timer_stop_cycles),
      static_cast<unsigned long>(o->timer_stop_count),
      static_cast<unsigned long long>(total),
      total_per_inj, total_us_per_inj);
}
#endif

#if defined(FI_CAMPAIGN_MEMORY)
void protocol_send_overhead_summary_memory(const memory_fi_overhead_t* o) {
  if (o == nullptr) return;
  const uint32_t hz = g_fi_cpu_freq_hz ? g_fi_cpu_freq_hz : 1u;
  const double cycles_per_us = static_cast<double>(hz) / 1e6;
  const uint64_t total = o->before_op_cycles + o->after_op_cycles;
  const double total_per_inj = (o->injections > 0u)
      ? static_cast<double>(total) / static_cast<double>(o->injections)
      : 0.0;
  const double total_us_per_inj = (cycles_per_us > 0.0) ? total_per_inj / cycles_per_us : 0.0;
  proto_printf(
      "{\"event\":\"overhead_summary\",\"fault_model\":\"memory\","
      "\"cpu_freq_hz\":%lu,\"injections\":%lu,"
      "\"before_op_cycles\":%llu,\"before_op_count\":%lu,"
      "\"after_op_cycles\":%llu,\"after_op_count\":%lu,"
      "\"skipped_before_op_count\":%lu,\"skipped_after_op_count\":%lu,"
      "\"active_op_hook_count\":%lu,"
      "\"total_cycles\":%llu,"
      "\"cycles_per_injection\":%.2f,\"us_per_injection\":%.3f}\n",
      static_cast<unsigned long>(hz),
      static_cast<unsigned long>(o->injections),
      static_cast<unsigned long long>(o->before_op_cycles),
      static_cast<unsigned long>(o->before_op_count),
      static_cast<unsigned long long>(o->after_op_cycles),
      static_cast<unsigned long>(o->after_op_count),
      static_cast<unsigned long>(o->skipped_before_op_count),
      static_cast<unsigned long>(o->skipped_after_op_count),
      static_cast<unsigned long>(o->active_op_hook_count),
      static_cast<unsigned long long>(total),
      total_per_inj, total_us_per_inj);
}
#endif

void protocol_send_overhead_calibration(const char* fault_model,
                                        int32_t fault_idx,
                                        int32_t image_id,
                                        uint32_t reps,
                                        uint64_t baseline_cycles_total,
                                        uint64_t fi_cycles_total,
                                        uint32_t baseline_injections,
                                        uint32_t fi_injections) {
  const uint32_t hz = g_fi_cpu_freq_hz ? g_fi_cpu_freq_hz : 1u;
  const double cycles_per_us = static_cast<double>(hz) / 1e6;
  const double baseline_per_inf = static_cast<double>(baseline_cycles_total) / static_cast<double>(reps);
  const double fi_per_inf = static_cast<double>(fi_cycles_total) / static_cast<double>(reps);
  const double delta_per_inf = fi_per_inf - baseline_per_inf;
  const uint32_t inj_per_inf = (fi_injections + reps - 1u) / reps;  /* ceil */
  const double per_inj = (inj_per_inf > 0u)
      ? delta_per_inf / static_cast<double>(inj_per_inf)
      : delta_per_inf;
  const double per_inj_us = (cycles_per_us > 0.0) ? per_inj / cycles_per_us : 0.0;
  proto_printf(
      "{\"event\":\"overhead_calibration\",\"fault_model\":\"%s\","
      "\"fault_id\":%ld,\"image_id\":%ld,\"reps\":%lu,\"cpu_freq_hz\":%lu,"
      "\"baseline_cycles_total\":%llu,\"fi_cycles_total\":%llu,"
      "\"baseline_cycles_per_inference\":%.2f,\"fi_cycles_per_inference\":%.2f,"
      "\"delta_cycles_per_inference\":%.2f,"
      "\"baseline_injections\":%lu,\"fi_injections\":%lu,"
      "\"injections_per_inference\":%lu,"
      "\"cycles_per_injection\":%.2f,\"us_per_injection\":%.3f}\n",
      fault_model,
      static_cast<long>(fault_idx), static_cast<long>(image_id),
      static_cast<unsigned long>(reps), static_cast<unsigned long>(hz),
      static_cast<unsigned long long>(baseline_cycles_total),
      static_cast<unsigned long long>(fi_cycles_total),
      baseline_per_inf, fi_per_inf, delta_per_inf,
      static_cast<unsigned long>(baseline_injections),
      static_cast<unsigned long>(fi_injections),
      static_cast<unsigned long>(inj_per_inf),
      per_inj, per_inj_us);
}

}  // extern "C"

// -------------------------------------------------------------------
// Command parsing — host-driven job protocol
// -------------------------------------------------------------------

enum FiCommand {
  FI_CMD_UNKNOWN = 0,
  FI_CMD_RUN_GOLDEN,
  FI_CMD_SKIP_GOLDEN,
  FI_CMD_RESTORE_GOLDEN,
  FI_CMD_RUN_JOB,
  FI_CMD_MEASURE_OVERHEAD,
  FI_CMD_GET_OVERHEAD,
  FI_CMD_DONE,
};

struct FiCommandData {
  FiCommand type;
  int32_t fault_idx;
  int32_t image_id;
  int32_t reps;
};

static int32_t json_extract_int(const char* json, const char* key) {
  char pattern[48];
  snprintf(pattern, sizeof(pattern), "\"%s\":", key);
  const char* p = strstr(json, pattern);
  if (!p) return -1;
  p += strlen(pattern);
  while (*p == ' ' || *p == '\t') ++p;
  char* end = nullptr;
  long val = strtol(p, &end, 10);
  if (end == p) return -1;
  return static_cast<int32_t>(val);
}

static FiCommandData parse_command(const char* line) {
  FiCommandData cmd = {};
  cmd.type = FI_CMD_UNKNOWN;
  cmd.fault_idx = -1;
  cmd.image_id = -1;
  cmd.reps = 0;
  if (strstr(line, "\"restore_golden\"")) {
    cmd.type = FI_CMD_RESTORE_GOLDEN;
  } else if (strstr(line, "\"skip_golden\"")) {
    cmd.type = FI_CMD_SKIP_GOLDEN;
  } else if (strstr(line, "\"run_golden\"")) {
    cmd.type = FI_CMD_RUN_GOLDEN;
  } else if (strstr(line, "\"run_job\"")) {
    cmd.type = FI_CMD_RUN_JOB;
    cmd.fault_idx = json_extract_int(line, "fi");
    cmd.image_id = json_extract_int(line, "img");
  } else if (strstr(line, "\"measure_overhead\"")) {
    cmd.type = FI_CMD_MEASURE_OVERHEAD;
    cmd.fault_idx = json_extract_int(line, "fi");
    cmd.image_id = json_extract_int(line, "img");
    cmd.reps = json_extract_int(line, "reps");
    if (cmd.reps <= 0) cmd.reps = 50;
  } else if (strstr(line, "\"get_overhead\"")) {
    cmd.type = FI_CMD_GET_OVERHEAD;
  } else if (strstr(line, "\"done\"")) {
    cmd.type = FI_CMD_DONE;
  }
  return cmd;
}

static int protocol_read_line(char* buf, size_t bufsize) {
  size_t len = 0;
  bool overflow = false;
  while (true) {
    uint8_t byte = 0;
    int n = proto_read_byte(&byte, pdMS_TO_TICKS(1000));
    if (n <= 0) {
      // A truncated command cannot join a later command after an idle gap.
      if (len || overflow) {
        len = 0;
        overflow = false;
#if defined(FI_DYNAMIC_GROUP)
        g_dynamic_count = 0;
        g_dynamic_group_id = -1;
        register_fi_clear_group(&g_register_fi_ctx);
#endif
        proto_printf("{\"event\":\"error\",\"seq\":-1,\"msg\":\"truncated_line\"}\n");
      }
      if (len == 0) protocol_send_boot();
      continue;
    }
    if (byte == '\n' || byte == '\r') {
      if (overflow) {
#if defined(FI_DYNAMIC_GROUP)
        g_dynamic_count = 0;
        g_dynamic_group_id = -1;
        register_fi_clear_group(&g_register_fi_ctx);
#endif
        proto_printf("{\"event\":\"error\",\"seq\":-1,\"msg\":\"line_too_large\"}\n");
        return -1;
      }
      if (len > 0) {
        buf[len] = '\0';
        return static_cast<int>(len);
      }
      continue;
    }
    if (len < bufsize - 1) {
      buf[len++] = static_cast<char>(byte);
    } else {
      overflow = true;
    }
  }
}

extern "C" void app_main(void) {
  protocol_init_uart();
  g_dynamic_boot_id = esp_random();
  if (!g_dynamic_boot_id) g_dynamic_boot_id = 1;
  const esp_app_desc_t* app_desc = esp_app_get_description();
  for (size_t i = 0; i < 32; ++i)
    snprintf(&g_dynamic_firmware_hash[2 * i], 3, "%02x", app_desc->app_elf_sha256[i]);
  setvbuf(stdout, NULL, _IOLBF, 256);
  fi_cycles_init();
  vTaskDelay(pdMS_TO_TICKS(1500));

  // ---- Allocate and load model BEFORE announcing boot ----
  // Memory FI requires a writable RAM copy to inject bit-flips into model weights.
  // Register FI only corrupts CPU registers during inference — model data is never
  // modified — so it can reference g_model_data (flash .rodata) directly, avoiding
  // a large heap allocation that may fail for bigger models on ESP32-C3.
#if defined(FI_CAMPAIGN_MEMORY)
  g_model_ram = static_cast<uint8_t*>(heap_caps_malloc(g_model_data_len, MALLOC_CAP_8BIT));
  if (g_model_ram == nullptr) {
    ESP_LOGE(kTag, "Failed to allocate model RAM copy.");
    return;
  }
  memcpy(g_model_ram, g_model_data, g_model_data_len);
  const tflite::Model* model = tflite::GetModel(g_model_ram);
#else
  const tflite::Model* model = tflite::GetModel(g_model_data);
#endif
  if (model == nullptr) {
    ESP_LOGE(kTag, "Failed to parse TFLite model.");
    return;
  }

  tflite::MicroMutableOpResolver<RIFTV_RESOLVER_OP_COUNT> resolver;
  riftv_populate_resolver(resolver);

  // ---- Auto-detect tensor arena size ----
#ifdef TENSOR_ARENA_SIZE_KB
  g_tensor_arena_size = static_cast<size_t>(TENSOR_ARENA_SIZE_KB) * 1024u;
#else
  {
    const size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_8BIT);
    g_tensor_arena_size = (largest > kArenaHeapReserveBytes)
                              ? (largest - kArenaHeapReserveBytes)
                              : 0u;
  }
#endif
  if (g_tensor_arena_size == 0u) {
    ESP_LOGE(kTag, "No heap available for tensor arena.");
    return;
  }
  g_tensor_arena = static_cast<uint8_t*>(
      heap_caps_aligned_alloc(16, g_tensor_arena_size, MALLOC_CAP_8BIT));
  if (g_tensor_arena == nullptr) {
    ESP_LOGE(kTag, "Failed to allocate tensor arena (%u bytes).",
             static_cast<unsigned>(g_tensor_arena_size));
    return;
  }

  tflite::MicroInterpreter interpreter(model, resolver, g_tensor_arena, g_tensor_arena_size);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    ESP_LOGE(kTag, "AllocateTensors failed (arena %u bytes).",
             static_cast<unsigned>(g_tensor_arena_size));
    heap_caps_free(g_tensor_arena);
    g_tensor_arena = nullptr;
    return;
  }

  const size_t arena_used = interpreter.arena_used_bytes();
  ESP_LOGI(kTag, "Tensor arena: %u / %u bytes used (%.1f%%)",
           static_cast<unsigned>(arena_used),
           static_cast<unsigned>(g_tensor_arena_size),
           100.0f * static_cast<float>(arena_used) / static_cast<float>(g_tensor_arena_size));

#if defined(FI_CAMPAIGN_REGISTER)
  register_fi_init(&g_register_fi_ctx, g_fault_list, g_fault_list_count, kRegisterTimerMinDelayUs,
                   kRegisterTimerGuardUs);
  register_fi_set_overhead_enabled(&g_register_fi_ctx, true);
#endif

#if defined(FI_CAMPAIGN_MEMORY)
  memory_fi_init(&g_memory_fi_ctx, g_model_ram, g_fault_list, g_fault_list_count);
  memory_fi_set_overhead_enabled(&g_memory_fi_ctx, true);
  ESP_LOGI(kTag, "Tensor map entries: %lu", static_cast<unsigned long>(g_tensor_map_count));
#endif

  const uint32_t image_size = kImageHeight * kImageWidth * kImageChannels;
  static int32_t golden_pred_class[kNumCampaignImages];
  static float golden_top1_prob[kNumCampaignImages];
  bool golden_done = false;
#if defined(FI_DYNAMIC_GROUP)
  static bool golden_valid[kNumCampaignImages] = {};
#endif
  bool wdt_active = false;

  // ---- Announce boot (neutral — firmware does NOT decide to resume) ----
  protocol_send_boot();

  proto_printf("{\"event\":\"arena_info\",\"arena_size\":%lu,\"arena_used\":%lu,\"cpu_freq_hz\":%lu}\n",
               static_cast<unsigned long>(g_tensor_arena_size),
               static_cast<unsigned long>(arena_used),
               static_cast<unsigned long>(g_fi_cpu_freq_hz));

#if defined(FI_CAMPAIGN_MEMORY)
  proto_printf("{\"event\":\"memory_map\","
               "\"model_base\":%lu,\"model_size\":%lu}\n",
               static_cast<unsigned long>(reinterpret_cast<uintptr_t>(g_model_ram)),
               static_cast<unsigned long>(g_model_data_len));
#endif

  // ---- Command loop — host drives the campaign ----
  static char cmd_buf[kProtocolCommandBytes];  // Keep the bounded JSON buffer off the task stack.
  while (true) {
    const int cmd_len = protocol_read_line(cmd_buf, sizeof(cmd_buf));
    if (cmd_len <= 0) continue;

#if defined(FI_CAMPAIGN_REGISTER)
    uint32_t allowed_op_mask = 0;
    for (uint32_t i = 0; i < g_register_op_names_count; ++i)
      if (g_register_op_names[i].op_index < 32)
        allowed_op_mask |= 1u << g_register_op_names[i].op_index;
#endif
#if defined(FI_DYNAMIC_GROUP)
    const DynamicRequest dynamic = parse_dynamic_request(cmd_buf, allowed_op_mask);
    if (dynamic.command == DynamicCommand::Invalid) {
      // Rejection invalidates the preceding configuration, never silently reuses it.
      g_dynamic_count = 0;
      g_dynamic_group_id = -1;
      register_fi_clear_group(&g_register_fi_ctx);
      proto_printf("{\"event\":\"error\",\"seq\":%ld,\"group_id\":%ld,\"msg\":\"%s\","
                   "\"boot_id\":%lu,\"firmware_hash\":\"%s\"}\n",
                   static_cast<long>(dynamic.seq), static_cast<long>(dynamic.group_id),
                   dynamic.error, static_cast<unsigned long>(g_dynamic_boot_id), g_dynamic_firmware_hash);
      continue;
    }
    if (dynamic.command == DynamicCommand::Capabilities) {
      proto_printf("{\"event\":\"capabilities\",\"seq\":%ld,\"protocol_version\":1,"
                   "\"dynamic_group\":true,"
#if defined(FI_FAULT_TRANSIENT)
                   "\"inter_operator_pairs\":1,"
#else
                   "\"inter_operator_pairs\":0,"
#endif
                   "\"injection_equivalence\":1,\"injection_state_version\":2,\"output_vector\":1,\"scoped_golden\":true,\"golden_restore\":1,\"max_faults\":%u,\"max_line_bytes\":%u,\"image_count\":%lu,"
                   "\"boot_id\":%lu,\"firmware_hash\":\"%s\",\"model_sha256\":\"%s\","
                   "\"subset_sha256\":\"%s\",\"validation_sha256\":\"%s\",\"fault_duration\":\"%s\",\"op_mask\":%lu}\n",
                   static_cast<long>(dynamic.seq), static_cast<unsigned>(kDynamicMaxFaults),
                   static_cast<unsigned>(kDynamicLineBytes), static_cast<unsigned long>(kNumCampaignImages),
                   static_cast<unsigned long>(g_dynamic_boot_id), g_dynamic_firmware_hash,
                   FI_MODEL_SHA256, FI_SUBSET_SHA256, FI_VALIDATION_SHA256,
#if defined(FI_FAULT_TRANSIENT)
                   "transient",
#else
                   "permanent",
#endif
                   static_cast<unsigned long>(allowed_op_mask));
      continue;
    }
    if (dynamic.command == DynamicCommand::Diagnostics) {
      g_output_vector_enabled = dynamic.output_vector;
      g_output_count = 0;
      proto_printf("{\"event\":\"diagnostics_ack\",\"seq\":%ld,\"output_vector\":%s,"
                   "\"boot_id\":%lu,\"firmware_hash\":\"%s\"}\n", static_cast<long>(dynamic.seq),
                   g_output_vector_enabled ? "true" : "false", static_cast<unsigned long>(g_dynamic_boot_id), g_dynamic_firmware_hash);
      continue;
    }
    if (dynamic.command == DynamicCommand::Clear) {
      g_dynamic_count = 0;
      g_dynamic_group_id = -1;
      register_fi_clear_group(&g_register_fi_ctx);
      proto_printf("{\"event\":\"clear_ack\",\"seq\":%ld,\"boot_id\":%lu,\"firmware_hash\":\"%s\"}\n",
                   static_cast<long>(dynamic.seq), static_cast<unsigned long>(g_dynamic_boot_id), g_dynamic_firmware_hash);
      continue;
    }
    if (dynamic.command == DynamicCommand::SetGroup) {
      register_fi_clear_group(&g_register_fi_ctx);
      g_dynamic_count = dynamic.count;
      g_dynamic_group_id = dynamic.group_id;
      for (uint8_t i = 0; i < dynamic.count; ++i) {
        g_dynamic_indices[i] = i;
        const DynamicFault& f = dynamic.faults[i];
        g_dynamic_pool[i] = {static_cast<int32_t>(i), static_cast<uint32_t>(f.op),
                            static_cast<uint8_t>(f.slot), static_cast<uint8_t>(f.slots),
                            static_cast<uint8_t>(f.reg), static_cast<uint8_t>(f.bit)};
      }
      proto_printf("{\"event\":\"group_ack\",\"seq\":%ld,\"group_id\":%ld,\"accepted\":true,"
                   "\"boot_id\":%lu,\"firmware_hash\":\"%s\"}\n", static_cast<long>(dynamic.seq),
                   static_cast<long>(dynamic.group_id), static_cast<unsigned long>(g_dynamic_boot_id), g_dynamic_firmware_hash);
      continue;
    }
    if (dynamic.command == DynamicCommand::Run) {
      const int32_t img = dynamic.image_id;
      if (!golden_done || !g_dynamic_count || (dynamic.static_single && g_dynamic_count != 1) || dynamic.group_id != g_dynamic_group_id ||
          img < 0 || static_cast<uint32_t>(img) >= kNumCampaignImages || !golden_valid[img]) {
        proto_printf("{\"event\":\"error\",\"seq\":%ld,\"msg\":\"dynamic_not_ready_or_invalid_image\"}\n",
                     static_cast<long>(dynamic.seq));
        continue;
      }
      if (!wdt_active) {
        const esp_task_wdt_config_t twdt_cfg = {.timeout_ms = 30000, .idle_core_mask = 0, .trigger_panic = true};
        esp_task_wdt_reconfigure(&twdt_cfg);
        wdt_active = true;
      }
      esp_task_wdt_add(NULL);
      // Match the conventional run_job scheduling boundary before allocation.
      vTaskDelay(1);
      esp_task_wdt_reset();
      InferenceSummary summary{};
      summary.pred_class = -1;
      summary.injection_status = "alloc_failed";
      g_output_count = 0;
      g_last_invoke_us = 0;
      g_register_fi_ctx.applied_mask = 0;
      const int64_t dynamic_start_us = esp_timer_get_time();
      // A fresh interpreter prevents a faulted invocation from polluting the next job.
      {
        tflite::MicroInterpreter fi_interp(model, resolver, g_tensor_arena, g_tensor_arena_size);
        if (fi_interp.AllocateTensors() == kTfLiteOk) {
          if (dynamic.static_single) {
            // Same binary, model, images, profiles, arena and timer. Only the
            // injection hook path changes. Restore the compiled list afterward.
            const register_fault_t* saved_list = g_register_fi_ctx.fault_list;
            const uint32_t saved_count = g_register_fi_ctx.fault_count;
            register_fi_clear_group(&g_register_fi_ctx);
            g_register_fi_ctx.fault_list = g_dynamic_pool;
            g_register_fi_ctx.fault_count = 1;
            summary = run_inference(&fi_interp, &g_mnist_images[img * image_size], image_size, 0);
            g_register_fi_ctx.fault_list = saved_list;
            g_register_fi_ctx.fault_count = saved_count;
            // Single path has status evidence rather than a per-member ISR bitmap.
            g_register_fi_ctx.applied_mask = !strcmp(summary.injection_status, "injected") ? 1u : 0u;
          } else {
            register_fi_set_group(&g_register_fi_ctx, g_dynamic_pool, g_dynamic_indices, g_dynamic_count);
            summary = run_inference(&fi_interp, &g_mnist_images[img * image_size], image_size, -1);
          }
        }
      }
      const uint32_t applied_mask = g_register_fi_ctx.applied_mask;
      register_fi_clear_group(&g_register_fi_ctx);
      const uint64_t dynamic_execution_us = static_cast<uint64_t>(esp_timer_get_time() - dynamic_start_us);
      esp_task_wdt_reset();
      esp_task_wdt_delete(NULL);  // Idle protocol/golden waits cannot trip the job watchdog.
      wdt_active = false;
      const uint32_t expected_mask = dynamic_expected_mask(g_dynamic_count);
      const char* injection = applied_mask == expected_mask ? "injected" :
          (applied_mask ? "partial" : summary.injection_status);
      proto_printf("{\"event\":\"result\",\"phase\":\"fault\",\"mode\":\"dynamic\",\"fault_model\":\"register\","
                   "\"seq\":%ld,\"group_id\":%ld,\"image_id\":%ld,\"label\":%ld,\"pred_class\":%d,"
                   "\"top1_prob\":%.6f,\"golden_pred_class\":%ld,\"status\":\"%s\",\"injection_status\":\"%s\","
                   "\"applied_mask\":%lu,\"applied_count\":%u,\"fault_count\":%u,\"device_execution_us\":%llu,"
                   "\"injection_path\":\"%s\",\"delay_us\":%lu,\"device_invoke_us\":%llu,"
                   "\"boot_id\":%lu,\"firmware_hash\":\"%s\"",
                   static_cast<long>(dynamic.seq), static_cast<long>(g_dynamic_group_id), static_cast<long>(img),
                   static_cast<long>(g_mnist_labels[img]), summary.pred_class, summary.top1_prob,
                   static_cast<long>(golden_pred_class[img]), summary.ok ? "ok" : "invoke_failed", injection,
                   static_cast<unsigned long>(applied_mask), static_cast<unsigned>(__builtin_popcount(applied_mask)),
                   g_dynamic_count, static_cast<unsigned long long>(dynamic_execution_us),
                   dynamic.static_single ? "static_single" : "dynamic", static_cast<unsigned long>(summary.delay_us),
                   static_cast<unsigned long long>(g_last_invoke_us),
                   static_cast<unsigned long>(g_dynamic_boot_id), g_dynamic_firmware_hash);
      protocol_output_fields();
      proto_printf("}\n");
      proto_printf("{\"event\":\"job_ack\",\"seq\":%ld,\"group_id\":%ld,\"image_id\":%ld,"
                   "\"boot_id\":%lu,\"firmware_hash\":\"%s\"}\n", static_cast<long>(dynamic.seq),
                   static_cast<long>(g_dynamic_group_id), static_cast<long>(img),
                   static_cast<unsigned long>(g_dynamic_boot_id), g_dynamic_firmware_hash);
      continue;
    }
    // Golden and legacy commands must never inherit an armed runtime group.
    register_fi_clear_group(&g_register_fi_ctx);
    g_dynamic_count = 0;
    g_dynamic_group_id = -1;
#endif
    const FiCommandData cmd = parse_command(cmd_buf);

#if defined(FI_CAMPAIGN_REGISTER)
    if (cmd.type == FI_CMD_RESTORE_GOLDEN) {
      // Rejection leaves jobs locked. Apply only a fully validated snapshot.
      golden_done = false;
#if defined(MULTI_FI_MAX_COUNT)
      register_fi_clear_group(&g_register_fi_ctx);
#endif
      register_fi_set_profiling(&g_register_fi_ctx, false);
      static GoldenRestoreRequest restored;
      if (!parse_golden_restore(cmd_buf, g_dynamic_firmware_hash, allowed_op_mask, kNumCampaignImages, &restored)) {
        proto_printf("{\"event\":\"error\",\"seq\":-1,\"msg\":\"invalid_golden_cache\"}\n");
        continue;
      }
      for (uint32_t op = 0; op < 32; ++op) {
        const auto& p = restored.profiles[op];
        g_register_fi_ctx.op_profiles[op] = {p.samples, static_cast<uint64_t>(p.mean_us) * p.samples, p.mean_us};
      }
#if defined(FI_DYNAMIC_GROUP)
      memset(golden_valid, 0, sizeof(golden_valid));
#endif
      for (uint32_t i = 0; i < restored.count; ++i) {
        const uint32_t image = restored.start + i;
        golden_pred_class[image] = restored.predictions[i];
        // Conventional capture attaches the original measured probability.
        golden_top1_prob[image] = 0.0f;
#if defined(FI_DYNAMIC_GROUP)
        golden_valid[image] = true;
#endif
      }
      // Warm kernels/caches after reboot without changing the measured timing
      // profiles. Check one already-audited image from this same phase only.
      const InferenceSummary warmup = run_inference(&interpreter,
          &g_mnist_images[restored.start * image_size], image_size, -1);
      if (!warmup.ok || warmup.pred_class != golden_pred_class[restored.start]) {
        proto_printf("{\"event\":\"error\",\"seq\":%ld,\"msg\":\"golden_cache_warmup_failed\"}\n",
                     static_cast<long>(restored.seq));
        continue;
      }
      register_fi_reset_overhead(&g_register_fi_ctx);
      golden_done = true;
      proto_printf("{\"event\":\"golden_restored\",\"seq\":%ld,\"boot_id\":%lu,\"firmware_hash\":\"%s\","
                   "\"image_start\":%lu,\"image_count\":%lu,\"profile_count\":%lu,"
                   "\"warmup_images\":1,\"warmup_image\":%lu,\"warmup_pred_class\":%ld}\n",
                   static_cast<long>(restored.seq), static_cast<unsigned long>(g_dynamic_boot_id),
                   g_dynamic_firmware_hash, static_cast<unsigned long>(restored.start),
                   static_cast<unsigned long>(restored.count), static_cast<unsigned long>(restored.profile_count),
                   static_cast<unsigned long>(restored.start), static_cast<long>(warmup.pred_class));
      continue;
    }
#endif

    // ---- run_golden: batch golden phase (no fault injection, safe) ----
    if (cmd.type == FI_CMD_RUN_GOLDEN) {
      uint32_t golden_start = 0, golden_stop = kNumCampaignImages;
#if defined(FI_DYNAMIC_GROUP)
      if (dynamic.golden_count >= 0) {
        golden_start = static_cast<uint32_t>(dynamic.golden_start);
        const uint32_t count = static_cast<uint32_t>(dynamic.golden_count);
        if (golden_start >= kNumCampaignImages || count > kNumCampaignImages - golden_start) {
          proto_printf("{\"event\":\"error\",\"msg\":\"invalid_golden_range\"}\n");
          continue;
        }
        golden_stop = golden_start + count;
      }
      if (wdt_active) {
        esp_task_wdt_delete(NULL);
        wdt_active = false;
      }
      tflite::MicroInterpreter golden_interp(model, resolver, g_tensor_arena, g_tensor_arena_size);
      if (golden_interp.AllocateTensors() != kTfLiteOk) {
        proto_printf("{\"event\":\"error\",\"msg\":\"golden_alloc_failed\"}\n");
        continue;
      }
#endif
      ESP_LOGI(kTag, "Running golden phase (%lu images)...",
               static_cast<unsigned long>(kNumCampaignImages));

#if defined(FI_CAMPAIGN_REGISTER)
      // Each real golden pass calibrates independently of restored/older data.
      memset(g_register_fi_ctx.op_profiles, 0, sizeof(g_register_fi_ctx.op_profiles));
      memset(g_register_fi_ctx.op_start_time_us, 0, sizeof(g_register_fi_ctx.op_start_time_us));
      register_fi_set_profiling(&g_register_fi_ctx, true);
#endif
#if defined(FI_CAMPAIGN_MEMORY)
      memory_fi_set_profiling(&g_memory_fi_ctx, true);
#endif

      protocol_send_progress("golden", 0, golden_stop - golden_start);
      for (uint32_t image_id = golden_start; image_id < golden_stop; ++image_id) {
        const float* image_ptr = &g_mnist_images[image_id * image_size];
        const InferenceSummary summary = run_inference(
#if defined(FI_DYNAMIC_GROUP)
            &golden_interp,
#else
            &interpreter,
#endif
            image_ptr, image_size, -1);
        golden_pred_class[image_id] = summary.pred_class;
        golden_top1_prob[image_id] = summary.top1_prob;
#if defined(FI_DYNAMIC_GROUP)
        golden_valid[image_id] = summary.ok;
#endif
        protocol_send_golden_result(static_cast<int32_t>(image_id), g_mnist_labels[image_id],
                                    summary.pred_class, summary.top1_prob,
                                    summary.ok ? "ok" : "invoke_failed");
        if (image_id % 10 == 0) {
          vTaskDelay(1);
        }
      }
      protocol_send_progress("golden", golden_stop - golden_start, golden_stop - golden_start);

#if defined(FI_CAMPAIGN_REGISTER)
      register_fi_set_profiling(&g_register_fi_ctx, false);
      for (uint32_t i = 0; i < g_register_op_names_count; ++i) {
        const uint32_t op_index = g_register_op_names[i].op_index;
        const uint32_t mean_us = register_fi_get_mean_duration_us(&g_register_fi_ctx, op_index);
        const uint32_t samples = g_register_fi_ctx.op_profiles[op_index].count;
        if (samples == 0u || mean_us == 0u) continue;
        protocol_send_operator_profile(op_index, g_register_op_names[i].op_name, mean_us, samples);
      }
      /* Reset overhead accumulators so the final `overhead_summary`
       * only reflects the fault-injection phase.  During the golden
       * phase each `register_fi_before_op` call also performs an
       * `esp_timer_get_time()` (profiling) which inflates the
       * accumulator with cycles that are unrelated to fault
       * injection — the microFI paper's "per injection" figure
       * intentionally excludes that monitoring noise. */
      register_fi_reset_overhead(&g_register_fi_ctx);
#endif
#if defined(FI_CAMPAIGN_MEMORY)
      memory_fi_set_profiling(&g_memory_fi_ctx, false);
      memory_fi_reset_overhead(&g_memory_fi_ctx);
#endif

      golden_done = true;
      proto_printf("{\"event\":\"golden_done\"}\n");
      ESP_LOGI(kTag, "Golden phase complete.");
      continue;
    }

    // ---- skip_golden: host already has golden data, just unlock jobs ----
    if (cmd.type == FI_CMD_SKIP_GOLDEN) {
      golden_done = true;
      proto_printf("{\"event\":\"golden_done\"}\n");
      ESP_LOGI(kTag, "Golden phase skipped (host-cached).");
      continue;
    }

    // ---- run_job: execute a single fault x image job ----
    if (cmd.type == FI_CMD_RUN_JOB) {
      if (!golden_done) {
        proto_printf("{\"event\":\"error\",\"msg\":\"golden_not_done\"}\n");
        continue;
      }

      const int32_t fi = cmd.fault_idx;
      const int32_t img = cmd.image_id;

      if (img < 0 || static_cast<uint32_t>(img) >= kNumCampaignImages) {
        proto_printf("{\"event\":\"error\",\"msg\":\"invalid_image_id\"}\n");
        continue;
      }

      if (!wdt_active) {
        const esp_task_wdt_config_t twdt_cfg = {
            .timeout_ms = 30000,
            .idle_core_mask = 0,
            .trigger_panic = true,
        };
        esp_task_wdt_reconfigure(&twdt_cfg);
        esp_task_wdt_add(NULL);
        wdt_active = true;
      }

      vTaskDelay(1);
      esp_task_wdt_reset();
#if defined(FI_CAMPAIGN_MEMORY)
      memcpy(g_model_ram, g_model_data, g_model_data_len);
#endif

#if defined(FI_CAMPAIGN_REGISTER)
      {
        const tflite::Model* fi_model = tflite::GetModel(g_model_data);
        tflite::MicroInterpreter fi_interp(fi_model, resolver, g_tensor_arena, g_tensor_arena_size);
        if (fi_interp.AllocateTensors() != kTfLiteOk) {
#if defined(MULTI_FI_MAX_COUNT) && !defined(FI_DYNAMIC_GROUP)
          if (static_cast<uint32_t>(fi) < g_fault_group_count) {
            const fault_group_t& group = g_fault_groups[fi];
            protocol_send_multi_fault_result_register(
                group.group_id, group.fault_count,
                img, g_mnist_labels[img], -1, 0.0f,
                golden_pred_class[img], golden_top1_prob[img],
                "invoke_failed", "alloc_failed");
          }
#else
          if (static_cast<uint32_t>(fi) < g_fault_list_count) {
            const register_fault_t& fault = g_fault_list[fi];
            protocol_send_fault_result(fault.fault_id, img, g_mnist_labels[img], -1,
                                       0.0f, golden_pred_class[img], golden_top1_prob[img], fault.op_index,
                                       fault.register_id, register_fi_register_name(fault.register_id),
                                       fault.time_slot_index, fault.time_slot_count, 0u, fault.bit_index,
                                       "invoke_failed", "alloc_failed");
          }
#endif
        } else {
#if defined(MULTI_FI_MAX_COUNT) && !defined(FI_DYNAMIC_GROUP)
          if (static_cast<uint32_t>(fi) < g_fault_group_count) {
            const fault_group_t& group = g_fault_groups[fi];
            register_fi_set_group(&g_register_fi_ctx, g_fault_pool, group.pool_indices, group.fault_count);
            const float* image_ptr = &g_mnist_images[img * image_size];
            const InferenceSummary summary = run_inference(&fi_interp, image_ptr, image_size, -1);
            protocol_send_multi_fault_result_register(
                group.group_id, group.fault_count,
                img, g_mnist_labels[img],
                summary.pred_class, summary.top1_prob,
                golden_pred_class[img], golden_top1_prob[img],
                summary.ok ? "ok" : "invoke_failed", summary.injection_status);
            register_fi_clear_group(&g_register_fi_ctx);
          }
#else
          if (static_cast<uint32_t>(fi) < g_fault_list_count) {
            const register_fault_t& fault = g_fault_list[fi];
            const float* image_ptr = &g_mnist_images[img * image_size];
            const InferenceSummary summary = run_inference(&fi_interp, image_ptr, image_size, fi);
            protocol_send_fault_result(fault.fault_id, img, g_mnist_labels[img],
                                       summary.pred_class, summary.top1_prob,
                                       golden_pred_class[img], golden_top1_prob[img],
                                       fault.op_index, summary.register_id,
                                       summary.register_name, summary.time_slot_index,
                                       summary.time_slot_count, summary.delay_us,
                                       fault.bit_index,
                                       summary.ok ? "ok" : "invoke_failed",
                                       summary.injection_status);
          }
#endif
        }
      }
#endif  // FI_CAMPAIGN_REGISTER

#if defined(FI_CAMPAIGN_MEMORY)
      {
#if defined(MULTI_FI_MAX_COUNT) && !defined(FI_DYNAMIC_GROUP)
        if (static_cast<uint32_t>(fi) < g_fault_group_count) {
          const fault_group_t& group = g_fault_groups[fi];
#if defined(FI_FAULT_TRANSIENT)
          memory_fi_set_group(&g_memory_fi_ctx, g_fault_pool, group.pool_indices, group.fault_count);
          const float* image_ptr = &g_mnist_images[img * image_size];
          const InferenceSummary summary = run_inference(&interpreter, image_ptr, image_size, -1);
          protocol_send_multi_fault_result_memory(
              group.group_id, group.fault_count,
              img, g_mnist_labels[img],
              summary.pred_class, summary.top1_prob,
              golden_pred_class[img], golden_top1_prob[img],
              summary.ok ? "ok" : "invoke_failed",
              summary.injection_status);
          memory_fi_clear_group(&g_memory_fi_ctx);
#else
          memory_fi_set_group(&g_memory_fi_ctx, g_fault_pool, group.pool_indices, group.fault_count);
          for (uint8_t fii = 0; fii < g_memory_fi_ctx.group_fault_count; ++fii) {
            const memory_fault_t* f = g_memory_fi_ctx.group_faults[fii];
            uint8_t* addr = memory_fi_resolve_addr(&g_memory_fi_ctx, f);
            g_memory_fi_ctx.saved_group_bytes[fii] = *addr;
            g_memory_fi_ctx.group_injection_active[fii] = true;
          }
          for (uint8_t fii = 0; fii < g_memory_fi_ctx.group_fault_count; ++fii) {
            const memory_fault_t* f = g_memory_fi_ctx.group_faults[fii];
            uint8_t* addr = memory_fi_resolve_addr(&g_memory_fi_ctx, f);
            *addr ^= static_cast<uint8_t>(1u << f->bit_index);
          }
          const float* image_ptr = &g_mnist_images[img * image_size];
          const InferenceSummary summary = run_inference(&interpreter, image_ptr, image_size, -1);
          for (int8_t fii = static_cast<int8_t>(g_memory_fi_ctx.group_fault_count) - 1; fii >= 0; --fii) {
            uint8_t* addr = memory_fi_resolve_addr(&g_memory_fi_ctx, g_memory_fi_ctx.group_faults[fii]);
            *addr = g_memory_fi_ctx.saved_group_bytes[fii];
            g_memory_fi_ctx.group_injection_active[fii] = false;
          }
          protocol_send_multi_fault_result_memory(
              group.group_id, group.fault_count,
              img, g_mnist_labels[img],
              summary.pred_class, summary.top1_prob,
              golden_pred_class[img], golden_top1_prob[img],
              summary.ok ? "ok" : "invoke_failed",
              summary.ok ? "injected" : "invoke_failed");
          memory_fi_clear_group(&g_memory_fi_ctx);
#endif
        }
#else
        if (static_cast<uint32_t>(fi) < g_fault_list_count) {
          const float* image_ptr = &g_mnist_images[img * image_size];
          const InferenceSummary summary = run_inference(&interpreter, image_ptr, image_size, fi);
          const memory_fault_t& fault = g_fault_list[fi];
          protocol_send_fault_result(fault.fault_id, img, g_mnist_labels[img],
                                     summary.pred_class, summary.top1_prob,
                                     golden_pred_class[img], golden_top1_prob[img],
                                     fault.op_index, fault.tensor_index, fault.byte_in_tensor,
                                     fault.bit_index,
                                     summary.ok ? "ok" : "invoke_failed",
                                     summary.injection_status);
        }
#endif  // MULTI_FI_MAX_COUNT
      }
#endif  // FI_CAMPAIGN_MEMORY

      proto_printf("{\"event\":\"job_ack\"}\n");
      continue;
    }

    // ---- get_overhead: emit aggregate overhead snapshot ----
    if (cmd.type == FI_CMD_GET_OVERHEAD) {
#if defined(FI_CAMPAIGN_REGISTER)
      register_fi_overhead_t snap{};
      register_fi_get_overhead(&g_register_fi_ctx, &snap);
      protocol_send_overhead_summary_register(&snap);
#elif defined(FI_CAMPAIGN_MEMORY)
      memory_fi_overhead_t snap{};
      memory_fi_get_overhead(&g_memory_fi_ctx, &snap);
      protocol_send_overhead_summary_memory(&snap);
#endif
      continue;
    }

    // ---- measure_overhead: microFI-style calibration ---------------
    // Runs `reps` baseline inferences (no fault injection) and `reps`
    // inferences with the supplied fault, then reports the delta in
    // CPU cycles per injection.  This is the number directly
    // comparable to the microFI paper's "~1300 cycles / 8.1 µs per
    // injection" figure.
    if (cmd.type == FI_CMD_MEASURE_OVERHEAD) {
      const int32_t fi = cmd.fault_idx;
      int32_t img = cmd.image_id;
      if (img < 0) img = 0;
      if (static_cast<uint32_t>(img) >= kNumCampaignImages) img = 0;
      const uint32_t reps = static_cast<uint32_t>(cmd.reps);
      const float* image_ptr = &g_mnist_images[img * image_size];

      ESP_LOGI(kTag, "Overhead calibration: fault=%ld img=%ld reps=%lu",
               static_cast<long>(fi), static_cast<long>(img),
               static_cast<unsigned long>(reps));

      uint64_t baseline_cycles = 0u;
      uint64_t fi_cycles = 0u;
      uint32_t baseline_injections_before = 0u;
      uint32_t fi_injections_before = 0u;
      uint32_t baseline_injections_after = 0u;
      uint32_t fi_injections_after = 0u;

#if defined(FI_CAMPAIGN_REGISTER)
      {
        register_fi_overhead_t snap{};
        register_fi_get_overhead(&g_register_fi_ctx, &snap);
        baseline_injections_before = snap.injections;
      }
#endif
#if defined(FI_CAMPAIGN_MEMORY)
      {
        memory_fi_overhead_t snap{};
        memory_fi_get_overhead(&g_memory_fi_ctx, &snap);
        baseline_injections_before = snap.injections;
      }
#endif

      /* Phase A — baseline (no FI). Reuses the standard run_inference
       * codepath with fault_index = -1 so the hooks early-out and the
       * timer is never armed. */
      for (uint32_t r = 0; r < reps; ++r) {
        const uint32_t t0 = fi_read_cycles();
#if defined(FI_CAMPAIGN_REGISTER)
        (void)run_inference(&interpreter, image_ptr, image_size, -1);
#elif defined(FI_CAMPAIGN_MEMORY)
        (void)run_inference(&interpreter, image_ptr, image_size, -1);
#endif
        const uint32_t t1 = fi_read_cycles();
        baseline_cycles += static_cast<uint64_t>(t1 - t0);
      }

#if defined(FI_CAMPAIGN_REGISTER)
      {
        register_fi_overhead_t snap{};
        register_fi_get_overhead(&g_register_fi_ctx, &snap);
        baseline_injections_after = snap.injections;
        fi_injections_before = snap.injections;
      }
#endif
#if defined(FI_CAMPAIGN_MEMORY)
      {
        memory_fi_overhead_t snap{};
        memory_fi_get_overhead(&g_memory_fi_ctx, &snap);
        baseline_injections_after = snap.injections;
        fi_injections_before = snap.injections;
      }
#endif

      /* Phase B — same inferences, this time with the chosen fault.
       * For Memory-FI the bit-flip is applied around `Invoke`, so we
       * must build a fresh model copy each rep to guarantee the byte
       * is restored — `run_inference` already does that internally. */
#if defined(FI_CAMPAIGN_REGISTER)
      if (fi >= 0 && static_cast<uint32_t>(fi) < g_fault_list_count) {
        const tflite::Model* fi_model = tflite::GetModel(g_model_data);
        tflite::MicroInterpreter fi_interp(fi_model, resolver, g_tensor_arena, g_tensor_arena_size);
        if (fi_interp.AllocateTensors() == kTfLiteOk) {
          for (uint32_t r = 0; r < reps; ++r) {
            const uint32_t t0 = fi_read_cycles();
            (void)run_inference(&fi_interp, image_ptr, image_size, fi);
            const uint32_t t1 = fi_read_cycles();
            fi_cycles += static_cast<uint64_t>(t1 - t0);
            esp_task_wdt_reset();
          }
        }
      }
#endif
#if defined(FI_CAMPAIGN_MEMORY)
      if (fi >= 0 && static_cast<uint32_t>(fi) < g_fault_list_count) {
        for (uint32_t r = 0; r < reps; ++r) {
          memcpy(g_model_ram, g_model_data, g_model_data_len);
          const uint32_t t0 = fi_read_cycles();
          (void)run_inference(&interpreter, image_ptr, image_size, fi);
          const uint32_t t1 = fi_read_cycles();
          fi_cycles += static_cast<uint64_t>(t1 - t0);
          esp_task_wdt_reset();
        }
      }
#endif

#if defined(FI_CAMPAIGN_REGISTER)
      {
        register_fi_overhead_t snap{};
        register_fi_get_overhead(&g_register_fi_ctx, &snap);
        fi_injections_after = snap.injections;
        protocol_send_overhead_calibration(
            "register", fi, img, reps, baseline_cycles, fi_cycles,
            baseline_injections_after - baseline_injections_before,
            fi_injections_after - fi_injections_before);
        protocol_send_overhead_summary_register(&snap);
      }
#endif
#if defined(FI_CAMPAIGN_MEMORY)
      {
        memory_fi_overhead_t snap{};
        memory_fi_get_overhead(&g_memory_fi_ctx, &snap);
        fi_injections_after = snap.injections;
        protocol_send_overhead_calibration(
            "memory", fi, img, reps, baseline_cycles, fi_cycles,
            baseline_injections_after - baseline_injections_before,
            fi_injections_after - fi_injections_before);
        protocol_send_overhead_summary_memory(&snap);
      }
#endif
      continue;
    }

    // ---- done: host signals campaign end ----
    if (cmd.type == FI_CMD_DONE) {
      /* Silence ESP-IDF logging on the campaign UART before emitting
       * the final structured events.  Otherwise FreeRTOS / esp_log
       * messages (e.g. "Returned from app_main()") can interleave with
       * the last `proto_printf` and corrupt the JSON line — the host
       * then drops the whole overhead_summary as "Non-JSON". */
      esp_log_level_set("*", ESP_LOG_NONE);
#if defined(FI_CAMPAIGN_REGISTER)
      {
        register_fi_overhead_t snap{};
        register_fi_get_overhead(&g_register_fi_ctx, &snap);
        protocol_send_overhead_summary_register(&snap);
      }
#elif defined(FI_CAMPAIGN_MEMORY)
      {
        memory_fi_overhead_t snap{};
        memory_fi_get_overhead(&g_memory_fi_ctx, &snap);
        protocol_send_overhead_summary_memory(&snap);
      }
#endif
      break;
    }

    ESP_LOGW(kTag, "Unknown command: %s", cmd_buf);
  }

  // ---- Cleanup ----
  if (wdt_active) {
    esp_task_wdt_delete(NULL);
    const esp_task_wdt_config_t twdt_cfg = {
        .timeout_ms = 30000,
        .idle_core_mask = (1 << 0),
        .trigger_panic = false,
    };
    esp_task_wdt_reconfigure(&twdt_cfg);
  }

#if defined(FI_CAMPAIGN_REGISTER)
  register_fi_deinit(&g_register_fi_ctx);
#endif

  protocol_send_done();

  /* Make sure the last two JSON lines (overhead_summary + done) have
   * fully left the UART FIFO before the FreeRTOS task scheduler
   * destroys app_main and emits its own "Returned from app_main()"
   * log line that would otherwise interleave with our final payload. */
#if defined(FI_TRANSPORT_USB_SERIAL_JTAG)
  vTaskDelay(pdMS_TO_TICKS(300));
#else
  uart_wait_tx_done(UART_NUM_0, pdMS_TO_TICKS(1000));
  vTaskDelay(pdMS_TO_TICKS(200));
#endif

  /* Park the task instead of returning so the FreeRTOS scheduler does
   * not announce the app_main return on the same UART the host is
   * still draining.  The host already saw {"event":"done"} and closes
   * the serial port; the chip reboots on the next host campaign. */
  while (true) {
    vTaskDelay(portMAX_DELAY);
  }
}
