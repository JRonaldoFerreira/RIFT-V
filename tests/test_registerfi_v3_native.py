"""Execute production RegisterFI hooks with a deterministic fake timer/frame.

This checks state semantics, not ESP32 interrupt latency or real register liveness.
"""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_native_hook_equivalence_multievent_and_cleanup(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("Native C++ compiler required")
    root = Path(__file__).resolve().parents[1]
    headers = {
        "esp_attr.h": "#define IRAM_ATTR\n",
        "esp_check.h": "",
        "freertos/FreeRTOS.h": "#include <stdint.h>\ntypedef uint32_t StackType_t;\n",
        "register_fault_list.h": """#include <stdint.h>
struct register_fault_t { int32_t fault_id; uint32_t op_index;
  uint8_t time_slot_index, time_slot_count, register_id, bit_index; };
""",
        "riscv/rvruntime-frames.h": "struct RvExcFrame { long mepc; unsigned int " +
            ",".join("ra sp gp tp t0 t1 t2 s0 s1 a0 a1 a2 a3 a4 a5 a6 a7 s2 s3 s4 s5 s6 s7 s8 s9 s10 s11 t3 t4 t5 t6".split()) + "; };\n",
        "esp_timer.h": """#pragma once
#include <stdint.h>
#define ESP_OK 0
#define ESP_TIMER_ISR 1
struct FakeTimer { bool active; uint64_t delay; void (*callback)(void*); void* arg; };
typedef FakeTimer* esp_timer_handle_t;
struct esp_timer_create_args_t { void (*callback)(void*); void* arg; int dispatch_method; const char* name; bool skip_unhandled_events; };
extern FakeTimer timer_instance;
inline int esp_timer_create(const esp_timer_create_args_t* a, esp_timer_handle_t* t) { timer_instance={false,0,a->callback,a->arg}; *t=&timer_instance; return 0; }
inline bool esp_timer_is_active(esp_timer_handle_t t) { return t->active; }
inline int esp_timer_start_once(esp_timer_handle_t t, uint64_t d) { t->active=true; t->delay=d; return 0; }
inline int esp_timer_stop(esp_timer_handle_t t) { t->active=false; return 0; }
inline int esp_timer_delete(esp_timer_handle_t) { return 0; }
inline int64_t esp_timer_get_time() { static int64_t time=0; return ++time; }
"""}
    for name, content in headers.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    harness = tmp_path / "hooks.cpp"
    harness.write_text(r'''
#include "register_fi.h"
#include "esp_timer.h"
#include "riscv/rvruntime-frames.h"
#include <cassert>
FakeTimer timer_instance{};
extern "C" {
volatile uint32_t g_fi_cpu_freq_hz = 160000000;
uint32_t fi_read_cycles() { return 0; }
void _fi_trampoline() {}
void* pxCurrentTCBs[1];
}
struct Tcb { uint32_t* stack; };
int main() {
  RvExcFrame frame{}; Tcb tcb{reinterpret_cast<uint32_t*>(&frame)};
  pxCurrentTCBs[0] = &tcb;
  register_fault_t pool[] = {{0,3,0,1,16,6}, {1,6,0,1,16,7}, {2,3,1,2,16,8}};
  register_fi_context_t ctx{};
  register_fi_init(&ctx, pool, 3, 10, 1);
  ctx.op_profiles[3].mean_duration_us=100;
  ctx.op_profiles[6].mean_duration_us=200;
  auto fire=[] { timer_instance.active=false; timer_instance.callback(timer_instance.arg); };
  register_fi_begin_inference(&ctx, 0);
  register_fi_before_op(&ctx, 3);
  assert(timer_instance.delay==50);
  fire(); assert(frame.a7==64 && register_fi_get_last_status(&ctx)==REGISTER_FI_INJECTED);
  register_fi_after_op(&ctx,3); register_fi_end_inference(&ctx);
  uint16_t single[]={0}; frame.a7=0;
  register_fi_set_group(&ctx,pool,single,1); register_fi_begin_inference(&ctx,-1);
  register_fi_before_op(&ctx,3); assert(timer_instance.delay==50); fire();
  assert(frame.a7==64 && ctx.applied_mask==1);
  register_fi_after_op(&ctx,3); register_fi_end_inference(&ctx);
  uint16_t pair[]={0,1}; frame.a7=0;
  register_fi_set_group(&ctx,pool,pair,2); register_fi_begin_inference(&ctx,-1);
  assert(g_microfi_active_op_mask==((1u<<3)|(1u<<6)));
  register_fi_before_op(&ctx,3); fire(); register_fi_after_op(&ctx,3);
  assert(ctx.applied_mask==1 && !ctx.op_active && ctx.op_fault_count==0);
  register_fi_before_op(&ctx,6); assert(timer_instance.delay==100); fire(); register_fi_after_op(&ctx,6);
  assert(ctx.applied_mask==3 && frame.a7==192); register_fi_end_inference(&ctx);
  register_fi_begin_inference(&ctx,-1); assert(ctx.applied_mask==0);
  register_fi_before_op(&ctx,3); fire(); register_fi_after_op(&ctx,3);
  register_fi_before_op(&ctx,6); register_fi_after_op(&ctx,6); // timer did not fire
  assert(ctx.applied_mask==1); register_fi_end_inference(&ctx);
  register_fi_clear_group(&ctx); register_fi_begin_inference(&ctx,-1);
  assert(ctx.applied_mask==0 && g_microfi_active_op_mask==0);
  register_fi_before_op(&ctx,3); assert(!timer_instance.active);
  register_fi_end_inference(&ctx);
  // Exit Invoke before after_op, then clear while a timer is still armed.
  register_fi_set_group(&ctx,pool,pair,2); register_fi_begin_inference(&ctx,-1);
  register_fi_before_op(&ctx,3); assert(timer_instance.active && ctx.op_fault_count==1);
  register_fi_end_inference(&ctx);
  assert(!timer_instance.active && ctx.op_fault_count==0 && ctx.op_fault_next_idx==0);
  register_fi_begin_inference(&ctx,-1); register_fi_before_op(&ctx,3);
  register_fi_clear_group(&ctx);
  assert(!timer_instance.active && ctx.applied_mask==0 && g_microfi_active_op_mask==0);
  auto saved=frame.a7; fire(); assert(frame.a7==saved); // stale callback is harmless
  // Same timer semantics for noninitial temporal slots and high/sign bits.
  for (int slot=0; slot<3; ++slot) {
    register_fault_t trial{0,3,(uint8_t)slot,3,16,(uint8_t)(slot==2 ? 31 : slot)};
    ctx.fault_list=&trial; ctx.fault_count=1; frame.a7=0;
    register_fi_begin_inference(&ctx,0); register_fi_before_op(&ctx,3);
    auto delay=timer_instance.delay; fire(); assert(frame.a7==(1u<<trial.bit_index));
    register_fi_end_inference(&ctx); frame.a7=0;
    register_fi_set_group(&ctx,&trial,single,1); register_fi_begin_inference(&ctx,-1);
    register_fi_before_op(&ctx,3); assert(timer_instance.delay==delay); fire();
    assert(frame.a7==(1u<<trial.bit_index) && ctx.applied_mask==1);
    register_fi_end_inference(&ctx); register_fi_clear_group(&ctx);
  }
  ctx.fault_list=pool; ctx.fault_count=3;
  // Regression: a noninitial slot without a profile must fail on both paths.
  ctx.op_profiles[3].mean_duration_us=0;
  register_fi_begin_inference(&ctx,2); register_fi_before_op(&ctx,3);
  assert(!timer_instance.active && ctx.last_injection_status==REGISTER_FI_TIMING_WINDOW_TOO_SHORT);
  register_fi_end_inference(&ctx); uint16_t invalid[]={2};
  register_fi_set_group(&ctx,pool,invalid,1); register_fi_begin_inference(&ctx,-1);
  register_fi_before_op(&ctx,3);
  assert(!timer_instance.active && ctx.applied_mask==0 && ctx.last_injection_status==REGISTER_FI_TIMING_WINDOW_TOO_SHORT);
  register_fi_end_inference(&ctx); register_fi_deinit(&ctx);
}
''')
    exe = tmp_path / "hooks.exe"
    command = [compiler, "-std=c++17", "-DFI_CAMPAIGN_REGISTER", "-DFI_FAULT_TRANSIENT", "-DMULTI_FI_MAX_COUNT=2",
               "-I", str(tmp_path), "-I", str(root / "firmware/src"), str(harness),
               str(root / "firmware/src/register_fi.cc"), "-o", str(exe)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
