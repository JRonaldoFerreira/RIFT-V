set(riftv_private_requires json esp_timer)
# ESP-IDF split the UART drivers into separate components in newer releases.
if(EXISTS "$ENV{IDF_PATH}/components/esp_driver_uart")
    list(APPEND riftv_private_requires esp_driver_uart esp_driver_usb_serial_jtag)
else()
    list(APPEND riftv_private_requires driver)
endif()
if(EXISTS "$ENV{IDF_PATH}/components/esp_app_format")
    list(APPEND riftv_private_requires esp_app_format)
else()
    list(APPEND riftv_private_requires app_update)
endif()

idf_component_register(
    SRCS "main_unified.cpp" "register_fi.cc" "register_fi_trampoline.S" "memory_fi.cc" "fi_cycles.cc" "adaptive_protocol.cc" "golden_restore.cc"
    INCLUDE_DIRS "."
    PRIV_REQUIRES ${riftv_private_requires}
)
