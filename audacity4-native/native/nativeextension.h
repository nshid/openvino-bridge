// ABI declarations adapted from Audacity 4.0.1 nativeextension.h (GPL-3.0-only).
#pragma once
#include <stdbool.h>
#include <stdint.h>
#if defined(_WIN32)
#define EXT_EXPORT __declspec(dllexport)
#else
#define EXT_EXPORT __attribute__((visibility("default")))
#endif
#define EXT_STATUS_OK ((int32_t)0)
#define EXT_STATUS_ERROR ((int32_t)1)
#define EXT_STATUS_UNKNOWN_CALL ((int32_t)2)
#define EXT_STATUS_INVALID_ARGUMENT ((int32_t)3)
#define EXT_VALUE_NONE ((uint32_t)0)
#define EXT_VALUE_BOOL ((uint32_t)1)
#define EXT_VALUE_NUMBER ((uint32_t)2)
#define EXT_VALUE_STRING ((uint32_t)3)
#define EXT_VALUE_OBJECT ((uint32_t)4)
#define EXT_VALUE_BUFFER ((uint32_t)5)
#pragma pack(push, 8)
typedef struct ext_buffer { void* data; uint64_t size; } ext_buffer;
typedef struct ext_value {
    uint32_t type;
    union { bool as_bool; double as_number; const char* as_string; void* as_object; ext_buffer as_buffer; };
} ext_value;
#pragma pack(pop)
