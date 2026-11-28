#include "game_knockback.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <cmath>
#include <cstring>

namespace jr {
namespace {

constexpr std::uintptr_t kRvaKnockback = 0x2A01B0;
constexpr std::uintptr_t kRvaKnockbackStub = 0xFDA8;
constexpr std::uintptr_t kRvaEntityList = 0x566458;
constexpr std::size_t kSlotKnockback = 320;
constexpr std::size_t kOffAngles = 0x410;
const unsigned char kKnockbackCode[8] = {0x56, 0x57, 0x8B, 0xF1, 0xE8, 0xB2, 0x33, 0xD7}; // push esi; push edi; mov esi,ecx; call

typedef bool(__fastcall* KnockbackFn)(void* self, void* edx, void* attacker, int activity);

bool code_matches(const unsigned char* at, const unsigned char* expected, std::size_t n) {
    __try { return std::memcmp(at, expected, n) == 0; }
    __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

bool stub_targets(const unsigned char* stub, const unsigned char* target) {
    __try {
        if (stub[0] != 0xE9) return false;
        std::int32_t rel = 0;
        std::memcpy(&rel, stub + 1, 4);
        return stub + 5 + rel == target;
    } __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

} // namespace

bool GameKnockback::init() {
    reset();
    HMODULE vampire = GetModuleHandleW(L"vampire.dll");
    if (!vampire) return false;
    const auto* base = reinterpret_cast<const unsigned char*>(vampire);
    if (!code_matches(base + kRvaKnockback, kKnockbackCode, sizeof(kKnockbackCode))) return false;
    if (!stub_targets(base + kRvaKnockbackStub, base + kRvaKnockback)) return false;
    stub_ = base + kRvaKnockbackStub;
    list_global_ = reinterpret_cast<const std::uintptr_t*>(base + kRvaEntityList);
    return true;
}

void* GameKnockback::entity(std::uint32_t handle) const {
    if (!list_global_ || handle == 0xFFFFFFFFu) return nullptr;
    __try {
        const auto* list = reinterpret_cast<const unsigned char*>(*list_global_);
        if (!list) return nullptr;
        const unsigned char* entry = list + 4 + 12 * static_cast<std::size_t>(handle & 0x1fffu);
        if (*reinterpret_cast<const std::uint32_t*>(entry + 4) != (handle >> 13)) return nullptr;
        return *reinterpret_cast<void* const*>(entry);
    } __except (EXCEPTION_EXECUTE_HANDLER) { return nullptr; }
}

bool GameKnockback::can_knock_back(void* npc) const {
    if (!stub_ || !npc) return false;
    __try { return (*static_cast<const unsigned char* const* const*>(npc))[kSlotKnockback] == stub_; }
    __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

bool GameKnockback::start(void* npc, int activity, bool& started) const {
    started = false;
    if (!can_knock_back(npc) || activity < 0) return false;
    __try {
        started = reinterpret_cast<KnockbackFn>((*static_cast<void***>(npc))[kSlotKnockback])(npc, nullptr, nullptr, activity);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

bool GameKnockback::yaw(void* npc, float& out) const {
    if (!npc) return false;
    __try {
        float a[3];
        std::memcpy(a, static_cast<const unsigned char*>(npc) + kOffAngles, sizeof(a));
        if (!std::isfinite(a[1])) return false;
        out = a[1];
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

void GameKnockback::classname(void* e, char (&out)[64]) const {
    out[0] = '\0';
    if (!e) return;
    __try {
        const char* s = *reinterpret_cast<const char* const*>(static_cast<const unsigned char*>(e) + 0x11C);
        if (!s) return;
        std::size_t i = 0;
        for (; i < sizeof(out) - 1 && s[i]; ++i) out[i] = s[i];
        out[i] = '\0';
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        out[0] = '\0';
    }
}

} // namespace jr
