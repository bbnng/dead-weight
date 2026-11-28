#pragma once

#include <cstdint>

namespace jr {

// v0.7.0: the game's own stumble for a bumped NPC (world / single process only, where vampire.dll runs the AI).
//
// Verified in vampire.dll (image base 0x10000000, the build BLSE 0.7.2 supports):
// - CAI_BaseNPC::StartKnockback(attacker, activity) at 0x102A01B0 (prologue 56 57 8B F1 E8 B2 33 D7), reached through
//   the jump stub 0x1000FDA8 that sits in vtable slot 320 of CAI_BaseNPCTroika (and CNPCMaker, CPayphone). It returns 0
//   when the NPC may not be knocked back now (sub_1001356B / sub_1000B005: a conversation, a scripted scene, dead) or its
//   model has no sequence for the activity; otherwise it stores the activity and starts schedule 332
//   (SCHED_TROIKA_KNOCKBACK: STOP_MOVING, the KNOCKBACK face, TASK_MELEE_KNOCKBACK) for a standing stumble, or 333
//   (flying) for ACT_KNOCKBACK_FLYING_*. No damage, no enemy, no squad alert: the NPC's AI picks its next schedule after.
//   BLSE's push_entity uses the same function for its flying knockbacks.
// - The entity list: the pointer at 0x10566458; entry i at list + 4 + 12 * i: the entity, then its serial (handle >> 13).
// - CBaseEntity +0x410: its angles (pitch, yaw, roll).
class GameKnockback {
public:
    // Checks the code above in the loaded vampire.dll. False (and every call refused) on any other build.
    bool init();
    bool ready() const { return stub_ != nullptr; }
    void reset() { stub_ = nullptr; list_global_ = nullptr; }

    void* entity(std::uint32_t handle) const;
    bool can_knock_back(void* npc) const;
    // Starts the game's knockback with `activity` (an ACT_KNOCKBACK_* number). started: what the game answered.
    bool start(void* npc, int activity, bool& started) const;
    bool yaw(void* npc, float& out) const;
    // CBaseEntity +0x11C: m_iClassname (a string_t, as BLSE reads it). "" if unreadable.
    void classname(void* e, char (&out)[64]) const;

private:
    const unsigned char* stub_ = nullptr;
    const std::uintptr_t* list_global_ = nullptr;
};

} // namespace jr
