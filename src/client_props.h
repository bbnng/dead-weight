#pragma once

#include "live_anim.h"

#include <cstdint>
#include <unordered_set>
#include <vector>

namespace jr {

struct StaticBrushBox; // bsp_world.h

struct KinematicPropDesc {
    std::int32_t entity_index = -1;
    float origin[3] = {};
    float angles[3] = {}; // Source pitch, yaw, roll (degrees)
    float mins[3] = {};   // local OBB mins (Source inches)
    float maxs[3] = {};   // local OBB maxs (Source inches)
    bool is_door = false;
};

// Scans client.dll's CClientEntityList (SEH-guarded) for solid doors and props
// within `radius_source_units` of any focus point (e.g. active ragdoll or test box).
// Skips entities in `exclude_entity_indices` (e.g. active ragdolls), characters, and static brush entities whose exact
// brushes are already in the world mesh (`static_brushes`, matched by their world box).
void scan_nearby_solid_props(
    const float (*focus_points)[3],
    int focus_count,
    float radius_source_units,
    const std::unordered_set<std::int32_t>& exclude_entity_indices,
    std::vector<KinematicPropDesc>& out,
    const std::vector<StaticBrushBox>* static_brushes = nullptr);

// Client network class names that never become kinematic boxes (offline-testable).
bool is_excluded_prop_class(const char* client_class);
// A client brush entity (SOLID_BSP) that is one of the static brush entities built into the world mesh.
bool matches_static_brush(const char* client_class, const float origin[3], const float angles[3], const float mins[3],
                          const float maxs[3], const std::vector<StaticBrushBox>& static_brushes);

// The local player in client.dll's entity list (index 1; screen / single process): its live predicted origin (the feet),
// its collision box (maxs[2] is the standing or crouched height), and optionally its eye height offset (m_vecViewOffset[2]).
// SEH-guarded; false when there is no player or the values are not sane.
bool read_local_player(float origin[3], float mins[3], float maxs[3], float* out_view_z = nullptr);

// True when a client.dll C_BaseAnimating* has been converted into a VTMB client ragdoll (m_nRenderFX == 23 && m_pRagdoll != 0).
// SEH-guarded; returns false on null/sentinel pointers or non-ragdoll entities.
bool is_client_ragdoll(const void* client_entity);

// Reads the followed entity (m_hAimEnt, +0x188) from a MOVETYPE_FOLLOW C_BaseEntity* (e.g. a burning vampire's skeleton).
// SEH-guarded; returns false on null/sentinel pointers, invalid outer, or when no entity is followed.
bool read_follow_target(const void* client_entity, std::int32_t& out_index, std::uint32_t& out_handle);

// v0.8.1, for the living-character layer (live_anim.h). All SEH-guarded; those that call or write check the game's code first.
// A client C_BaseAnimating's animation: m_nSequence, m_flCycle, and where it is drawn.
bool read_client_anim_state(const void* client_entity, LiveAnimState& out);
// The name and activity of one of its sequences (included animation models too).
bool read_client_sequence_info(const void* client_entity, int sequence, LiveSequenceInfo& out);
// Switches off the game's own flinch layers on an NPC (C_BaseAnimatingOverlay and its subclasses only): a linear 0.1 s in
// / 0.3 s out blend towards one frozen pose. Their weight is 0 in the frame they start, so it is never seen.
bool cancel_client_game_flinch(void* client_entity);

} // namespace jr
