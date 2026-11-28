#include "client_props.h"
#include "bsp_world.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <cmath>
#include <cstring>

namespace jr {
namespace {

// Verified client.dll offsets (IDA client.dll image base 0x10000000):
// - off_102B8E98: pointer to CClientEntityList CEntInfo array (stride 12: +4 C_BaseEntity*, +8 serial)
// - C_BaseEntity + 0x008: IClientNetworkable*, vtable slot 2 = GetClientClass(), +0x08 = m_pNetworkName
// - C_BaseEntity + 0x04C: int32_t m_nRenderFX (23 = kRenderFxRagdoll)
// - C_BaseEntity + 0x150: float m_vecViewOffset[2] (DT_LocalPlayerExclusive)
// - C_BaseEntity + 0x190: CCollisionProperty m_Collision:
//     +0x04 (ent+0x194): float m_vecMins[3]
//     +0x10 (ent+0x1A0): float m_vecMaxs[3]
//     +0x3C (ent+0x1CC): C_BaseEntity* m_pOuter (must equal ent)
//     +0x40 (ent+0x1D0): int32_t m_nSolidType (0=NONE, 1=BSP, 2=BBOX, 3=OBB, 6=VPHYSICS)
//     +0x44 (ent+0x1D4): uint16_t m_usSolidFlags (0x04=NOT_SOLID, 0x08=TRIGGER)
// - C_BaseEntity + 0x208: uint32_t m_hMoveParent (0xFFFFFFFF when unparented)
// - C_BaseEntity + 0x23C: float m_vecAbsOrigin[3] (lazily updated on draw; stale on local player in first person!)
// - C_BaseEntity + 0x248: float m_angRotation[3] (render angles: pitch, yaw, roll)
// - C_BaseEntity + 0x254: float m_vecOrigin[3] (local origin; updated every frame by CPrediction::FinishMove -> SetLocalOrigin)
// - C_BaseAnimating + 0x6B0: IRagdoll* m_pRagdoll (non-null when IsRagdoll() is true)
constexpr std::uint32_t kRvaClientListPtr = 0x2B8E98u;
constexpr std::size_t   kEntInfoStride    = 12u;
constexpr int           kMaxScanEntities  = 2048;

constexpr std::size_t kOffNetworkable   = 0x008u;
constexpr std::size_t kOffRenderFX      = 0x04Cu;
constexpr std::size_t kOffViewOffsetZ   = 0x150u;
constexpr std::size_t kOffAimEnt        = 0x188u; // C_BaseEntity::m_hAimEnt (IDA client.dll 0x100921D0: *(this + 98))
constexpr std::size_t kOffMins          = 0x194u;
constexpr std::size_t kOffMaxs          = 0x1A0u;
constexpr std::size_t kOffCollisionOuter= 0x1CCu;
constexpr std::size_t kOffSolidType     = 0x1D0u;
constexpr std::size_t kOffSolidFlags    = 0x1D4u;
constexpr std::size_t kOffMoveParent    = 0x208u;
constexpr std::size_t kOffOrigin        = 0x23Cu;
constexpr std::size_t kOffAngles        = 0x248u;
constexpr std::size_t kOffLocalOrigin   = 0x254u;
constexpr std::size_t kOffRagdollPtr    = 0x6B0u;

constexpr int           kRenderFxRagdoll = 23;
constexpr int           kRenderFxBurn    = 27; // burning vampire corpse and its dynamic_prop skeleton (vampire.dll 0x10090580)

constexpr std::uint16_t kFSolidNotSolid = 0x0004u;
constexpr std::uint16_t kFSolidTrigger  = 0x0008u;

using GetClientClassFn = const void*(__thiscall*)(const void* networkable);

// v0.8.1 (IDA client.dll):
// - C_BaseAnimating +0x63C m_nSequence, +0x648 m_flCycle
// - 0x10096830 __thiscall(entity, sequence) -> mstudioseqdesc_t* (+0 label offset, +4 activity name offset, both from it)
// - C_BaseAnimatingOverlay: StandardBlendingRules 0x100979B0 (C_BaseCombatCharacter's 0x1009A010, which NPCs use, calls
//   it) in vtable slot 130; three flinch layers of 32 bytes from +0xB20: +0 sequence, +8 fade in, +12 fade out, +24 start
//   time (-1: off), set by OnDataChanged 0x100978E0
constexpr std::size_t   kOffSequence       = 0x63Cu;
constexpr std::size_t   kOffCycle          = 0x648u;
constexpr std::uint32_t kRvaSeqDesc        = 0x96830u;
constexpr std::uint32_t kRvaOverlayData    = 0x978E0u;
constexpr std::uint32_t kRvaOverlayBlend   = 0x979B0u;
constexpr std::uint32_t kRvaCharacterBlend = 0x9A010u;
constexpr std::size_t   kBlendVtableSlot   = 130u;
constexpr std::size_t   kOffFlinchLayers   = 0xB20u;
constexpr std::size_t   kFlinchStride      = 32u;
constexpr unsigned char kSeqDescCode[] = {0x53, 0x8B, 0x5C, 0x24, 0x08, 0x55, 0x56, 0x57, 0x8B, 0xE9, 0x83, 0xCF, 0xFF, 0x57, 0x8B, 0xCD};
constexpr unsigned char kOverlayDataCode[] = {0x56, 0x57, 0x8B, 0x7C, 0x24, 0x0C, 0x8B, 0xF1, 0x57, 0xE8, 0xA2, 0xCF,
                                              0xFF, 0xFF, 0x85, 0xFF, 0x75, 0x23, 0x8D, 0x86, 0x34, 0x0B, 0x00, 0x00};

using SeqDescFn = const unsigned char*(__fastcall*)(const void* self, void* edx, int sequence);

bool client_code_matches(const unsigned char* at, const unsigned char* expected, std::size_t n) {
    __try { return std::memcmp(at, expected, n) == 0; }
    __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

const unsigned char* client_module() { return reinterpret_cast<const unsigned char*>(GetModuleHandleA("client.dll")); }

bool read_anim_state_seh(const unsigned char* ent, LiveAnimState& out) {
    __try {
        if (*reinterpret_cast<const unsigned char* const*>(ent + kOffCollisionOuter) != ent) return false;
        out.sequence = *reinterpret_cast<const int*>(ent + kOffSequence);
        out.cycle = *reinterpret_cast<const float*>(ent + kOffCycle);
        std::memcpy(out.origin, ent + kOffOrigin, sizeof(out.origin));
        out.yaw = *reinterpret_cast<const float*>(ent + kOffAngles + sizeof(float));
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

// Copies a short printable string; false if it is unreadable or not one.
bool copy_label(const unsigned char* at, char* out, std::size_t size) {
    __try {
        for (std::size_t i = 0; i + 1 < size; ++i) {
            const unsigned char c = at[i];
            out[i] = static_cast<char>(c);
            if (c == 0) return true;
            if (c < 0x20 || c > 0x7E) return false;
        }
        out[size - 1] = 0;
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

bool read_sequence_seh(const unsigned char* base, const unsigned char* ent, int sequence, char* label, char* activity, std::size_t size) {
    __try {
        if (*reinterpret_cast<const unsigned char* const*>(ent + kOffCollisionOuter) != ent) return false;
        const auto fn = reinterpret_cast<SeqDescFn>(const_cast<unsigned char*>(base + kRvaSeqDesc));
        const unsigned char* desc = fn(ent, nullptr, sequence);
        if (!desc) return false;
        const int label_off = *reinterpret_cast<const int*>(desc);
        const int activity_off = *reinterpret_cast<const int*>(desc + 4);
        label[0] = activity[0] = 0;
        if (!copy_label(desc + label_off, label, size)) return false;
        if (activity_off != 0 && !copy_label(desc + activity_off, activity, size)) activity[0] = 0;
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

bool cancel_flinch_seh(const unsigned char* base, unsigned char* ent) {
    __try {
        if (*reinterpret_cast<const unsigned char* const*>(ent + kOffCollisionOuter) != ent) return false;
        // Only C_BaseAnimatingOverlay has these fields: anything else keeps its memory untouched.
        const auto* vtable = *reinterpret_cast<const std::uintptr_t* const*>(ent);
        if (!vtable) return false;
        const std::uintptr_t blend = vtable[kBlendVtableSlot];
        if (blend != reinterpret_cast<std::uintptr_t>(base + kRvaOverlayBlend) &&
            blend != reinterpret_cast<std::uintptr_t>(base + kRvaCharacterBlend)) {
            return false;
        }
        for (std::size_t i = 0; i < 3; ++i) {
            unsigned char* layer = ent + kOffFlinchLayers + i * kFlinchStride;
            const int sequence = *reinterpret_cast<const int*>(layer);
            const float fade_in = *reinterpret_cast<const float*>(layer + 8);
            const float fade_out = *reinterpret_cast<const float*>(layer + 12);
            float* start = reinterpret_cast<float*>(layer + 24);
            if (sequence < -1 || sequence > 4096) continue;
            if (!(fade_in >= 0.0f && fade_in <= 5.0f) || !(fade_out >= 0.0f && fade_out <= 5.0f)) continue;
            if (!(*start >= 0.0f && *start < 1.0e7f)) continue;
            *start = -1.0f;
        }
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

struct RawPropCandidate {
    std::int32_t entity_index;
    float origin[3];
    float angles[3];
    float mins[3];
    float maxs[3];
    char class_name[64];
    int solid_type;
};

bool is_door_class(const char* cls) {
    if (!cls || !*cls) return false;
    return std::strstr(cls, "Door") != nullptr || std::strstr(cls, "door") != nullptr;
}

int scan_entities_seh(
    const unsigned char* client_base,
    const float (*focus_points)[3],
    int focus_count,
    float radius_sq,
    RawPropCandidate* out_buf,
    int max_out)
{
    int count = 0;
    __try {
        const auto* ent_list = *reinterpret_cast<const unsigned char* const*>(client_base + kRvaClientListPtr);
        if (!ent_list) return 0;

        for (int idx = 2; idx < kMaxScanEntities && count < max_out; ++idx) {
            const auto* ent = *reinterpret_cast<const unsigned char* const*>(
                ent_list + static_cast<std::size_t>(idx) * kEntInfoStride + 4);
            if (!ent) continue;

            // Verify CCollisionProperty::m_pOuter == ent.
            const auto* outer = *reinterpret_cast<const unsigned char* const*>(ent + kOffCollisionOuter);
            if (outer != ent) continue;

            // Never turn a client ragdoll or a burning vampire body / skeleton into a solid kinematic box.
            const int render_fx = *reinterpret_cast<const int*>(ent + kOffRenderFX);
            if (render_fx == kRenderFxRagdoll || render_fx == kRenderFxBurn) continue;

            const int solid_type = *reinterpret_cast<const int*>(ent + kOffSolidType);
            if (solid_type <= 0 || solid_type > 6) continue;
            const std::uint16_t solid_flags = *reinterpret_cast<const std::uint16_t*>(ent + kOffSolidFlags);
            if ((solid_flags & (kFSolidNotSolid | kFSolidTrigger)) != 0) continue;

            float org[3];
            std::memcpy(org, ent + kOffOrigin, sizeof(org));
            if (!std::isfinite(org[0]) || !std::isfinite(org[1]) || !std::isfinite(org[2])) continue;

            // Distance filter against all active focus points.
            bool near_any = false;
            for (int f = 0; f < focus_count; ++f) {
                const float dx = org[0] - focus_points[f][0];
                const float dy = org[1] - focus_points[f][1];
                const float dz = org[2] - focus_points[f][2];
                if (dx * dx + dy * dy + dz * dz <= radius_sq) {
                    near_any = true;
                    break;
                }
            }
            if (!near_any) continue;

            float mins[3], maxs[3], ang[3];
            std::memcpy(mins, ent + kOffMins, sizeof(mins));
            std::memcpy(maxs, ent + kOffMaxs, sizeof(maxs));
            std::memcpy(ang, ent + kOffAngles, sizeof(ang));
            if (!std::isfinite(mins[0]) || !std::isfinite(maxs[0]) || !std::isfinite(ang[0])) continue;

            const float sx = maxs[0] - mins[0];
            const float sy = maxs[1] - mins[1];
            const float sz = maxs[2] - mins[2];
            // Skip degenerate, tiny (< 4 in), or giant (> 600 in) volumes.
            if (sx < 2.0f || sy < 2.0f || sz < 2.0f) continue;
            if (sx > 600.0f || sy > 600.0f || sz > 600.0f) continue;
            if (sx < 6.0f && sy < 6.0f && sz < 6.0f) continue;

            // Read ClientClass::m_pNetworkName via IClientNetworkable (+8) vtable slot 2.
            char cname[64] = {};
            const void* net = ent + kOffNetworkable;
            const auto* net_vt = *reinterpret_cast<const void* const* const*>(net);
            if (net_vt && net_vt[2]) {
                const auto get_cc = reinterpret_cast<GetClientClassFn>(net_vt[2]);
                const void* cc = get_cc(net);
                if (cc) {
                    const char* nm = *reinterpret_cast<const char* const*>(static_cast<const unsigned char*>(cc) + 8);
                    if (nm) {
                        std::size_t len = 0;
                        while (len + 1 < sizeof(cname) && nm[len]) { cname[len] = nm[len]; ++len; }
                        cname[len] = '\0';
                    }
                }
            }

            RawPropCandidate& c = out_buf[count++];
            c.entity_index = idx;
            std::memcpy(c.origin, org, sizeof(org));
            std::memcpy(c.angles, ang, sizeof(ang));
            std::memcpy(c.mins, mins, sizeof(mins));
            std::memcpy(c.maxs, maxs, sizeof(maxs));
            std::memcpy(c.class_name, cname, sizeof(cname));
            c.solid_type = solid_type;
        }
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return count;
    }
    return count;
}

bool read_player_seh(const unsigned char* client_base, float origin[3], float mins[3], float maxs[3], float* out_view_z) {
    __try {
        const auto* ent_list = *reinterpret_cast<const unsigned char* const*>(client_base + kRvaClientListPtr);
        if (!ent_list) return false;
        const auto* ent = *reinterpret_cast<const unsigned char* const*>(ent_list + 1u * kEntInfoStride + 4);
        if (!ent) return false;
        const auto* outer = *reinterpret_cast<const unsigned char* const*>(ent + kOffCollisionOuter);
        if (outer != ent) return false;
        // CPrediction::FinishMove -> SetLocalOrigin writes +0x254 (m_vecOrigin) every frame and marks +0x23C (m_vecAbsOrigin)
        // dirty; in first person the player is never drawn so +0x23C stays frozen stale. When unparented, +0x254 IS world origin.
        const std::uint32_t parent = *reinterpret_cast<const std::uint32_t*>(ent + kOffMoveParent);
        const std::size_t origin_off = (parent == 0xFFFFFFFFu) ? kOffLocalOrigin : kOffOrigin;
        std::memcpy(origin, ent + origin_off, 3 * sizeof(float));
        std::memcpy(mins, ent + kOffMins, 3 * sizeof(float));
        std::memcpy(maxs, ent + kOffMaxs, 3 * sizeof(float));
        if (out_view_z) {
            *out_view_z = *reinterpret_cast<const float*>(ent + kOffViewOffsetZ);
        }
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

bool is_client_ragdoll_seh(const unsigned char* ent) {
    __try {
        const auto* outer = *reinterpret_cast<const unsigned char* const*>(ent + kOffCollisionOuter);
        if (outer != ent) return false;
        const int render_fx = *reinterpret_cast<const int*>(ent + kOffRenderFX);
        if (render_fx != kRenderFxRagdoll) return false;
        const void* ragdoll = *reinterpret_cast<const void* const*>(ent + kOffRagdollPtr);
        return ragdoll != nullptr;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

bool read_follow_target_seh(const unsigned char* ent, std::int32_t& out_index, std::uint32_t& out_handle) {
    __try {
        const auto* outer = *reinterpret_cast<const unsigned char* const*>(ent + kOffCollisionOuter);
        if (outer != ent) return false;
        const std::uint32_t h = *reinterpret_cast<const std::uint32_t*>(ent + kOffAimEnt);
        if (h == 0xFFFFFFFFu) return false;
        const std::int32_t idx = static_cast<std::int32_t>(h & 0x1FFFu);
        if (idx <= 1 || idx >= 8192) return false;
        out_index = idx;
        out_handle = h;
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

} // namespace

bool read_local_player(float origin[3], float mins[3], float maxs[3], float* out_view_z) {
    HMODULE client = GetModuleHandleW(L"client.dll");
    if (!client || !origin || !mins || !maxs) return false;
    float vz = 0.0f;
    if (!read_player_seh(reinterpret_cast<const unsigned char*>(client), origin, mins, maxs, out_view_z ? &vz : nullptr)) {
        return false;
    }
    for (int k = 0; k < 3; ++k) {
        if (!std::isfinite(origin[k]) || !std::isfinite(mins[k]) || !std::isfinite(maxs[k])) return false;
        if (std::fabs(origin[k]) > 65536.0f) return false;
    }
    if (out_view_z) {
        *out_view_z = (std::isfinite(vz) && vz >= 12.0f && vz <= 84.0f) ? vz : 0.0f;
    }
    return true;
}

bool is_client_ragdoll(const void* client_entity) {
    if (reinterpret_cast<std::uintptr_t>(client_entity) < 0x10000u) return false;
    return is_client_ragdoll_seh(static_cast<const unsigned char*>(client_entity));
}

bool read_follow_target(const void* client_entity, std::int32_t& out_index, std::uint32_t& out_handle) {
    out_index = -1;
    out_handle = 0xFFFFFFFFu;
    if (reinterpret_cast<std::uintptr_t>(client_entity) < 0x10000u) return false;
    return read_follow_target_seh(static_cast<const unsigned char*>(client_entity), out_index, out_handle);
}

// Characters, players, weapons, effects, triggers and the world never become boxes. VTMB's NPCs are networked as
// CAI_BaseNPCTroika (verified: client.dll ClientClass names; there is no "CNPC..." class), so v0.6.0 turned every live
// NPC near a corpse into an invisible 72-inch kinematic box that shoved bodies around and stopped shots.
bool is_excluded_prop_class(const char* cls) {
    if (!cls || !*cls) return false;
    static const char* const kPrefixes[] = {
        "CAI_", "CNPC", "CBaseCombatCharacter", "CBaseCombatWeapon", "CVampire", "CPlayer", "CBasePlayer", "CHL2_Player",
        "CBaseViewModel", "CWeapon", "CWorld", "CTrigger", "CEnv", "CInfo", "C_TE", "CTE", "CParticle", "CSprite", "CBeam",
        "CLight", "CDynamicLight", "CCorpse", "CRagdollProp", "CBatSwarm", "CDisciplineProjectile", "CBaseGrenade",
        "CFireSmoke", "CEntityFlame", "CSmokeStack", "CSteamJet", "CRopeKeyframe", "CFunc_Dust", "CFuncParticle",
        "CFuncAreaPortalWindow", "CFuncMonitor", "CPointCamera", "CPlayerResource", "CBaseTempEntity",
    };
    for (const char* p : kPrefixes) {
        if (_strnicmp(cls, p, std::strlen(p)) == 0) return true;
    }
    return false;
}

bool matches_static_brush(const char* cls, const float origin[3], const float angles[3], const float mins[3],
                          const float maxs[3], const std::vector<StaticBrushBox>& boxes) {
    if (cls && _stricmp(cls, "CFunc_LOD") == 0) return true; // func_lod never moves: its brushes are in the mesh
    if (std::fabs(angles[0]) > 0.5f || std::fabs(angles[1]) > 0.5f || std::fabs(angles[2]) > 0.5f) return false;
    for (const auto& b : boxes) {
        bool same = true;
        for (int k = 0; k < 3 && same; ++k) {
            same = std::fabs(origin[k] + mins[k] - b.mins[k]) < 2.0f && std::fabs(origin[k] + maxs[k] - b.maxs[k]) < 2.0f;
        }
        if (same) return true;
    }
    return false;
}

void scan_nearby_solid_props(
    const float (*focus_points)[3],
    int focus_count,
    float radius_source_units,
    const std::unordered_set<std::int32_t>& exclude_entity_indices,
    std::vector<KinematicPropDesc>& out,
    const std::vector<StaticBrushBox>* static_brushes)
{
    out.clear();
    if (!focus_points || focus_count <= 0 || radius_source_units <= 0.0f) return;

    HMODULE client = GetModuleHandleW(L"client.dll");
    if (!client) return;

    constexpr int kMaxCandidates = 128;
    RawPropCandidate cands[kMaxCandidates];
    const int n = scan_entities_seh(
        reinterpret_cast<const unsigned char*>(client),
        focus_points, focus_count,
        radius_source_units * radius_source_units,
        cands, kMaxCandidates);

    out.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const auto& c = cands[i];
        if (exclude_entity_indices.count(c.entity_index)) continue;
        if (is_excluded_prop_class(c.class_name)) continue;
        if (c.solid_type == 1 && static_brushes && !static_brushes->empty() &&
            matches_static_brush(c.class_name, c.origin, c.angles, c.mins, c.maxs, *static_brushes)) {
            continue;
        }

        KinematicPropDesc d;
        d.entity_index = c.entity_index;
        std::memcpy(d.origin, c.origin, sizeof(d.origin));
        std::memcpy(d.angles, c.angles, sizeof(d.angles));
        std::memcpy(d.mins, c.mins, sizeof(d.mins));
        std::memcpy(d.maxs, c.maxs, sizeof(d.maxs));
        d.is_door = is_door_class(c.class_name);
        out.push_back(d);
    }
}

bool read_client_anim_state(const void* client_entity, LiveAnimState& out) {
    if (!client_entity || reinterpret_cast<std::uintptr_t>(client_entity) < 0x10000u) return false;
    LiveAnimState st;
    if (!read_anim_state_seh(static_cast<const unsigned char*>(client_entity), st)) return false;
    if (st.sequence < 0 || st.sequence > 4096 || !std::isfinite(st.cycle) || !std::isfinite(st.yaw)) return false;
    for (float v : st.origin) {
        if (!std::isfinite(v) || std::fabs(v) > 65536.0f) return false;
    }
    out = st;
    return true;
}

bool read_client_sequence_info(const void* client_entity, int sequence, LiveSequenceInfo& out) {
    const unsigned char* base = client_module();
    if (!base || !client_entity || sequence < 0 || sequence > 4096) return false;
    static const bool ok = client_code_matches(base + kRvaSeqDesc, kSeqDescCode, sizeof(kSeqDescCode));
    if (!ok) return false;
    char label[96], activity[96];
    if (!read_sequence_seh(base, static_cast<const unsigned char*>(client_entity), sequence, label, activity, sizeof(label))) return false;
    out.name = label;
    out.activity = activity;
    return true;
}

bool cancel_client_game_flinch(void* client_entity) {
    const unsigned char* base = client_module();
    if (!base || !client_entity || reinterpret_cast<std::uintptr_t>(client_entity) < 0x10000u) return false;
    // Another mod may hook the blending function itself; OnDataChanged vouches for the layout.
    static const bool ok = client_code_matches(base + kRvaOverlayData, kOverlayDataCode, sizeof(kOverlayDataCode));
    return ok && cancel_flinch_seh(base, static_cast<unsigned char*>(client_entity));
}

} // namespace jr
