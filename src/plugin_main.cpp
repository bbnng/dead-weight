#include "blse_api.h"
#include "client_props.h"
#include "config_util.h"
#include "corpse_cleanup.h"
#include "debug_draw.h"
#include "game_knockback.h"
#include "npc_bump.h"
#include "physics_world.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

BLSE_PLUGIN_INFO(
    "jolt_ragdolls",
    "0.8.6",
    "bigbannng",
    "Dead Weight - Jolt Physics NPC ragdolls, active death collapse, airborne reactions, knockback get-ups, hit physics, body dragging, smart corpse persistence, and NPC bumping",
    "0.7.2",
    NULL);

namespace {

constexpr char kModName[] = "jolt_ragdolls";
constexpr char kTopicKill[] = "jolt_ragdolls.kill";
constexpr char kTopicRemove[] = "jolt_ragdolls.remove";
constexpr char kTopicKnockbackStart[] = "jolt_ragdolls.kb_start";
constexpr char kTopicKnockbackDown[] = "jolt_ragdolls.kb_down";
constexpr char kTopicKnockbackEnd[] = "jolt_ragdolls.kb_end";
constexpr char kTopicHitFlinch[] = "jolt_ragdolls.hit_flinch";
constexpr char kTopicPlayerAttack[] = "jolt_ragdolls.player_attack";
constexpr char kTopicBlast[] = "jolt_ragdolls.blast";
constexpr char kTopicCorpseHit[] = "jolt_ragdolls.corpse_hit";
constexpr char kTopicBump[] = "jolt_ragdolls.bump";
constexpr char kTopicCorpsePos[] = "jolt_ragdolls.corpse_pos";
constexpr char kSaveKeyCleanup[] = "jolt_ragdolls.cleanup";
constexpr char kVersion[] = "0.8.6";

// World -> screen: the player swung or fired (BLSE_MSG_ATTACK only exists where the world is).
struct PlayerAttackMsg {
    std::uint8_t ranged = 0;   // 0 melee, 1 ranged
    std::uint8_t potence = 0;  // the player's active Potence level
    std::uint16_t shots = 1;
    char weapon[48] = {};      // weapon classname (ranged)
};
// World -> screen: an explosion (the game's blast damage position).
struct BlastMsg {
    float center[3] = {};
    float mult = 1.0f;
};
// World -> screen (v0.7.0): the player ran into a live NPC: its body gives way (live_anim.h) and a soft thud plays.
struct BumpMsg {
    std::int32_t entity_index = -1;
    std::uint32_t entity_handle = 0xFFFFFFFFu;
    float hit_pos[3] = {};
    float push[3] = {};
    float impulse = 0.0f;
    std::uint8_t reaction = 0; // jr::BumpReaction
    std::uint8_t pad_[3] = {};
};
// Screen -> world (v0.8.6): dragged corpse's current pelvis position (keeps server PVS and cleanup vicinity accurate).
struct CorpsePosMsg {
    std::int32_t entity_index = -1;
    std::uint32_t entity_handle = 0xFFFFFFFFu;
    float pos[3] = {};
    std::uint8_t dragging = 0;
    std::uint8_t pad_[3] = {};
};

// Verified client.dll RVAs for C_BaseAnimating (shared by 233 animated classes including all NPCs).
constexpr std::uint32_t kRvaCheckRagdollBounds        = 0x92810u; // C_BaseAnimating::CheckRagdollBounds (vtable slot 126, +504)
constexpr std::uint32_t kRvaGetRenderBounds           = 0x94350u;
constexpr std::uint32_t kRvaGetRenderBoundsWorldspace = 0x947B0u;
constexpr std::size_t   kRenderableOriginOffset       = 0x238u; // IClientRenderable slot 1 (0x9f350): lea eax, [ecx+0x238]

// Verified vampire.dll RVAs (image base 0x10000000):
// - CBaseAnimating::BecomeRagdollOnClient: catches kills that bypass TakeDamage (stealth kill, feeding drain, scripts).
// - CBaseEntity::SUB_Vanish (only caller: CBaseCombatCharacter::CreateCorpse) & SUB_FadeOut: smart corpse persistence.
// - gpGlobals (curtime at +0x0C) & CBaseEntity::m_flNextThink (+0x17C).
constexpr std::uint32_t kRvaBecomeRagdollOnClient     = 0x90180u;
constexpr std::uint32_t kRvaSubVanish                 = 0x2696F0u;
constexpr std::uint32_t kRvaSubFadeOut                = 0x269960u;
constexpr std::uint32_t kRvaGpGlobals                 = 0x70B228u;
constexpr std::size_t   kEntityNextThinkOffset        = 0x17Cu;

// Source/VTMB damage type bits.
constexpr std::uint32_t kDmgBullet   = 1u << 1;
constexpr std::uint32_t kDmgSlash    = 1u << 2;
constexpr std::uint32_t kDmgBlast    = 1u << 6;
constexpr std::uint32_t kDmgClub     = 1u << 7;
constexpr std::uint32_t kDmgBuckshot = 1u << 29;
// Damage that ticks without striking anything: burning, drowning, paralysis, gas, poison, radiation, acid, slow burn.
constexpr std::uint32_t kDmgNoImpact = (1u << 3) | (1u << 14) | (1u << 15) | (1u << 16) | (1u << 17) | (1u << 18) |
                                       (1u << 19) | (1u << 20) | (1u << 21);

struct ImpulseConfig {
    float bullet_mult = 1.0f;
    float shotgun_mult = 1.65f;
    float melee_mult = 1.15f;
    float blast_mult = 2.0f;
    float potence_per_level = 0.45f;
};

const BLSE_HostAPI* g_host = nullptr;
int g_split_role = BLSE_SPLIT_NONE;
bool g_enabled = true;
bool g_bounds_enabled = true;
int g_debug_level = 0;
bool g_draw_registered = false;
bool g_level_active = false;
ImpulseConfig g_impulse_cfg;

jr::PhysicsWorld g_physics;
std::vector<jr::DebugLine> g_debug_lines;

// Render bounds & ragdoll frustum-cull hook state (Screen/Single process).
using RenderBoundsFn = void(__thiscall*)(void* renderable, float* mins, float* maxs);
using CheckRagdollBoundsFn = int(__thiscall*)(void* entity);
RenderBoundsFn g_orig_get_render_bounds = nullptr;
RenderBoundsFn g_orig_get_render_bounds_worldspace = nullptr;
CheckRagdollBoundsFn g_orig_check_ragdoll_bounds = nullptr;
bool g_hooked_bounds = false;
bool g_hooked_world_bounds = false;
bool g_hooked_check_ragdoll_bounds = false;
HMODULE g_hooked_client_mod = nullptr;

// Server-side ragdoll & corpse cleanup hook state (World/Single process).
using BecomeRagdollOnClientFn = char(__thiscall*)(void* entity, const float* force, int bone, char a4);
using SubThinkFn = void(__thiscall*)(void* entity);
BecomeRagdollOnClientFn g_orig_become_ragdoll = nullptr;
SubThinkFn g_orig_sub_vanish = nullptr;
SubThinkFn g_orig_sub_fadeout = nullptr;
bool g_hooked_become_ragdoll = false;
bool g_hooked_sub_vanish = false;
bool g_hooked_sub_fadeout = false;
HMODULE g_hooked_vampire_mod = nullptr;

// v0.8.6: Smart corpse cleanup persistence (World/Single process).
jr::CorpseCleanupConfig g_cleanup_cfg;
jr::CorpseCleanupTracker g_cleanup;
std::string g_current_map_name;
std::unordered_map<std::uint32_t, std::array<float, 3>> g_last_synced_corpse_pos;

// v0.8.6: Hold-E corpse dragging state (Screen/Single process).
std::string g_drag_key = "+use";
float g_drag_hold_accum = 0.0f;
bool g_drag_attempt_locked = false;
double g_drag_last_sync_time = -1.0;
std::int32_t g_drag_entity_index = -1;
std::uint32_t g_drag_entity_handle = BLSE_NO_ENTITY;
float g_drag_last_pelvis[3] = {};
bool g_drag_have_pelvis = false;
float g_player_feet[3] = {};
bool g_have_player_feet = false;

// Active Potence discipline level & live knockback/flinch throttling per entity index (World/Single process).
std::unordered_map<std::int32_t, std::int32_t> g_potence_level;
// Knockbacks the game is playing right now (World/Single process), by entity index.
struct KnockbackState {
    std::uint32_t handle = BLSE_NO_ENTITY;
    jr::KnockbackKind kind = jr::KnockbackKind::Flight;
    bool down = false;         // the animation that contains the get-up plays
    int sequence = -1;         // that animation
    double start_time = 0.0;   // game time the knockback began
    double down_start = 0.0;   // game time it started
    float down_duration = 0.0f;
    double probe_time = -1.0;  // first sample of its cycle (measures the real length)
    float probe_cycle = 0.0f;
    bool measured = false;
};
std::unordered_map<std::int32_t, KnockbackState> g_knockbacks;
struct PendingStagger {
    jr::KillEvent ev;
    const char* sequence = "";
};
std::vector<PendingStagger> g_pending_staggers;
int g_stagger_knockdowns = 0; // 0 off, 1 heavy staggers, 2 every stagger
std::unordered_map<std::int32_t, double> g_last_flinch_time;
float g_flinch_min_damage = 1.0f;

// v0.6.0 corpse interaction. World/Single: dead NPCs (their hits are corpse hits) and the last explosion (one per blast).
std::unordered_set<std::uint32_t> g_dead_handles;
float g_last_blast_pos[3] = {};
double g_last_blast_time = -1.0;
// Screen/Single: events waiting for the next game frame (never handled inside the game's own think or damage code).
std::vector<PlayerAttackMsg> g_pending_attacks;
std::vector<BlastMsg> g_pending_blasts;
std::vector<jr::KillEvent> g_pending_corpse_hits;
float g_player_eye[3] = {};
bool g_have_player_eye = false;
// Impact sounds (screen/single: where client.dll and the sound output are).
// Verified in pack000.vpk (MS-ADPCM, mono, 22 kHz, about 1 s). Soft = the three quieter ones (attack RMS 1955 / 3834 /
// 5846), hard = the three loud ones (6806-8948). The game's own body-drop sounds (sounds.txt AI_BaseNPC.BodyDrop_*,
// "Bounce.Flesh") name files that are not in the game.
std::vector<std::string> default_soft_sounds() {
    return {"surfaces/flesh/impact4.wav", "surfaces/flesh/impact5.wav", "surfaces/flesh/bodyfall1.wav"};
}
std::vector<std::string> default_hard_sounds() {
    return {"surfaces/flesh/impact1.wav", "surfaces/flesh/impact2.wav", "surfaces/flesh/impact3.wav"};
}
std::vector<std::string> g_soft_sounds = default_soft_sounds();
std::vector<std::string> g_hard_sounds = default_hard_sounds();
float g_sound_attenuation = 0.8f;
std::vector<jr::ImpactSound> g_sound_scratch;
unsigned g_sounds_played = 0;
unsigned g_corpse_hits = 0;
unsigned g_attacks_seen = 0; // player attacks that reached the corpse code (screen / single)

// v0.7.0 sprint-bumping NPCs (World/Single: detection and the game's stumble; Screen/Single: the flinch and the sound).
jr::NpcBumpConfig g_bump_cfg;
jr::SprintDetector g_sprint;
jr::PlayerApproachMemory g_approach;
jr::BumpCooldowns g_bump_cooldowns;
double g_last_bump_debug_time = -1e9;
jr::GameKnockback g_knock;
bool g_knock_checked = false;
int g_player_celerity = 0;
float g_runscale = 1.0f;
std::unordered_map<std::int32_t, double> g_bumped_until; // game time: a stumble of ours, not a hit's stagger
int g_act_small[4] = {-2, -2, -2, -2};  // ACT_KNOCKBACK_SMALL_HIGH_{FORWARD,BACK,LEFT,RIGHT}; -2 not looked up yet
int g_act_normal[4] = {-2, -2, -2, -2}; // ACT_KNOCKBACK_NORMAL_HIGH_*
int g_act_small_low = -2;               // ACT_KNOCKBACK_SMALL_LOW_BACK
unsigned g_bumps[5] = {};               // by jr::BumpReaction
std::vector<BumpMsg> g_pending_bumps;

LARGE_INTEGER g_qpc_freq = {};
double g_last_frame_time = 0.0;
double g_game_time = 1.0; // seconds the game really ran (stops while paused, follows the time scale)

double now_seconds() {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return g_qpc_freq.QuadPart > 0 ? static_cast<double>(t.QuadPart) / static_cast<double>(g_qpc_freq.QuadPart) : 0.0;
}

// Ring buffer of recent damage hits on the world side so BLSE_MSG_ENTITY_KILLED gets exact hit_pos, force, and impulse multiplier.
struct RecentHit {
    uint32_t victim_handle = BLSE_NO_ENTITY;
    float pos[3] = {};
    float force[3] = {};
    float damage = 0.0f;
    uint32_t damage_type = 0;
    float impulse_mult = 1.0f;
    uint8_t hit_kind = 0;
    double time = 0.0;
};
constexpr std::size_t kHitHistorySize = 32;
RecentHit g_recent_hits[kHitHistorySize];
std::size_t g_recent_hit_cursor = 0;

bool payload_field(const void* payload, size_t size, int index, char* out, size_t cap) {
    if (!out || cap == 0) return false;
    out[0] = '\0';
    if (!payload && size > 0) return false;
    const auto* p = static_cast<const char*>(payload);
    size_t start = 0;
    for (int f = 0; f < index; ++f) {
        while (start < size && p[start] != '\0') ++start;
        if (start >= size) return false;
        ++start;
    }
    size_t end = start;
    while (end < size && p[end] != '\0') ++end;
    size_t len = end - start;
    if (len >= cap) len = cap - 1;
    if (len > 0) std::memcpy(out, p + start, len);
    out[len] = '\0';
    return true;
}

bool is_npc_classname(const char* cls) {
    return cls && _strnicmp(cls, "npc_", 4) == 0;
}

bool icontains(const char* hay, const char* needle) {
    if (!hay || !needle || !*needle) return false;
    const size_t nlen = std::strlen(needle);
    for (const char* p = hay; *p; ++p) {
        size_t i = 0;
        while (i < nlen && p[i] && std::tolower(static_cast<unsigned char>(p[i])) == std::tolower(static_cast<unsigned char>(needle[i]))) {
            ++i;
        }
        if (i == nlen) return true;
    }
    return false;
}

void logf(const char* fmt, ...) {
    if (!g_host || !g_host->log) return;
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    g_host->log(buf);
}

void con_printf(const char* fmt, ...) {
    if (!g_host || !BLSE_HOST_HAS(g_host, console_print)) return;
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    g_host->console_print(g_host->context, buf);
}

// Prints to both the in-game console and blse.log / blse_server.log so running jolt_status is always captured in logs.
void status_printf(const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (g_host && BLSE_HOST_HAS(g_host, console_print)) {
        g_host->console_print(g_host->context, buf);
    }
    if (g_host && g_host->log) {
        size_t len = std::strlen(buf);
        while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) buf[--len] = '\0';
        if (len > 0) g_host->log(buf);
    }
}

bool ini_read_float(const char* section, const char* key, float& out) {
    if (!g_host || !BLSE_HOST_HAS(g_host, ini_get)) return false;
    char buf[64];
    size_t n = 0;
    if (g_host->ini_get(g_host->context, kModName, section, key, buf, sizeof(buf), &n) && n > 0) {
        out = static_cast<float>(std::atof(buf));
        return true;
    }
    return false;
}

bool ini_read_int(const char* section, const char* key, int& out) {
    if (!g_host || !BLSE_HOST_HAS(g_host, ini_get)) return false;
    char buf[64];
    size_t n = 0;
    if (g_host->ini_get(g_host->context, kModName, section, key, buf, sizeof(buf), &n) && n > 0) {
        out = std::atoi(buf);
        return true;
    }
    return false;
}

bool ini_read_string(const char* section, const char* key, char* buf, size_t cap) {
    if (!g_host || !BLSE_HOST_HAS(g_host, ini_get) || !buf || cap == 0) return false;
    size_t n = 0;
    buf[0] = '\0';
    if (g_host->ini_get(g_host->context, kModName, section, key, buf, cap, &n) && n > 0) {
        buf[std::min(n, cap - 1)] = '\0';
        return true;
    }
    return false;
}

bool ini_read_bool(const char* section, const char* key, bool& out) {
    int iv = 0;
    if (!ini_read_int(section, key, iv)) return false;
    out = (iv != 0);
    return true;
}

// ---- INI config ----
void load_config() {
    if (!g_host || !BLSE_HOST_HAS(g_host, ini_get)) return;

    int iv = 0;
    if (ini_read_int("General", "enabled", iv)) g_enabled = (iv != 0);
    if (ini_read_int("General", "max_ragdolls", iv)) g_physics.set_max_ragdolls(iv);
    if (ini_read_int("General", "debug", iv)) g_debug_level = iv;

    jr::PhysicsTuning t;
    // Backwards compatibility with v0.1 [General] impulse_scale
    ini_read_float("General", "impulse_scale", t.impulse_scale);

    ini_read_float("Physics", "gravity_scale", t.gravity_scale);
    ini_read_float("Physics", "friction", t.ragdoll.friction);
    ini_read_float("Physics", "restitution", t.ragdoll.restitution);
    ini_read_float("Physics", "linear_damping", t.ragdoll.linear_damping);
    ini_read_float("Physics", "angular_damping", t.ragdoll.angular_damping);
    ini_read_float("Physics", "joint_friction", t.ragdoll.joint_friction);
    ini_read_float("Physics", "trunk_relax", t.ragdoll.trunk_relax);
    ini_read_bool("Physics", "anatomical_limbs", t.ragdoll.anatomical_limbs);
    ini_read_bool("Physics", "wrist_joints", t.ragdoll.wrist_joints);  // v0.8.0
    ini_read_float("Physics", "hand_relax", t.ragdoll.hand_relax);     // v0.8.0
    ini_read_float("Physics", "mass_scale", t.ragdoll.mass_scale);
    ini_read_float("Physics", "sleep_time", t.sleep_time);
    ini_read_float("Physics", "sleep_velocity", t.sleep_velocity);
    ini_read_float("Physics", "max_initial_speed", t.max_initial_speed);

    ini_read_float("Impulse", "scale", t.impulse_scale);
    ini_read_float("Impulse", "limb_share", t.limb_share);
    ini_read_float("Impulse", "upward_lift", t.upward_lift);
    ini_read_float("Impulse", "bullet_mult", g_impulse_cfg.bullet_mult);
    ini_read_float("Impulse", "shotgun_mult", g_impulse_cfg.shotgun_mult);
    ini_read_float("Impulse", "melee_mult", g_impulse_cfg.melee_mult);
    ini_read_float("Impulse", "blast_mult", g_impulse_cfg.blast_mult);
    ini_read_float("Impulse", "potence_per_level", g_impulse_cfg.potence_per_level);

    if (ini_read_int("Bounds", "expand_render_bounds", iv)) g_bounds_enabled = (iv != 0);
    ini_read_float("Bounds", "padding", t.bounds_padding);

    if (ini_read_int("World", "include_displacements", iv)) t.include_displacements = (iv != 0);
    if (ini_read_int("World", "static_props", iv)) t.include_static_props = (iv != 0);
    if (ini_read_int("World", "brush_entities", iv)) t.include_brush_entities = (iv != 0);
    if (ini_read_int("World", "sync_doors_and_props", iv)) t.sync_doors_and_props = (iv != 0);
    ini_read_float("World", "prop_sync_radius", t.prop_sync_radius);

    if (ini_read_int("ActiveRagdoll", "knockback_ragdolls", iv)) t.knockback_ragdolls = (iv != 0);
    ini_read_float("ActiveRagdoll", "knockback_impulse_mult", t.knockback_impulse_mult);
    ini_read_float("ActiveRagdoll", "knockback_min_time", t.knockback_min_time);
    ini_read_float("ActiveRagdoll", "knockback_max_time", t.knockback_max_time);
    ini_read_float("ActiveRagdoll", "knockback_blend_time", t.knockback_blend_time);
    ini_read_float("ActiveRagdoll", "knockback_follow", t.knockback_follow);
    ini_read_float("ActiveRagdoll", "getup_start", t.getup_start);
    ini_read_float("ActiveRagdoll", "getup_latest", t.getup_latest);
    ini_read_float("ActiveRagdoll", "getup_blend", t.getup_blend);
    ini_read_float("ActiveRagdoll", "getup_muscle", t.getup_muscle);
    if (ini_read_int("ActiveRagdoll", "stagger_knockdowns", iv)) g_stagger_knockdowns = iv;
    if (ini_read_int("ActiveRagdoll", "powered_flinches", iv)) t.powered_flinches = (iv != 0);
    g_flinch_min_damage = 1.0f;
    ini_read_float("ActiveRagdoll", "flinch_min_damage", g_flinch_min_damage);
    ini_read_float("ActiveRagdoll", "flinch_strength", t.flinch_strength);
    ini_read_bool("ActiveRagdoll", "replace_game_flinch", t.replace_game_flinch);
    ini_read_bool("ActiveRagdoll", "hit_physics", t.physical_hits);
    ini_read_float("ActiveRagdoll", "hit_impulse", t.hit_rig.impulse);
    ini_read_float("ActiveRagdoll", "hit_muscle_tone", t.hit_rig.tone);
    ini_read_float("ActiveRagdoll", "hit_loosen", t.hit_rig.loosen);
    ini_read_float("ActiveRagdoll", "hit_loose_hold", t.hit_rig.hold);
    ini_read_float("ActiveRagdoll", "hit_recover", t.hit_rig.recover);
    ini_read_float("ActiveRagdoll", "hit_spine_brace", t.hit_rig.spine_brace);
    ini_read_bool("ActiveRagdoll", "death_collapse", t.death_collapse);
    ini_read_float("ActiveRagdoll", "death_collapse_time", t.death_collapse_time);
    ini_read_float("ActiveRagdoll", "death_collapse_strength", t.death_collapse_strength);
    ini_read_bool("ActiveRagdoll", "airborne_reactions", t.airborne_reactions);
    ini_read_float("ActiveRagdoll", "airborne_strength", t.airborne_strength);
    ini_read_bool("ActiveRagdoll", "airborne_on_death", t.airborne_on_death);
    ini_read_bool("Transitions", "smooth_stumbles", t.smooth_stumbles);
    ini_read_float("Transitions", "stumble_blend_in", t.stumble_blend_in);
    ini_read_float("Transitions", "stumble_blend_out", t.stumble_blend_out);
    ini_read_float("ActiveRagdoll", "motor_frequency", t.ragdoll.motor_frequency);
    ini_read_float("ActiveRagdoll", "motor_damping", t.ragdoll.motor_damping);

    jr::CorpseTuning& c = t.corpse;
    ini_read_bool("CorpseInteraction", "player_nudge", c.player_nudge);
    ini_read_bool("CorpseInteraction", "player_nudge_knockdowns", c.nudge_knockdowns);
    ini_read_float("CorpseInteraction", "player_nudge_max_speed", c.player_nudge_max_speed);
    ini_read_float("CorpseInteraction", "player_radius", c.player_radius);
    ini_read_float("CorpseInteraction", "player_push_distance", c.player_push_distance);
    ini_read_float("CorpseInteraction", "corpse_weight", c.weight);
    ini_read_float("CorpseInteraction", "corpse_shudder", c.shudder);
    ini_read_bool("CorpseInteraction", "shoot_corpses", c.shoot_corpses);
    ini_read_float("CorpseInteraction", "corpse_bullet_impulse", c.bullet_impulse);
    ini_read_float("CorpseInteraction", "corpse_shotgun_impulse", c.shotgun_impulse);
    ini_read_float("CorpseInteraction", "corpse_melee_impulse", c.melee_impulse);
    ini_read_float("CorpseInteraction", "corpse_melee_range", c.melee_range);
    ini_read_float("CorpseInteraction", "corpse_melee_cone", c.melee_cone);
    ini_read_float("CorpseInteraction", "corpse_min_kick", c.min_kick);
    ini_read_float("CorpseInteraction", "corpse_max_kick", c.max_kick);
    ini_read_float("CorpseInteraction", "corpse_shot_radius", c.shot_radius);
    ini_read_float("CorpseInteraction", "corpse_blast_impulse", c.blast_impulse);
    ini_read_float("CorpseInteraction", "corpse_blast_radius", c.blast_radius);
    ini_read_float("CorpseInteraction", "corpse_max_speed", c.max_speed);
    ini_read_bool("CorpseInteraction", "drag_corpses", c.drag_corpses);
    ini_read_float("CorpseInteraction", "drag_reach", c.drag_reach);
    ini_read_float("CorpseInteraction", "drag_hold_time", c.drag_hold_time);
    ini_read_float("CorpseInteraction", "drag_strength", c.drag_strength);
    ini_read_float("CorpseInteraction", "drag_max_speed", c.drag_max_speed);
    ini_read_float("CorpseInteraction", "drag_break_distance", c.drag_break_distance);
    g_drag_key = "+use";
    {
        char dk[64];
        if (ini_read_string("CorpseInteraction", "drag_key", dk, sizeof(dk)) && dk[0]) g_drag_key = dk;
    }

    // v0.8.6 [CorpseCleanup]: smart dead body persistence (vicinity on exteriors, full stay in interiors).
    {
        jr::CorpseCleanupConfig cc;
        ini_read_bool("CorpseCleanup", "enabled", cc.enabled);
        ini_read_bool("CorpseCleanup", "keep_in_interiors", cc.keep_in_interiors);
        ini_read_float("CorpseCleanup", "vicinity_radius", cc.vicinity_radius);
        ini_read_float("CorpseCleanup", "cleanup_delay", cc.cleanup_delay);
        ini_read_float("CorpseCleanup", "interior_leave_delay", cc.interior_leave_delay);
        jr::clamp_cleanup_config(cc);
        g_cleanup_cfg = cc;
    }

    jr::ImpactSoundTuning& s = t.impact;
    ini_read_bool("ImpactSounds", "enabled", s.enabled);
    ini_read_float("ImpactSounds", "min_speed", s.min_speed);
    ini_read_float("ImpactSounds", "hard_speed", s.hard_speed);
    ini_read_float("ImpactSounds", "volume", s.volume);
    ini_read_float("ImpactSounds", "cooldown", s.cooldown);
    ini_read_float("ImpactSounds", "global_cooldown", s.global_cooldown);
    ini_read_int("ImpactSounds", "max_per_frame", s.max_per_frame);
    float att = 0.8f;
    g_sound_attenuation = 0.8f;
    if (ini_read_float("ImpactSounds", "attenuation", att) && std::isfinite(att)) g_sound_attenuation = std::clamp(att, 0.2f, 4.0f);
    g_soft_sounds = default_soft_sounds();
    g_hard_sounds = default_hard_sounds();
    char list[512];
    std::vector<std::string> files;
    if (ini_read_string("ImpactSounds", "soft_sound", list, sizeof(list))) {
        jr::parse_sound_list(list, files);
        if (!files.empty()) g_soft_sounds = files;
    }
    if (ini_read_string("ImpactSounds", "hard_sound", list, sizeof(list))) {
        jr::parse_sound_list(list, files);
        if (!files.empty()) g_hard_sounds = files;
    }

    // v0.8.0 [Vampires]: the skeleton of a vampire burning up when it dies.
    ini_read_bool("Vampires", "skeleton_ragdolls", t.skeleton_ragdolls);
    char skel_models[512];
    if (ini_read_string("Vampires", "skeleton_models", skel_models, sizeof(skel_models))) t.skeleton_models = skel_models;
    ini_read_float("Vampires", "skeleton_link_radius", t.skeleton_link_radius);
    ini_read_float("Vampires", "skeleton_link_window", t.skeleton_link_window);
    ini_read_float("Vampires", "skeleton_wait", t.skeleton_wait);

    g_physics.apply_tuning(t);

    // v0.7.0 [NpcBump]: defaults first, so a key removed from the file goes back to its default on jolt_reload.
    jr::NpcBumpConfig b;
    ini_read_bool("NpcBump", "enabled", b.enabled);
    ini_read_bool("NpcBump", "require_sprint", b.require_sprint);
    ini_read_float("NpcBump", "min_speed", b.min_speed);
    ini_read_float("NpcBump", "min_closing_speed", b.min_closing_speed);
    ini_read_float("NpcBump", "contact_distance", b.contact_distance);
    ini_read_float("NpcBump", "sprint_factor", b.sprint_factor);
    ini_read_float("NpcBump", "fallback_sprint_speed", b.fallback_sprint_speed);
    ini_read_float("NpcBump", "glancing", b.glancing);
    ini_read_float("NpcBump", "heavy_speed", b.heavy_speed);
    ini_read_float("NpcBump", "cooldown", b.cooldown);
    ini_read_float("NpcBump", "global_cooldown", b.global_cooldown);
    ini_read_float("NpcBump", "flinch_impulse", b.flinch_impulse);
    ini_read_float("NpcBump", "player_slowdown", b.player_slowdown);
    ini_read_int("NpcBump", "knockdowns", b.knockdowns);
    ini_read_int("NpcBump", "knockdown_level", b.knockdown_level);
    ini_read_float("NpcBump", "knockdown_speed", b.knockdown_speed);
    ini_read_bool("NpcBump", "bump_combat", b.bump_combat);
    ini_read_bool("NpcBump", "side_back_stumbles", b.side_back_stumbles);
    ini_read_bool("NpcBump", "sound", b.sound);
    ini_read_float("NpcBump", "sound_volume", b.sound_volume);
    char exclude[1024];
    if (ini_read_string("NpcBump", "exclude_classes", exclude, sizeof(exclude))) b.exclude = exclude;
    jr::clamp_bump_config(b);
    g_bump_cfg = b;
}

// ---- Anti-culling render bounds hooks (Screen/Single process) ----
bool read_render_origin_seh(const void* renderable, float out[3]) {
    __try {
        std::memcpy(out, static_cast<const unsigned char*>(renderable) + kRenderableOriginOffset, 3 * sizeof(float));
        return std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

// A corpse is only where its ragdoll is. A live NPC (knocked down, getting up, flinching) is at its entity AND its ragdoll.
void unite_bounds(const float a_mins[3], const float a_maxs[3], float* mins, float* maxs) {
    for (int k = 0; k < 3; ++k) {
        mins[k] = std::min(mins[k], a_mins[k]);
        maxs[k] = std::max(maxs[k], a_maxs[k]);
    }
}

void __fastcall hook_get_render_bounds_worldspace(void* renderable, void*, float* mins, float* maxs) {
    float rmins[3], rmaxs[3];
    bool dead = true;
    const bool ours = g_enabled && g_bounds_enabled && g_level_active && renderable && mins && maxs &&
        g_physics.get_ragdoll_world_bounds(static_cast<const unsigned char*>(renderable) - 4, rmins, rmaxs, &dead);
    if (ours && (dead || !g_orig_get_render_bounds_worldspace)) {
        std::memcpy(mins, rmins, sizeof(rmins));
        std::memcpy(maxs, rmaxs, sizeof(rmaxs));
        return;
    }
    if (!g_orig_get_render_bounds_worldspace) return;
    g_orig_get_render_bounds_worldspace(renderable, mins, maxs);
    if (ours) unite_bounds(rmins, rmaxs, mins, maxs);
}

void __fastcall hook_get_render_bounds(void* renderable, void*, float* mins, float* maxs) {
    float rmins[3], rmaxs[3], origin[3];
    bool dead = true;
    const bool ours = g_enabled && g_bounds_enabled && g_level_active && renderable && mins && maxs &&
        read_render_origin_seh(renderable, origin) &&
        g_physics.get_ragdoll_local_bounds(static_cast<const unsigned char*>(renderable) - 4, origin, rmins, rmaxs, &dead);
    if (ours && (dead || !g_orig_get_render_bounds)) {
        std::memcpy(mins, rmins, sizeof(rmins));
        std::memcpy(maxs, rmaxs, sizeof(rmaxs));
        return;
    }
    if (!g_orig_get_render_bounds) return;
    g_orig_get_render_bounds(renderable, mins, maxs);
    if (ours) unite_bounds(rmins, rmaxs, mins, maxs);
}

// C_BaseAnimating::CheckRagdollBounds (client.dll+0x92810, this = C_BaseAnimating*):
// VTMB's InternalDrawModel calls this when STUDIO_FRUSTUM_CULL (8) is set; for any entity with m_nRenderFX == 23 and
// m_pRagdoll != 0 it culls directly against VTMB's stale, unmoved vphysics ragdoll box (ignoring GetRenderBoundsWorldspace),
// which makes a moved Jolt corpse vanish when walking close and looking away from the death spot. Returning 2 tells
// InternalDrawModel to keep flag 8 and let CModelRender::DrawModel frustum-cull using CClientLeafSystem's world bounds
// (provided by hook_get_render_bounds_worldspace = our Jolt ragdoll's true AABB).
int __fastcall hook_check_ragdoll_bounds(void* entity, void*) {
    if (g_enabled && g_bounds_enabled && g_level_active && entity) {
        float rmins[3], rmaxs[3];
        bool dead = true;
        if (g_physics.get_ragdoll_world_bounds(entity, rmins, rmaxs, &dead)) {
            return 2;
        }
    }
    return g_orig_check_ragdoll_bounds ? g_orig_check_ragdoll_bounds(entity) : 2;
}

bool check_get_render_bounds_prologue_seh(const unsigned char* fn, unsigned char out_first5[5]) {
    __try {
        // C_BaseAnimating::GetRenderBounds (0x94350):
        //   A1 xx xx xx xx        mov eax, [g_VProf...]
        //   8B 15 xx xx xx xx     mov edx, [...]
        //   83 EC 64              sub esp, 64h
        //   8B 00                 mov eax, [eax]
        if (fn[0] != 0xA1 || fn[5] != 0x8B || fn[6] != 0x15 ||
            fn[11] != 0x83 || fn[12] != 0xEC || fn[13] != 0x64 ||
            fn[14] != 0x8B || fn[15] != 0x00) {
            return false;
        }
        std::memcpy(out_first5, fn, 5);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

void ensure_render_bounds_hooks() {
    if (!g_host || g_split_role == BLSE_SPLIT_WORLD || !BLSE_HOST_HAS(g_host, hook_function)) return;
    HMODULE client = GetModuleHandleW(L"client.dll");
    if (!client) return;
    if (client != g_hooked_client_mod) {
        g_hooked_bounds = false;
        g_hooked_world_bounds = false;
        g_hooked_check_ragdoll_bounds = false;
        g_orig_get_render_bounds = nullptr;
        g_orig_get_render_bounds_worldspace = nullptr;
        g_orig_check_ragdoll_bounds = nullptr;
        g_hooked_client_mod = client;
    }
    auto* base = reinterpret_cast<unsigned char*>(client);

    if (!g_hooked_world_bounds) {
        static const unsigned char kExpectedWorld[8] = {0x83, 0xEC, 0x34, 0x53, 0x55, 0x56, 0x8B, 0xF1};
        void* orig = nullptr;
        const int rc = g_host->hook_function(
            g_host->context,
            base + kRvaGetRenderBoundsWorldspace,
            kExpectedWorld, sizeof(kExpectedWorld),
            reinterpret_cast<void*>(&hook_get_render_bounds_worldspace),
            &orig);
        if (rc == BLSE_HOOK_OK && orig) {
            g_orig_get_render_bounds_worldspace = reinterpret_cast<RenderBoundsFn>(orig);
            g_hooked_world_bounds = true;
            logf("hooked C_BaseAnimating::GetRenderBoundsWorldspace");
        } else {
            logf("GetRenderBoundsWorldspace hook skipped (rc=%d)", rc);
        }
    }

    if (!g_hooked_bounds) {
        unsigned char first5[5] = {};
        if (check_get_render_bounds_prologue_seh(base + kRvaGetRenderBounds, first5)) {
            void* orig = nullptr;
            const int rc = g_host->hook_function(
                g_host->context,
                base + kRvaGetRenderBounds,
                first5, sizeof(first5),
                reinterpret_cast<void*>(&hook_get_render_bounds),
                &orig);
            if (rc == BLSE_HOOK_OK && orig) {
                g_orig_get_render_bounds = reinterpret_cast<RenderBoundsFn>(orig);
                g_hooked_bounds = true;
                logf("hooked C_BaseAnimating::GetRenderBounds");
            } else {
                logf("GetRenderBounds hook skipped (rc=%d)", rc);
            }
        }
    }

    if (!g_hooked_check_ragdoll_bounds) {
        // C_BaseAnimating::CheckRagdollBounds (0x92810): sub esp, 24h; push esi; mov esi, ecx
        static const unsigned char kExpectedCheck[6] = {0x83, 0xEC, 0x24, 0x56, 0x8B, 0xF1};
        void* orig = nullptr;
        const int rc = g_host->hook_function(
            g_host->context,
            base + kRvaCheckRagdollBounds,
            kExpectedCheck, sizeof(kExpectedCheck),
            reinterpret_cast<void*>(&hook_check_ragdoll_bounds),
            &orig);
        if (rc == BLSE_HOOK_OK && orig) {
            g_orig_check_ragdoll_bounds = reinterpret_cast<CheckRagdollBoundsFn>(orig);
            g_hooked_check_ragdoll_bounds = true;
            logf("hooked C_BaseAnimating::CheckRagdollBounds");
        } else {
            logf("CheckRagdollBounds hook skipped (rc=%d)", rc);
        }
    }
}

// ---- Debug D3D9 draw callback ----
void BLSE_CALL on_draw(const BLSE_DrawFrame* frame, void*) {
    if (!frame || !frame->device || g_debug_level <= 0 || !g_level_active) return;
    if ((frame->flags & BLSE_DRAW_LEVEL) == 0) return;

    float cam_org[3] = {}, cam_ang[3] = {};
    if (!BLSE_HOST_HAS(g_host, camera_view) || !g_host->camera_view(g_host->context, cam_org, cam_ang)) return;

    int third_person = 0, fov = 75;
    if (BLSE_HOST_HAS(g_host, camera_get)) {
        g_host->camera_get(g_host->context, &third_person, &fov);
    }

    g_physics.collect_debug_lines(cam_org, g_debug_level, g_debug_lines);
    if (!g_debug_lines.empty()) {
        jr::render_debug_lines_d3d9(frame->device, frame->width, frame->height,
                                    cam_org, cam_ang, static_cast<float>(fov), g_debug_lines);
    }
}

void sync_debug_draw_callback() {
    if (!g_host || !BLSE_HOST_HAS(g_host, add_draw_callback)) return;
    if (g_split_role == BLSE_SPLIT_WORLD) return;
    if (g_debug_level > 0 && !g_draw_registered) {
        if (g_host->add_draw_callback(g_host->context, BLSE_DRAW_BEFORE_OVERLAY, on_draw, nullptr)) {
            g_draw_registered = true;
        }
    } else if (g_debug_level <= 0 && g_draw_registered) {
        g_host->remove_draw_callback(g_host->context, BLSE_DRAW_BEFORE_OVERLAY, on_draw, nullptr);
        g_draw_registered = false;
    }
}

// ---- World side: discipline, damage & kill tracking ----
void dispatch_kill_event(const jr::KillEvent& ev);
void dispatch_knockback_start(const jr::KillEvent& ev, jr::KnockbackKind kind);
void dispatch_knockback_down(const jr::KnockbackDown& down);
void dispatch_knockback_end(int32_t entity_index);
void dispatch_hit_flinch(const jr::KillEvent& ev);
void dispatch_remove_event(int32_t entity_index);

void BLSE_CALL on_discipline_activated(const char*, const void* payload, size_t size, void*) {
    char idx_s[32], disc[64], lvl_s[16];
    if (!payload_field(payload, size, 2, idx_s, sizeof(idx_s))) return;
    if (!payload_field(payload, size, 3, disc, sizeof(disc))) return;
    if (!payload_field(payload, size, 4, lvl_s, sizeof(lvl_s))) return;
    if (_stricmp(disc, "potence") == 0) {
        const int32_t idx = std::atoi(idx_s);
        const int32_t lvl = std::atoi(lvl_s);
        if (idx > 0 && lvl > 0) g_potence_level[idx] = lvl;
    } else if (_stricmp(disc, "celerity") == 0 && std::atoi(idx_s) == 1) {
        g_player_celerity = std::clamp(std::atoi(lvl_s), 0, 10);
    }
}

void BLSE_CALL on_discipline_ended(const char*, const void* payload, size_t size, void*) {
    char idx_s[32], disc[64];
    if (!payload_field(payload, size, 2, idx_s, sizeof(idx_s))) return;
    if (!payload_field(payload, size, 3, disc, sizeof(disc))) return;
    if (_stricmp(disc, "potence") == 0) {
        g_potence_level.erase(std::atoi(idx_s));
    } else if (_stricmp(disc, "celerity") == 0 && std::atoi(idx_s) == 1) {
        g_player_celerity = 0;
    }
}

void classify_hit(const BLSE_Damage* d, jr::HitKind& out_kind, float& out_mult) {
    out_kind = jr::HitKind::Generic;
    out_mult = 1.0f;

    const char* inf = d->inflictor_class ? d->inflictor_class : "";
    const uint32_t dt = d->damage_type;

    if ((dt & kDmgBlast) != 0 || icontains(inf, "grenade") || icontains(inf, "explos") || icontains(inf, "flamethrower")) {
        out_kind = jr::HitKind::Blast;
        out_mult = g_impulse_cfg.blast_mult;
        return;
    }
    if ((dt & kDmgBuckshot) != 0 || icontains(inf, "ithaca") || icontains(inf, "spas") ||
        icontains(inf, "jaime") || icontains(inf, "shotgun")) {
        out_kind = jr::HitKind::Shotgun;
        out_mult = g_impulse_cfg.shotgun_mult;
        return;
    }
    const bool is_melee =
        (dt & (kDmgClub | kDmgSlash)) != 0 ||
        icontains(inf, "fists") || icontains(inf, "knife") || icontains(inf, "katana") ||
        icontains(inf, "bat") || icontains(inf, "axe") || icontains(inf, "sledge") ||
        icontains(inf, "crowbar") || icontains(inf, "tireiron") || icontains(inf, "bush_hook") ||
        icontains(inf, "claw") || icontains(inf, "talon") || icontains(inf, "sword") ||
        icontains(inf, "mace") || icontains(inf, "severed_arm") || icontains(inf, "torch") ||
        (dt == 0 && (!*inf || _stricmp(inf, "player") == 0));

    if (is_melee) {
        out_kind = jr::HitKind::Melee;
        out_mult = g_impulse_cfg.melee_mult;
        if (d->attacker_handle != BLSE_NO_ENTITY) {
            const int32_t atk_idx = static_cast<int32_t>(d->attacker_handle & 0x1fffu);
            auto it = g_potence_level.find(atk_idx);
            if (it != g_potence_level.end() && it->second > 0) {
                out_kind = jr::HitKind::Potence;
                out_mult *= (1.0f + g_impulse_cfg.potence_per_level * static_cast<float>(it->second));
            }
        }
        return;
    }
    if ((dt & kDmgBullet) != 0 || icontains(inf, "item_w_")) {
        out_kind = jr::HitKind::Bullet;
        out_mult = g_impulse_cfg.bullet_mult;
    }
}

void dispatch_blast(const BlastMsg& b);
void dispatch_corpse_hit(const jr::KillEvent& ev);

bool is_player_handle(uint32_t handle) {
    return handle != BLSE_NO_ENTITY && (handle & 0x1fffu) == 1u;
}

// An explosion damages everything around it, one damage call per victim: one blast message per explosion.
// VTMB's CHalfLife2::RadiusDamage (vampire.dll 0x10128850) leaves CTakeDamageInfo::m_vecDamagePosition at (0,0,0)
// on frag grenades, so when damage_position is zero we look up the nearest live grenade/explosive near the victim
// (falling back to the victim's own position). Corpses are usually no damage victims anymore, so any living victim
// (NPC, player, breakable prop) reports the blast for nearby corpses.
bool resolve_blast_center(const BLSE_Damage* d, float out[3], bool& exact) {
    exact = false;
    const float* p = d->damage_position;
    if (std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]) &&
        (p[0] != 0.0f || p[1] != 0.0f || p[2] != 0.0f)) {
        std::memcpy(out, p, 3 * sizeof(float));
        exact = true;
        return true;
    }
    if (!g_host || !BLSE_HOST_HAS(g_host, entity_position) || d->victim_handle == BLSE_NO_ENTITY) return false;
    float vpos[3] = {};
    if (!g_host->entity_position(g_host->context, d->victim_handle, vpos)) return false;
    if (!std::isfinite(vpos[0]) || !std::isfinite(vpos[1]) || !std::isfinite(vpos[2])) return false;

    if (BLSE_HOST_HAS(g_host, find_entities)) {
        float ppos[3] = {};
        const bool have_player = g_host->entity_position(g_host->context, 1u, ppos) &&
                                 std::isfinite(ppos[0]) && std::isfinite(ppos[1]) && std::isfinite(ppos[2]);
        const char* patterns[4] = { nullptr, "point_explosion", "item_w_grenade*", "grenade*" };
        const char* inf = d->inflictor_class;
        if (inf && inf[0] && _stricmp(inf, "player") != 0 && _stricmp(inf, "worldspawn") != 0 && !is_npc_classname(inf)) {
            patterns[0] = inf;
        }
        for (const char* pat : patterns) {
            if (!pat) continue;
            uint32_t hs[8] = {};
            size_t count = 0;
            if (!g_host->find_entities(g_host->context, vpos, 384.0f, pat, 0u, hs, 8, &count) || count == 0) continue;
            const size_t n = std::min<size_t>(count, 8);
            bool have_fallback = false;
            float fallback[3] = {};
            for (size_t i = 0; i < n; ++i) {
                if (hs[i] == BLSE_NO_ENTITY) continue;
                float epos[3] = {};
                if (!g_host->entity_position(g_host->context, hs[i], epos) ||
                    !std::isfinite(epos[0]) || !std::isfinite(epos[1]) || !std::isfinite(epos[2])) continue;
                // A player's carried item_w_grenade_frag shares the same classname as a thrown grenade and sits at the player's origin:
                // prefer any other candidate first so a spare grenade in inventory does not mask the thrown one.
                if (have_player) {
                    const float pdx = epos[0] - ppos[0], pdy = epos[1] - ppos[1], pdz = epos[2] - ppos[2];
                    if (pdx * pdx + pdy * pdy + pdz * pdz < 4.0f * 4.0f) {
                        if (!have_fallback) { std::memcpy(fallback, epos, sizeof(fallback)); have_fallback = true; }
                        continue;
                    }
                }
                std::memcpy(out, epos, sizeof(epos));
                exact = true;
                return true;
            }
            if (have_fallback) {
                std::memcpy(out, fallback, sizeof(fallback));
                exact = true;
                return true;
            }
        }
    }
    std::memcpy(out, vpos, sizeof(vpos));
    return true;
}

void note_blast(const BLSE_Damage* d) {
    const bool blast = (d->damage_type & kDmgBlast) != 0 ||
                       icontains(d->inflictor_class, "grenade") || icontains(d->inflictor_class, "explos");
    if (!blast) return;
    float p[3] = {};
    bool exact = false;
    if (!resolve_blast_center(d, p, exact)) return;
    const double now = now_seconds();
    const float dx = p[0] - g_last_blast_pos[0], dy = p[1] - g_last_blast_pos[1], dz = p[2] - g_last_blast_pos[2];
    const float dedup_r = exact ? 48.0f : 256.0f;
    if (g_last_blast_time >= 0.0 && now - g_last_blast_time < 0.15 && dx * dx + dy * dy + dz * dz < dedup_r * dedup_r) return;
    g_last_blast_time = now;
    std::memcpy(g_last_blast_pos, p, sizeof(g_last_blast_pos));
    BlastMsg b;
    std::memcpy(b.center, p, sizeof(b.center));
    b.mult = std::isfinite(d->damage) ? std::clamp(d->damage / 40.0f, 0.6f, 2.0f) : 1.0f;
    dispatch_blast(b);
}

void BLSE_CALL on_damage_filter(BLSE_Damage* d, void*) {
    if (!d || !g_enabled) return;
    if (d->struct_size < offsetof(BLSE_Damage, attacker_handle) + sizeof(d->attacker_handle)) return;
    note_blast(d);
    if (!is_npc_classname(d->victim_class)) return;
    if (d->victim_handle == BLSE_NO_ENTITY) return;

    jr::HitKind kind = jr::HitKind::Generic;
    float mult = 1.0f;
    classify_hit(d, kind, mult);

    if (g_dead_handles.count(d->victim_handle)) {
        // The game damaged a corpse. The player's own swings and shots are cast against the ragdoll itself on the screen
        // side (the corpse's server entity may lie far from where its ragdoll tumbled); blasts have their own message.
        if (is_player_handle(d->attacker_handle) || kind == jr::HitKind::Blast) return;
        jr::KillEvent ev;
        ev.entity_index = static_cast<int32_t>(d->victim_handle & 0x1fffu);
        ev.entity_handle = d->victim_handle;
        std::memcpy(ev.hit_pos, d->damage_position, sizeof(ev.hit_pos));
        std::memcpy(ev.force, d->damage_force, sizeof(ev.force));
        ev.damage = d->damage;
        ev.damage_type = d->damage_type;
        ev.impulse_mult = mult;
        ev.hit_kind = static_cast<uint8_t>(kind);
        dispatch_corpse_hit(ev);
        return;
    }

    const double now = now_seconds();
    RecentHit& h = g_recent_hits[g_recent_hit_cursor++ % kHitHistorySize];
    h.victim_handle = d->victim_handle;
    std::memcpy(h.pos, d->damage_position, sizeof(h.pos));
    std::memcpy(h.force, d->damage_force, sizeof(h.force));
    h.damage = d->damage;
    h.damage_type = d->damage_type;
    h.impulse_mult = mult;
    h.hit_kind = static_cast<uint8_t>(kind);
    h.time = now;

    // A hit reaction for every blow that lands: bullets, blades, fists and blasts always, other damage only if it comes with
    // a push (not burning, poison and the like). Reactions add up smoothly; the short pause only merges one blow reported
    // twice.
    const int32_t idx = static_cast<int32_t>(d->victim_handle & 0x1fffu);
    const bool struck = kind != jr::HitKind::Generic ||
                        ((d->damage_type & kDmgNoImpact) == 0 &&
                         (d->damage_force[0] != 0.0f || d->damage_force[1] != 0.0f || d->damage_force[2] != 0.0f));
    if (g_physics.tuning().powered_flinches && struck &&
        d->damage >= g_flinch_min_damage &&
        idx > 1 &&
        !g_knockbacks.count(idx)) {
        const double prev = g_last_flinch_time[idx];
        if (now - prev >= 0.06) {
            g_last_flinch_time[idx] = now;
            jr::KillEvent fev;
            fev.entity_index = idx;
            fev.entity_handle = d->victim_handle;
            std::memcpy(fev.hit_pos, d->damage_position, sizeof(fev.hit_pos));
            std::memcpy(fev.force, d->damage_force, sizeof(fev.force));
            // Some VTMB ranged/melee hits report zero damage_force: derive direction from attacker -> victim so the
            // recoil always travels away from the shooter rather than assuming front-on.
            if (fev.force[0] == 0.0f && fev.force[1] == 0.0f && fev.force[2] == 0.0f &&
                d->attacker_handle != BLSE_NO_ENTITY && g_host && BLSE_HOST_HAS(g_host, entity_position)) {
                float apos[3] = {}, vpos[3] = {};
                if (g_host->entity_position(g_host->context, d->attacker_handle, apos) &&
                    g_host->entity_position(g_host->context, d->victim_handle, vpos)) {
                    const float dx = vpos[0] - apos[0], dy = vpos[1] - apos[1];
                    const float len = std::sqrt(dx * dx + dy * dy);
                    if (std::isfinite(len) && len > 1.0f) {
                        fev.force[0] = (dx / len) * 1000.0f;
                        fev.force[1] = (dy / len) * 1000.0f;
                        fev.force[2] = 0.0f;
                    }
                }
            }
            fev.damage = d->damage;
            fev.damage_type = d->damage_type;
            fev.impulse_mult = mult;
            fev.hit_kind = static_cast<uint8_t>(kind);
            dispatch_hit_flinch(fev);
        }
    }
}

// What a knockback animation of the game is. Verified in vampire.dll (StartKnockback 0x2a01b0, IsFlyingKnockback 0x344da0,
// TASK_MELEE_KNOCKBACK 0x92, TASK_MELEE_FLYING_KNOCKBACK_* 0x93-0x98) and in the shared models' animations:
// - ACT_KNOCKBACK_FLYING_* (139-147): the NPC really flies (INTO, IDLE, a wall's WALL_HIT/WALL_FALL), then LAND / WALL_LAND
//   is one sequence of 2-3 s with the impact, the lying AND the get-up.
// - knockback_biguppercut*: one sequence (1.6-3.3 s) with the fall, the lying and the get-up.
// - every other knockback_* (SMALL_*, NORMAL_*, BIGLOW, BIGHIGH*, DAZED): the NPC staggers but stays on its feet.
enum class KnockAnim { None, Flying, Land, Knockdown, HeavyStagger, Stagger, GetUp };

KnockAnim classify_knock_anim(const char* act, const char* seq) {
    if (icontains(seq, "getup_back") || icontains(seq, "getup_front")) return KnockAnim::GetUp;
    if (!icontains(act, "KNOCKBACK") && !icontains(seq, "knockback")) return KnockAnim::None;
    if (icontains(act, "FLYING") || icontains(seq, "flying")) {
        return (icontains(act, "_LAND") || icontains(seq, "_land")) ? KnockAnim::Land : KnockAnim::Flying;
    }
    if (icontains(act, "UPPERCUT") || icontains(seq, "uppercut") ||
        icontains(act, "KNOCKDOWN") || icontains(seq, "knockdown")) {
        return KnockAnim::Knockdown;
    }
    if (icontains(act, "KNOCKBACK_NORMAL") || icontains(act, "KNOCKBACK_BIG") ||
        icontains(seq, "knockback_normal") || icontains(seq, "knockback_big")) {
        return KnockAnim::HeavyStagger;
    }
    return KnockAnim::Stagger;
}

// The length of the animation that contains the get-up, until it is measured (measure_knockbacks).
float guess_down_duration(KnockAnim anim, const char* seq) {
    if (anim == KnockAnim::Knockdown) return 1.63f;
    if (icontains(seq, "wall_land")) return 2.3f;
    if (icontains(seq, "gut")) return 2.2f;
    return 2.8f;
}

constexpr float kGetupRate = 0.8f;

jr::KillEvent make_knockback_event(int32_t idx, uint32_t handle) {
    jr::KillEvent ev;
    ev.entity_index = idx;
    ev.entity_handle = handle;
    ev.damage = 40.0f;
    const double now = now_seconds();
    double best_time = -1.0;
    for (const auto& h : g_recent_hits) {
        if (h.victim_handle == handle && (now - h.time) < 0.4 && h.time > best_time) {
            best_time = h.time;
            std::memcpy(ev.hit_pos, h.pos, sizeof(ev.hit_pos));
            std::memcpy(ev.force, h.force, sizeof(ev.force));
            ev.damage = h.damage;
            ev.damage_type = h.damage_type;
            ev.impulse_mult = h.impulse_mult;
            ev.hit_kind = h.hit_kind;
        }
    }
    return ev;
}

void send_knockback_down(int32_t idx, const KnockbackState& k, float elapsed) {
    jr::KnockbackDown d;
    d.entity_index = idx;
    d.entity_handle = k.handle;
    d.duration = k.down_duration;
    d.elapsed = elapsed;
    dispatch_knockback_down(d);
}

void set_knockback_down(int32_t idx, KnockbackState& k, int sequence, float duration) {
    k.down = true;
    k.sequence = sequence;
    k.down_start = g_game_time;
    k.down_duration = duration;
    k.probe_time = -1.0;
    k.measured = false;
    send_knockback_down(idx, k, 0.0f);
}

void BLSE_CALL on_anim_started(const char*, const void* payload, size_t size, void*) {
    if (!g_enabled || !g_physics.tuning().knockback_ragdolls) return;
    char handle_s[32], cls[64], num_s[16], seq[64], act[64];
    if (!payload_field(payload, size, 0, handle_s, sizeof(handle_s)) || !handle_s[0]) return;
    if (!payload_field(payload, size, 1, cls, sizeof(cls)) || !is_npc_classname(cls)) return;
    payload_field(payload, size, 3, num_s, sizeof(num_s));
    payload_field(payload, size, 4, seq, sizeof(seq));
    payload_field(payload, size, 5, act, sizeof(act));

    const uint32_t handle = static_cast<uint32_t>(std::strtoul(handle_s, nullptr, 10));
    if (handle == BLSE_NO_ENTITY) return;
    const int32_t idx = static_cast<int32_t>(handle & 0x1fffu);
    if (idx <= 1) return;

    const KnockAnim anim = classify_knock_anim(act, seq);
    auto it = g_knockbacks.find(idx);
    if (it != g_knockbacks.end() && it->second.handle != handle) {
        g_knockbacks.erase(it);
        it = g_knockbacks.end();
    }
    const int sequence = std::atoi(num_s);

    switch (anim) {
    case KnockAnim::Flying:
        if (it == g_knockbacks.end() || it->second.down) { // a new flight, or hit again while lying / getting up
            KnockbackState k;
            k.handle = handle;
            k.kind = jr::KnockbackKind::Flight;
            k.start_time = g_game_time;
            g_knockbacks[idx] = k;
            dispatch_knockback_start(make_knockback_event(idx, handle), k.kind);
        }
        return;
    case KnockAnim::Land:
        if (it != g_knockbacks.end()) set_knockback_down(idx, it->second, sequence, guess_down_duration(anim, seq));
        return;
    case KnockAnim::Knockdown: {
        KnockbackState k;
        k.handle = handle;
        k.kind = jr::KnockbackKind::Knockdown;
        KnockbackState& kept = (g_knockbacks[idx] = k);
        dispatch_knockback_start(make_knockback_event(idx, handle), k.kind);
        set_knockback_down(idx, kept, sequence, guess_down_duration(anim, seq));
        return;
    }
    case KnockAnim::GetUp:
        if (it != g_knockbacks.end() && it->second.kind == jr::KnockbackKind::Stagger) return; // ours
        break;
    case KnockAnim::Stagger:
    case KnockAnim::HeavyStagger: {
        // The NPC stays on its feet: the game's stagger (with the hit reaction on top) is the reaction. Opt-in: make it
        // a knockdown with the game's own get-up animation, started at the next frame (never inside the game's think).
        const int need = (anim == KnockAnim::HeavyStagger) ? 1 : 2;
        auto bumped = g_bumped_until.find(idx);
        const bool ours = bumped != g_bumped_until.end() && g_game_time < bumped->second; // a bump's stumble stays one
        if (!ours && g_stagger_knockdowns >= need && it == g_knockbacks.end() && g_pending_staggers.size() < 8) {
            PendingStagger p;
            p.ev = make_knockback_event(idx, handle);
            p.sequence = (icontains(act, "FORWARD") || icontains(seq, "front")) ? "getup_front" : "getup_back";
            g_pending_staggers.push_back(p);
            return;
        }
        break;
    }
    case KnockAnim::None:
        break;
    }

    // While BLSE settles the NPC into our own get-up, the game may start another animation that never shows.
    if (it != g_knockbacks.end() && it->second.kind == jr::KnockbackKind::Stagger &&
        (!it->second.down || g_game_time - it->second.down_start < 0.35)) {
        return;
    }
    // v0.8.4: do not abort a flying knockback mid-air on a spurious AI/weapon animation while the NPC is still airborne/moving fast.
    if (it != g_knockbacks.end() && it->second.kind == jr::KnockbackKind::Flight && !it->second.down &&
        g_game_time - it->second.start_time < 1.2 && g_host && BLSE_HOST_HAS(g_host, entity_velocity)) {
        float vel[3] = {};
        if (g_host->entity_velocity(g_host->context, handle, vel)) {
            const float spd2 = vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2];
            if (spd2 > 75.0f * 75.0f || std::fabs(vel[2]) > 40.0f) return;
        }
    }
    if (it != g_knockbacks.end()) { // any other animation: the game is done with the knockback
        g_knockbacks.erase(it);
        dispatch_knockback_end(idx);
    }
}

void start_pending_staggers() {
    if (g_pending_staggers.empty()) return;
    std::vector<PendingStagger> list;
    list.swap(g_pending_staggers);
    if (!BLSE_HOST_HAS(g_host, play_animation) || !BLSE_HOST_HAS(g_host, lookup_sequence)) return;
    for (const auto& p : list) {
        const int32_t idx = p.ev.entity_index;
        const uint32_t handle = p.ev.entity_handle;
        if (g_knockbacks.count(idx)) continue;
        const int seq = g_host->lookup_sequence(g_host->context, handle, p.sequence);
        if (seq < 0) continue; // this model has no get-up: leave the game's stagger alone
        KnockbackState k;
        k.handle = handle;
        k.kind = jr::KnockbackKind::Stagger;
        g_knockbacks[idx] = k; // before play_animation: its own anim_started must find it
        if (!g_host->play_animation(g_host->context, handle, p.sequence, kGetupRate, BLSE_ANIM_STILL)) {
            g_knockbacks.erase(idx);
            continue;
        }
        auto it = g_knockbacks.find(idx);
        if (it == g_knockbacks.end()) continue;
        dispatch_knockback_start(p.ev, it->second.kind);
        set_knockback_down(idx, it->second, seq, 1.55f / kGetupRate);
    }
}

// Measures how long the game's landing / get-up animation really takes (its length differs per model and weapon) from two
// samples of its cycle, and tells the screen side once.
void measure_knockbacks() {
    if (g_knockbacks.empty() || !BLSE_HOST_HAS(g_host, animation_state)) return;
    for (auto& kv : g_knockbacks) {
        KnockbackState& k = kv.second;
        if (!k.down || k.measured) continue;
        BLSE_Animation a = {};
        a.struct_size = sizeof(a);
        if (!g_host->animation_state(g_host->context, k.handle, &a) || a.sequence != k.sequence) continue;
        if (k.probe_time < 0.0) {
            k.probe_time = g_game_time;
            k.probe_cycle = a.cycle;
            continue;
        }
        const float dc = a.cycle - k.probe_cycle;
        const double dt = g_game_time - k.probe_time;
        if (dc < 0.06f || dt < 0.05) continue;
        const float duration = static_cast<float>(dt / static_cast<double>(dc));
        k.measured = true;
        if (duration < 0.4f || duration > 8.0f) continue;
        k.down_duration = duration;
        send_knockback_down(kv.first, k, a.cycle * duration);
    }
}

void dispatch_kill_event(const jr::KillEvent& ev) {
    if (g_split_role == BLSE_SPLIT_WORLD) {
        if (BLSE_HOST_HAS(g_host, split_send) && g_host->split_linked(g_host->context)) {
            g_host->split_send(g_host->context, kTopicKill, &ev, sizeof(ev));
        }
    } else {
        g_physics.queue_ragdoll(ev);
    }
}

void dispatch_knockback_start(const jr::KillEvent& ev, jr::KnockbackKind kind) {
    if (g_split_role == BLSE_SPLIT_WORLD) {
        if (BLSE_HOST_HAS(g_host, split_send) && g_host->split_linked(g_host->context)) {
            jr::KnockbackStart ks;
            ks.ev = ev;
            ks.kind = static_cast<std::uint8_t>(kind);
            g_host->split_send(g_host->context, kTopicKnockbackStart, &ks, sizeof(ks));
        }
    } else {
        g_physics.start_knockback(ev, kind);
    }
}

void dispatch_knockback_down(const jr::KnockbackDown& down) {
    if (g_split_role == BLSE_SPLIT_WORLD) {
        if (BLSE_HOST_HAS(g_host, split_send) && g_host->split_linked(g_host->context)) {
            g_host->split_send(g_host->context, kTopicKnockbackDown, &down, sizeof(down));
        }
    } else {
        g_physics.knockback_down(down, g_game_time);
    }
}

void dispatch_knockback_end(int32_t entity_index) {
    if (g_split_role == BLSE_SPLIT_WORLD) {
        if (BLSE_HOST_HAS(g_host, split_send) && g_host->split_linked(g_host->context)) {
            g_host->split_send(g_host->context, kTopicKnockbackEnd, &entity_index, sizeof(entity_index));
        }
    } else {
        g_physics.end_knockback(entity_index);
    }
}

void dispatch_hit_flinch(const jr::KillEvent& ev) {
    if (g_split_role == BLSE_SPLIT_WORLD) {
        if (BLSE_HOST_HAS(g_host, split_send) && g_host->split_linked(g_host->context)) {
            g_host->split_send(g_host->context, kTopicHitFlinch, &ev, sizeof(ev));
        }
    } else {
        g_physics.trigger_hit_flinch(ev);
    }
}

void dispatch_blast(const BlastMsg& b) {
    if (g_split_role == BLSE_SPLIT_WORLD) {
        if (BLSE_HOST_HAS(g_host, split_send) && g_host->split_linked(g_host->context)) {
            g_host->split_send(g_host->context, kTopicBlast, &b, sizeof(b));
        }
    } else if (g_pending_blasts.size() < 8) {
        g_pending_blasts.push_back(b);
    }
}

void dispatch_corpse_hit(const jr::KillEvent& ev) {
    if (g_split_role == BLSE_SPLIT_WORLD) {
        if (BLSE_HOST_HAS(g_host, split_send) && g_host->split_linked(g_host->context)) {
            g_host->split_send(g_host->context, kTopicCorpseHit, &ev, sizeof(ev));
        }
    } else if (g_pending_corpse_hits.size() < 16) {
        g_pending_corpse_hits.push_back(ev);
    }
}

void dispatch_player_attack(const PlayerAttackMsg& a) {
    if (g_split_role == BLSE_SPLIT_WORLD) {
        if (BLSE_HOST_HAS(g_host, split_send) && g_host->split_linked(g_host->context)) {
            g_host->split_send(g_host->context, kTopicPlayerAttack, &a, sizeof(a));
        }
    } else if (g_pending_attacks.size() < 16) {
        g_pending_attacks.push_back(a);
    }
}

// blse.attack (world / single): kind, attacker class, attacker name, attacker handle, weapon class, shots.
void BLSE_CALL on_attack(const char*, const void* payload, size_t size, void*) {
    if (!g_enabled) return;
    char kind[16], cls[64], handle_s[32], weapon[64], shots_s[16];
    if (!payload_field(payload, size, 0, kind, sizeof(kind))) return;
    payload_field(payload, size, 1, cls, sizeof(cls));
    payload_field(payload, size, 3, handle_s, sizeof(handle_s));
    payload_field(payload, size, 4, weapon, sizeof(weapon));
    payload_field(payload, size, 5, shots_s, sizeof(shots_s));
    const uint32_t handle = handle_s[0] ? static_cast<uint32_t>(std::strtoul(handle_s, nullptr, 10)) : BLSE_NO_ENTITY;
    if (!is_player_handle(handle) && _stricmp(cls, "player") != 0) return; // NPCs' attacks reach corpses as damage
    PlayerAttackMsg a;
    a.ranged = (_stricmp(kind, "ranged") == 0) ? 1 : 0;
    const int shots = std::atoi(shots_s);
    a.shots = static_cast<std::uint16_t>(std::clamp(shots, 1, 32));
    auto pot = g_potence_level.find(1);
    a.potence = static_cast<std::uint8_t>(pot != g_potence_level.end() ? std::clamp(pot->second, 0, 10) : 0);
    std::snprintf(a.weapon, sizeof(a.weapon), "%s", weapon);
    dispatch_player_attack(a);
}

void dispatch_bump(const BumpMsg& b) {
    if (g_split_role == BLSE_SPLIT_WORLD) {
        if (BLSE_HOST_HAS(g_host, split_send) && g_host->split_linked(g_host->context)) {
            g_host->split_send(g_host->context, kTopicBump, &b, sizeof(b));
        }
    } else if (g_pending_bumps.size() < 8) {
        g_pending_bumps.push_back(b);
    }
}

// ---- v0.7.0: sprinting into NPCs (World/Single process: where the NPCs, their AI and the player's velocity are) ----
void reset_bump_state() {
    g_sprint.reset();
    g_approach.reset();
    g_bump_cooldowns.clear();
    g_bumped_until.clear();
    g_knock.reset();
    g_knock_checked = false;
    g_player_celerity = 0;
    g_runscale = 1.0f;
    g_last_bump_debug_time = -1e9;
    for (int k = 0; k < 4; ++k) { g_act_small[k] = -2; g_act_normal[k] = -2; }
    g_act_small_low = -2;
}

int activity_once(int& slot, const char* name) {
    if (slot == -2) slot = BLSE_HOST_HAS(g_host, activity_id) ? g_host->activity_id(g_host->context, name) : -1;
    return slot;
}

// The game's standing stumble in the push direction (seen from the NPC); falls back to directions the model has.
// (v0.8.2: `dir` is already jr::stumble_direction's choice: a small stumble back plays the longer back-and-sideways clip.)
bool start_game_stumble(void* npc, jr::BumpDir dir, bool heavy) {
    static const char* const kSmall[4] = {"ACT_KNOCKBACK_SMALL_HIGH_FORWARD", "ACT_KNOCKBACK_SMALL_HIGH_BACK",
                                          "ACT_KNOCKBACK_SMALL_HIGH_LEFT", "ACT_KNOCKBACK_SMALL_HIGH_RIGHT"};
    static const char* const kNormal[4] = {"ACT_KNOCKBACK_NORMAL_HIGH_FORWARD", "ACT_KNOCKBACK_NORMAL_HIGH_BACK",
                                           "ACT_KNOCKBACK_NORMAL_HIGH_LEFT", "ACT_KNOCKBACK_NORMAL_HIGH_RIGHT"};
    const int d = static_cast<int>(dir);
    int tries[4];
    int n = 0;
    if (heavy) tries[n++] = activity_once(g_act_normal[d], kNormal[d]);
    tries[n++] = activity_once(g_act_small[d], kSmall[d]);
    tries[n++] = activity_once(g_act_small[1], kSmall[1]); // back
    tries[n++] = activity_once(g_act_small_low, "ACT_KNOCKBACK_SMALL_LOW_BACK");
    for (int i = 0; i < n; ++i) {
        if (tries[i] < 0) continue;
        bool started = false;
        if (!g_knock.start(npc, tries[i], started)) return false; // the call itself failed: stop trying
        if (started) return true;
    }
    return false;
}

// A knockdown flies with the game's knockback: its ragdoll takes the push from this remembered hit.
void remember_bump_hit(uint32_t handle, const jr::BumpDecision& d) {
    RecentHit& h = g_recent_hits[g_recent_hit_cursor++ % kHitHistorySize];
    h.victim_handle = handle;
    std::memcpy(h.pos, d.hit_pos, sizeof(h.pos));
    const float f = 25.0f * d.closing; // Source damage force units (apply_hit_impulse takes its square root)
    h.force[0] = d.push[0] * f;
    h.force[1] = d.push[1] * f;
    h.force[2] = 0.15f * f;
    h.damage = 20.0f;
    h.damage_type = 0;
    h.impulse_mult = 1.0f;
    h.hit_kind = static_cast<uint8_t>(jr::HitKind::Generic);
    h.time = now_seconds();
}

void update_npc_bumps(float dt) {
    const jr::NpcBumpConfig& c = g_bump_cfg;
    if (!g_enabled || !c.enabled || !g_host) return;
    if (!BLSE_HOST_HAS(g_host, entity_position) || !BLSE_HOST_HAS(g_host, entity_velocity) ||
        !BLSE_HOST_HAS(g_host, find_entities) || !BLSE_HOST_HAS(g_host, npc_state)) return;
    float ppos[3] = {}, pvel[3] = {};
    if (!g_host->entity_position(g_host->context, 1u, ppos) || !g_host->entity_velocity(g_host->context, 1u, pvel)) return;
    for (int k = 0; k < 3; ++k) if (!std::isfinite(ppos[k]) || !std::isfinite(pvel[k])) return;
    // The Sprint mod raises sv_runscale in this process (the world's) while it sprints; read live so short taps never lag.
    g_runscale = 1.0f;
    {
        char buf[32];
        size_t n = 0;
        if (BLSE_HOST_HAS(g_host, cvar_get) && g_host->cvar_get(g_host->context, "sv_runscale", buf, sizeof(buf), &n) && n > 0) {
            const float v = static_cast<float>(std::atof(buf));
            if (std::isfinite(v) && v > 0.0f) g_runscale = v;
        }
    }
    const float speed = std::sqrt(pvel[0] * pvel[0] + pvel[1] * pvel[1]);
    const bool grounded = std::fabs(pvel[2]) < 40.0f;
    const bool sprinting = g_sprint.update(dt, speed, grounded, g_runscale, g_player_celerity, c);
    g_approach.record(g_game_time, ppos, pvel, grounded, sprinting);
    const bool live_ok = grounded && speed >= c.min_speed && (!c.require_sprint || sprinting);
    // BLSE_MSG_GAME_FRAME runs after TryPlayerMove, which clips pvel to 0 against an NPC's solid hull on the contact tick:
    // keep checking nearby NPCs while we still have a recent (< 0.18 s) grounded sprinting sample.
    if (!live_ok && (!grounded || !g_approach.has_recent_sprint(g_game_time, c))) return;

    uint32_t hs[8] = {};
    size_t count = 0;
    const unsigned flags = BLSE_FIND_CHARACTERS | BLSE_FIND_ALIVE | BLSE_FIND_NO_PLAYER;
    const float search_r = std::max(c.contact_distance, 52.0f) + 24.0f;
    if (!g_host->find_entities(g_host->context, ppos, search_r, "npc_*", flags, hs, 8, &count) || count == 0) return;
    if (!g_knock_checked) {
        g_knock_checked = true;
        if (!g_knock.init()) logf("npc bump: vampire.dll StartKnockback not recognized: bumped NPCs only flinch");
    }
    const auto pot = g_potence_level.find(1);
    for (size_t i = 0; i < std::min<size_t>(count, 8); ++i) {
        const uint32_t h = hs[i];
        if (h == BLSE_NO_ENTITY || g_dead_handles.count(h)) continue;
        const int32_t idx = static_cast<int32_t>(h & 0x1fffu);
        if (idx <= 1 || g_knockbacks.count(idx)) continue;
        if (!g_bump_cooldowns.ready(h, g_game_time, c)) continue;
        jr::BumpInput in;
        std::memcpy(in.player_pos, ppos, sizeof(ppos));
        if (!g_host->entity_position(g_host->context, h, in.npc_pos)) continue;
        g_host->entity_velocity(g_host->context, h, in.npc_vel);
        float eff_vel[3] = {};
        bool eff_sprint = false;
        if (!g_approach.best_approach(g_game_time, ppos, pvel, grounded, sprinting, in.npc_pos, in.npc_vel, c, eff_vel, eff_sprint)) continue;
        if (c.require_sprint && !eff_sprint) continue;
        std::memcpy(in.player_vel, eff_vel, sizeof(eff_vel));
        void* npc = g_knock.ready() ? g_knock.entity(h) : nullptr;
        if (npc) g_knock.yaw(npc, in.npc_yaw);
        in.potence = pot != g_potence_level.end() ? pot->second : 0;
        in.celerity = g_player_celerity;
        jr::BumpDecision d = jr::decide_bump(c, in);
        if (d.reaction == jr::BumpReaction::None) {
            if (g_debug_level > 0 && g_game_time - g_last_bump_debug_time >= 0.5) {
                const float ddx = in.npc_pos[0] - ppos[0], ddy = in.npc_pos[1] - ppos[1];
                const float dist = std::sqrt(ddx * ddx + ddy * ddy);
                if (dist <= 54.0f) {
                    g_last_bump_debug_time = g_game_time;
                    logf("bump skip: npc %d dist=%.1f dz=%.1f cur_spd=%.0f eff_vel=(%.0f,%.0f) runscale=%.2f",
                         idx, dist, in.npc_pos[2] - ppos[2], speed, eff_vel[0], eff_vel[1], g_runscale);
                }
            }
            continue;
        }
        // Safety: alive, not talking, not in a scene, not fighting (unless asked), not sitting / already stumbling.
        const int st = g_host->npc_state(g_host->context, h);
        if (!jr::npc_state_bumpable(st, c.bump_combat)) {
            if (g_debug_level > 0 && g_game_time - g_last_bump_debug_time >= 0.5) {
                g_last_bump_debug_time = g_game_time;
                logf("bump skip: npc %d state=%d", idx, st);
            }
            continue;
        }
        if (npc) {
            char cls[64];
            g_knock.classname(npc, cls);
            if (jr::bump_class_excluded(cls, c.exclude)) {
                if (g_debug_level > 0 && g_game_time - g_last_bump_debug_time >= 0.5) {
                    g_last_bump_debug_time = g_game_time;
                    logf("bump skip: npc %d class=%s excluded", idx, cls);
                }
                continue;
            }
        }
        if (BLSE_HOST_HAS(g_host, animation_state)) {
            BLSE_Animation a = {};
            a.struct_size = sizeof(a);
            if (g_host->animation_state(g_host->context, h, &a)) {
                a.name[sizeof(a.name) - 1] = 0;
                a.activity_name[sizeof(a.activity_name) - 1] = 0;
                if (a.held || jr::npc_pose_blocks_bump(a.name, a.activity_name)) {
                    if (g_debug_level > 0 && g_game_time - g_last_bump_debug_time >= 0.5) {
                        g_last_bump_debug_time = g_game_time;
                        logf("bump skip: npc %d held=%d seq='%s' act='%s'", idx, a.held ? 1 : 0, a.name, a.activity_name);
                    }
                    continue;
                }
            }
        }
        // The reaction in the world.
        g_bumped_until[idx] = g_game_time + 2.5;
        if (d.reaction == jr::BumpReaction::Knockdown) {
            remember_bump_hit(h, d);
            const float sp = std::min(d.closing, 420.0f);
            const float v[3] = {d.push[0] * sp, d.push[1] * sp, 150.0f};
            g_bumped_until.erase(idx); // a real knockdown: the usual knockback handling applies
            if (!BLSE_HOST_HAS(g_host, push_entity) || !g_host->push_entity(g_host->context, h, v, 0)) {
                d.reaction = jr::BumpReaction::Stagger;
                g_bumped_until[idx] = g_game_time + 2.5;
            }
        }
        if (d.reaction == jr::BumpReaction::Stumble || d.reaction == jr::BumpReaction::Stagger) {
            const bool heavy = d.reaction == jr::BumpReaction::Stagger;
            static unsigned tie = 0;
            const jr::BumpDir clip = jr::stumble_direction(d, in.npc_yaw, in.npc_pos, heavy, c.side_back_stumbles, (++tie & 1u) != 0);
            if (!npc || !start_game_stumble(npc, clip, heavy)) d.reaction = jr::BumpReaction::Brush;
        }
        g_bump_cooldowns.mark(h, g_game_time);
        ++g_bumps[static_cast<int>(d.reaction)];
        // The runner loses some speed into the NPC (a brush hardly any).
        if (BLSE_HOST_HAS(g_host, push_entity) && c.player_slowdown > 0.0f) {
            const float k = d.reaction == jr::BumpReaction::Brush ? 0.35f : 1.0f;
            const float brake[3] = {d.player_brake[0] * k, d.player_brake[1] * k, 0.0f};
            if (std::fabs(brake[0]) + std::fabs(brake[1]) > 1.0f) g_host->push_entity(g_host->context, 1u, brake, 1);
        }
        BumpMsg m;
        m.entity_index = idx;
        m.entity_handle = h;
        std::memcpy(m.hit_pos, d.hit_pos, sizeof(m.hit_pos));
        std::memcpy(m.push, d.push, sizeof(m.push));
        m.impulse = d.reaction == jr::BumpReaction::Knockdown ? 0.0f : d.impulse; // a knockdown flies as a knockback
        m.reaction = static_cast<std::uint8_t>(d.reaction);
        dispatch_bump(m);
        if (g_debug_level > 0) {
            static const char* const kNames[5] = {"none", "brush", "stumble", "stagger", "knockdown"};
            logf("bump: %s npc %d at %.0f in/s closing (head-on %.2f, dir %d, run speed %.0f, sprint mod %d, celerity %d)",
                 kNames[static_cast<int>(d.reaction)], idx, d.closing, d.head_on, static_cast<int>(d.dir), g_sprint.run_speed(),
                 g_sprint.sprint_mod() ? 1 : 0, g_player_celerity);
        }
        break; // one NPC a frame
    }
}

void dispatch_remove_event(int32_t entity_index) {
    if (g_split_role == BLSE_SPLIT_WORLD) {
        if (BLSE_HOST_HAS(g_host, split_send) && g_host->split_linked(g_host->context)) {
            g_host->split_send(g_host->context, kTopicRemove, &entity_index, sizeof(entity_index));
        }
    } else {
        g_physics.remove_entity(entity_index);
    }
}

void clear_corpse_state() {
    g_dead_handles.clear();
    g_last_synced_corpse_pos.clear();
    g_cleanup.clear_all_dragging();
    g_last_blast_time = -1.0;
    g_pending_attacks.clear();
    g_pending_blasts.clear();
    g_pending_corpse_hits.clear();
    g_pending_bumps.clear();
    g_have_player_eye = false;
    g_have_player_feet = false;
    g_drag_hold_accum = 0.0f;
    g_drag_attempt_locked = false;
    g_drag_last_sync_time = -1.0;
    g_drag_entity_index = -1;
    g_drag_entity_handle = BLSE_NO_ENTITY;
    g_drag_have_pelvis = false;
    reset_bump_state();
}

void register_cleanup_corpse(uint32_t handle) {
    if (handle == BLSE_NO_ENTITY) return;
    float pos[3] = {};
    const bool have_pos = g_host && BLSE_HOST_HAS(g_host, entity_position) &&
                          g_host->entity_position(g_host->context, handle, pos);
    g_cleanup.register_corpse(handle, have_pos ? pos : nullptr);
}

void BLSE_CALL on_entity_killed(const char*, const void* payload, size_t size, void*) {
    if (!g_enabled) return;
    char victim_cls[64], victim_handle_s[32], damage_s[32], type_s[32];
    if (!payload_field(payload, size, 0, victim_cls, sizeof(victim_cls))) return;
    if (!is_npc_classname(victim_cls)) return;
    if (!payload_field(payload, size, 2, victim_handle_s, sizeof(victim_handle_s)) || !victim_handle_s[0]) return;

    const uint32_t handle = static_cast<uint32_t>(std::strtoul(victim_handle_s, nullptr, 10));
    if (handle == BLSE_NO_ENTITY) return;

    const int32_t idx = static_cast<int32_t>(handle & 0x1fffu);
    g_knockbacks.erase(idx);
    g_last_flinch_time.erase(idx);
    if (g_dead_handles.size() < 4096) g_dead_handles.insert(handle);
    register_cleanup_corpse(handle);
    jr::KillEvent ev;
    ev.entity_index = idx;
    ev.entity_handle = handle;
    if (payload_field(payload, size, 9, damage_s, sizeof(damage_s))) ev.damage = static_cast<float>(std::atof(damage_s));
    if (payload_field(payload, size, 10, type_s, sizeof(type_s))) ev.damage_type = static_cast<uint32_t>(std::strtoul(type_s, nullptr, 10));

    // Match most recent cached hit for exact damage_position, damage_force, and impulse scaling.
    const double now = now_seconds();
    double best_time = -1.0;
    for (const auto& h : g_recent_hits) {
        if (h.victim_handle == handle && (now - h.time) < 0.25 && h.time > best_time) {
            best_time = h.time;
            std::memcpy(ev.hit_pos, h.pos, sizeof(ev.hit_pos));
            std::memcpy(ev.force, h.force, sizeof(ev.force));
            ev.impulse_mult = h.impulse_mult;
            ev.hit_kind = h.hit_kind;
        }
    }
    if (g_debug_level > 0) {
        logf("kill event: %s idx=%d handle=%u dmg=%.1f type=0x%x", victim_cls, idx, handle, ev.damage, ev.damage_type);
    }
    dispatch_kill_event(ev);
}

// ---- World side: BecomeRagdollOnClient hook (catches kills that bypass TakeDamage: stealth kill, feed drain, scripts) ----
bool read_server_ehandle_seh(void* entity, uint32_t& out_handle) {
    out_handle = BLSE_NO_ENTITY;
    if (!entity) return false;
    __try {
        using GetRefEHandleFn = const uint32_t*(__thiscall*)(void*);
        auto* const* vt = *reinterpret_cast<void* const* const*>(entity);
        if (!vt || !vt[1]) return false;
        const uint32_t* h = reinterpret_cast<GetRefEHandleFn>(vt[1])(entity);
        if (!h) return false;
        out_handle = *h;
        return out_handle != BLSE_NO_ENTITY;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

bool read_force_seh(const float* src, float out[3]) {
    if (!src) return false;
    __try {
        float tmp[3];
        std::memcpy(tmp, src, sizeof(tmp));
        if (!std::isfinite(tmp[0]) || !std::isfinite(tmp[1]) || !std::isfinite(tmp[2])) return false;
        std::memcpy(out, tmp, sizeof(tmp));
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

char __fastcall hook_become_ragdoll_on_client(void* entity, void*, const float* force, int bone, char a4) {
    const char ok = g_orig_become_ragdoll ? g_orig_become_ragdoll(entity, force, bone, a4) : 0;
    if (!ok || !g_enabled || !entity) return ok;

    uint32_t handle = BLSE_NO_ENTITY;
    if (!read_server_ehandle_seh(entity, handle)) return ok;
    const int32_t idx = static_cast<int32_t>(handle & 0x1fffu);
    if (idx <= 1 || g_dead_handles.count(handle)) return ok;

    g_knockbacks.erase(idx);
    g_last_flinch_time.erase(idx);
    if (g_dead_handles.size() < 4096) g_dead_handles.insert(handle);
    register_cleanup_corpse(handle);

    jr::KillEvent ev;
    ev.entity_index = idx;
    ev.entity_handle = handle;
    const double now = now_seconds();
    double best_time = -1.0;
    for (const auto& h : g_recent_hits) {
        if (h.victim_handle == handle && (now - h.time) < 0.25 && h.time > best_time) {
            best_time = h.time;
            std::memcpy(ev.hit_pos, h.pos, sizeof(ev.hit_pos));
            std::memcpy(ev.force, h.force, sizeof(ev.force));
            ev.damage = h.damage;
            ev.damage_type = h.damage_type;
            ev.impulse_mult = h.impulse_mult;
            ev.hit_kind = h.hit_kind;
        }
    }
    if (best_time < 0.0) {
        read_force_seh(force, ev.force);
    }
    if (g_debug_level > 0) {
        logf("ragdoll hook: BecomeRagdollOnClient caught idx=%d handle=%u force=(%.0f,%.0f,%.0f)",
             idx, handle, ev.force[0], ev.force[1], ev.force[2]);
    }
    dispatch_kill_event(ev);
    return ok;
}

// ---- World side (v0.8.6): smart corpse cleanup hooks & save persistence ----
bool read_server_curtime_seh(float& out) {
    out = 0.0f;
    if (!g_hooked_vampire_mod) return false;
    __try {
        const auto* base = reinterpret_cast<const unsigned char*>(g_hooked_vampire_mod);
        const auto* globals = *reinterpret_cast<const unsigned char* const*>(base + kRvaGpGlobals);
        if (!globals) return false;
        const float t = *reinterpret_cast<const float*>(globals + 0x0C);
        if (!std::isfinite(t) || t < 0.0f) return false;
        out = t;
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

bool defer_entity_think_seh(void* entity, float delay_s) {
    float curtime = 0.0f;
    if (!entity || !read_server_curtime_seh(curtime)) return false;
    __try {
        *reinterpret_cast<float*>(static_cast<unsigned char*>(entity) + kEntityNextThinkOffset) = curtime + delay_s;
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

// CBaseEntity::SUB_Vanish (vampire.dll+0x2696F0): ONLY called by CBaseCombatCharacter::CreateCorpse.
// Burning vampires use BurnModel + SUB_Remove, so deferring SUB_Vanish never blocks vampire dusting.
void __fastcall hook_sub_vanish(void* entity, void*) {
    if (g_enabled && g_cleanup_cfg.enabled && entity) {
        uint32_t handle = BLSE_NO_ENTITY;
        if (read_server_ehandle_seh(entity, handle)) {
            if (!g_cleanup.is_tracked(handle)) {
                register_cleanup_corpse(handle);
            }
            if (g_cleanup.should_keep(handle, g_cleanup_cfg) && defer_entity_think_seh(entity, 2.0f)) {
                return;
            }
        }
    }
    if (g_orig_sub_vanish) g_orig_sub_vanish(entity);
}

// CBaseEntity::SUB_FadeOut (vampire.dll+0x269960): shared fade-out think; only defer for tracked corpses.
void __fastcall hook_sub_fadeout(void* entity, void*) {
    if (g_enabled && g_cleanup_cfg.enabled && entity) {
        uint32_t handle = BLSE_NO_ENTITY;
        if (read_server_ehandle_seh(entity, handle) &&
            (g_cleanup.is_tracked(handle) || g_dead_handles.count(handle) != 0)) {
            if (!g_cleanup.is_tracked(handle)) {
                register_cleanup_corpse(handle);
            }
            if (g_cleanup.should_keep(handle, g_cleanup_cfg) && defer_entity_think_seh(entity, 2.0f)) {
                return;
            }
        }
    }
    if (g_orig_sub_fadeout) g_orig_sub_fadeout(entity);
}

void save_cleanup_state() {
    if (!g_host || g_split_role == BLSE_SPLIT_SCREEN || !BLSE_HOST_HAS(g_host, save_set)) return;
    const std::string data = g_cleanup.serialize();
    if (!data.empty()) {
        g_host->save_set(g_host->context, kSaveKeyCleanup, data.data(), data.size());
    }
}

void load_cleanup_state() {
    if (!g_host || g_split_role == BLSE_SPLIT_SCREEN || !BLSE_HOST_HAS(g_host, save_get)) return;
    char buf[8192];
    size_t n = 0;
    if (g_host->save_get(g_host->context, kSaveKeyCleanup, buf, sizeof(buf) - 1, &n) && n > 0) {
        buf[std::min(n, sizeof(buf) - 1)] = '\0';
        g_cleanup.deserialize(std::string(buf, std::min(n, sizeof(buf) - 1)));
    }
}

void BLSE_CALL on_before_save(const char*, const void*, size_t, void*) {
    save_cleanup_state();
}

void BLSE_CALL on_game_loaded(const char*, const void*, size_t, void*) {
    load_cleanup_state();
    if (g_level_active && !g_current_map_name.empty()) {
        g_cleanup.on_enter_map(g_current_map_name, g_cleanup_cfg);
    }
}

void BLSE_CALL on_new_game(const char*, const void*, size_t, void*) {
    g_cleanup.reset_all();
    g_last_synced_corpse_pos.clear();
}

void update_corpse_cleanup(float game_dt) {
    if (!g_enabled || !g_level_active || !g_host) return;
    float ppos[3] = {};
    const bool have_player = BLSE_HOST_HAS(g_host, entity_position) &&
                             g_host->entity_position(g_host->context, 1u, ppos);
    g_cleanup.tick(game_dt, have_player ? ppos : nullptr, g_cleanup_cfg);
}

void handle_corpse_pos_msg(const CorpsePosMsg& m) {
    if (!g_enabled || !g_level_active || !g_host) return;
    uint32_t handle = m.entity_handle;
    if (handle == BLSE_NO_ENTITY && m.entity_index > 1) {
        const uint32_t want_idx = static_cast<uint32_t>(m.entity_index);
        for (uint32_t h : g_dead_handles) {
            if ((h & 0x1fffu) == want_idx) { handle = h; break; }
        }
    }
    if (handle == BLSE_NO_ENTITY) return;
    if (!std::isfinite(m.pos[0]) || !std::isfinite(m.pos[1]) || !std::isfinite(m.pos[2])) return;

    g_cleanup.update_corpse_position(handle, m.pos, m.dragging != 0);

    bool should_teleport = (m.dragging == 0);
    auto it = g_last_synced_corpse_pos.find(handle);
    if (it == g_last_synced_corpse_pos.end()) {
        should_teleport = true;
    } else if (!should_teleport) {
        const float dx = m.pos[0] - it->second[0];
        const float dy = m.pos[1] - it->second[1];
        const float dz = m.pos[2] - it->second[2];
        if (dx * dx + dy * dy + dz * dz > 16.0f * 16.0f) should_teleport = true;
    }
    if (should_teleport && BLSE_HOST_HAS(g_host, teleport_entity)) {
        g_host->teleport_entity(g_host->context, handle, m.pos, nullptr);
        g_last_synced_corpse_pos[handle] = {m.pos[0], m.pos[1], m.pos[2]};
    }
}

void BLSE_CALL on_split_corpse_pos(const char*, const void* payload, size_t size, void*) {
    if (!payload || size != sizeof(CorpsePosMsg)) return;
    CorpsePosMsg m;
    std::memcpy(&m, payload, sizeof(m));
    handle_corpse_pos_msg(m);
}

void dispatch_corpse_pos(const CorpsePosMsg& m) {
    if (g_split_role == BLSE_SPLIT_SCREEN) {
        if (BLSE_HOST_HAS(g_host, split_send) && g_host->split_linked(g_host->context)) {
            g_host->split_send(g_host->context, kTopicCorpsePos, &m, sizeof(m));
        }
    } else if (g_split_role == BLSE_SPLIT_NONE) {
        handle_corpse_pos_msg(m);
    }
}

void ensure_world_ragdoll_hook() {
    if (!g_host || g_split_role == BLSE_SPLIT_SCREEN || !BLSE_HOST_HAS(g_host, hook_function)) return;
    HMODULE vamp = GetModuleHandleW(L"vampire.dll");
    if (!vamp) return;
    if (vamp != g_hooked_vampire_mod) {
        g_hooked_become_ragdoll = false;
        g_orig_become_ragdoll = nullptr;
        g_hooked_sub_vanish = false;
        g_orig_sub_vanish = nullptr;
        g_hooked_sub_fadeout = false;
        g_orig_sub_fadeout = nullptr;
        g_hooked_vampire_mod = vamp;
    }
    auto* base = reinterpret_cast<unsigned char*>(vamp);
    if (!g_hooked_become_ragdoll) {
        // CBaseAnimating::BecomeRagdollOnClient (vampire.dll+0x90180): push esi; mov esi, ecx; test esi, esi; push edi
        static const unsigned char kExpectedBecome[6] = {0x56, 0x8B, 0xF1, 0x85, 0xF6, 0x57};
        void* orig = nullptr;
        const int rc = g_host->hook_function(
            g_host->context,
            base + kRvaBecomeRagdollOnClient,
            kExpectedBecome, sizeof(kExpectedBecome),
            reinterpret_cast<void*>(&hook_become_ragdoll_on_client),
            &orig);
        if (rc == BLSE_HOOK_OK && orig) {
            g_orig_become_ragdoll = reinterpret_cast<BecomeRagdollOnClientFn>(orig);
            g_hooked_become_ragdoll = true;
            logf("hooked CBaseAnimating::BecomeRagdollOnClient");
        } else {
            logf("BecomeRagdollOnClient hook skipped (rc=%d)", rc);
        }
    }
    if (!g_hooked_sub_vanish) {
        // CBaseEntity::SUB_Vanish (vampire.dll+0x2696F0): push ebx; push esi; push edi; mov edi, ecx
        static const unsigned char kExpectedVanish[5] = {0x53, 0x56, 0x57, 0x8B, 0xF9};
        void* orig = nullptr;
        const int rc = g_host->hook_function(
            g_host->context,
            base + kRvaSubVanish,
            kExpectedVanish, sizeof(kExpectedVanish),
            reinterpret_cast<void*>(&hook_sub_vanish),
            &orig);
        if (rc == BLSE_HOOK_OK && orig) {
            g_orig_sub_vanish = reinterpret_cast<SubThinkFn>(orig);
            g_hooked_sub_vanish = true;
            logf("hooked CBaseEntity::SUB_Vanish");
        } else {
            logf("SUB_Vanish hook skipped (rc=%d)", rc);
        }
    }
    if (!g_hooked_sub_fadeout) {
        // CBaseEntity::SUB_FadeOut (vampire.dll+0x269960): mov al, [ecx+1A3h]
        static const unsigned char kExpectedFadeOut[6] = {0x8A, 0x81, 0xA3, 0x01, 0x00, 0x00};
        void* orig = nullptr;
        const int rc = g_host->hook_function(
            g_host->context,
            base + kRvaSubFadeOut,
            kExpectedFadeOut, sizeof(kExpectedFadeOut),
            reinterpret_cast<void*>(&hook_sub_fadeout),
            &orig);
        if (rc == BLSE_HOOK_OK && orig) {
            g_orig_sub_fadeout = reinterpret_cast<SubThinkFn>(orig);
            g_hooked_sub_fadeout = true;
            logf("hooked CBaseEntity::SUB_FadeOut");
        } else {
            logf("SUB_FadeOut hook skipped (rc=%d)", rc);
        }
    }
}

void BLSE_CALL on_entity_removed(const char*, const void* payload, size_t size, void*) {
    char handle_s[32];
    if (!payload_field(payload, size, 2, handle_s, sizeof(handle_s)) || !handle_s[0]) return;
    const uint32_t handle = static_cast<uint32_t>(std::strtoul(handle_s, nullptr, 10));
    if (handle == BLSE_NO_ENTITY) return;
    const int32_t idx = static_cast<int32_t>(handle & 0x1fffu);
    g_potence_level.erase(idx);
    g_knockbacks.erase(idx);
    g_last_flinch_time.erase(idx);
    g_bumped_until.erase(idx);
    g_dead_handles.erase(handle);
    g_cleanup.remove_corpse(handle);
    g_last_synced_corpse_pos.erase(handle);
    dispatch_remove_event(idx);
}

// ---- Screen side: Process Split IPC receivers, level lifecycle, bone callback ----
void BLSE_CALL on_split_kill(const char*, const void* payload, size_t size, void*) {
    if (!g_enabled || !payload || size != sizeof(jr::KillEvent)) return;
    jr::KillEvent ev;
    std::memcpy(&ev, payload, sizeof(ev));
    if (g_debug_level > 0) logf("kill recv: idx=%d handle=%u dmg=%.1f", ev.entity_index, ev.entity_handle, ev.damage);
    g_physics.queue_ragdoll(ev);
}

void BLSE_CALL on_split_knockback_start(const char*, const void* payload, size_t size, void*) {
    if (!g_enabled || !payload || size != sizeof(jr::KnockbackStart)) return;
    jr::KnockbackStart ks;
    std::memcpy(&ks, payload, sizeof(ks));
    const std::uint8_t kind = std::min<std::uint8_t>(ks.kind, static_cast<std::uint8_t>(jr::KnockbackKind::Stagger));
    g_physics.start_knockback(ks.ev, static_cast<jr::KnockbackKind>(kind));
}

void BLSE_CALL on_split_knockback_down(const char*, const void* payload, size_t size, void*) {
    if (!g_enabled || !payload || size != sizeof(jr::KnockbackDown)) return;
    jr::KnockbackDown d;
    std::memcpy(&d, payload, sizeof(d));
    g_physics.knockback_down(d, g_game_time);
}

void BLSE_CALL on_split_knockback_end(const char*, const void* payload, size_t size, void*) {
    if (!payload || size != sizeof(int32_t)) return;
    int32_t idx = -1;
    std::memcpy(&idx, payload, sizeof(idx));
    g_physics.end_knockback(idx);
}

void BLSE_CALL on_split_hit_flinch(const char*, const void* payload, size_t size, void*) {
    if (!g_enabled || !payload || size != sizeof(jr::KillEvent)) return;
    jr::KillEvent ev;
    std::memcpy(&ev, payload, sizeof(ev));
    g_physics.trigger_hit_flinch(ev);
}

void BLSE_CALL on_split_remove(const char*, const void* payload, size_t size, void*) {
    if (!payload || size != sizeof(int32_t)) return;
    int32_t idx = -1;
    std::memcpy(&idx, payload, sizeof(idx));
    g_physics.remove_entity(idx);
}

void BLSE_CALL on_split_player_attack(const char*, const void* payload, size_t size, void*) {
    if (!g_enabled || !payload || size != sizeof(PlayerAttackMsg) || g_pending_attacks.size() >= 16) return;
    PlayerAttackMsg a;
    std::memcpy(&a, payload, sizeof(a));
    a.weapon[sizeof(a.weapon) - 1] = '\0';
    g_pending_attacks.push_back(a);
}

void BLSE_CALL on_split_blast(const char*, const void* payload, size_t size, void*) {
    if (!g_enabled || !payload || size != sizeof(BlastMsg) || g_pending_blasts.size() >= 8) return;
    BlastMsg b;
    std::memcpy(&b, payload, sizeof(b));
    g_pending_blasts.push_back(b);
}

void BLSE_CALL on_split_corpse_hit(const char*, const void* payload, size_t size, void*) {
    if (!g_enabled || !payload || size != sizeof(jr::KillEvent) || g_pending_corpse_hits.size() >= 16) return;
    jr::KillEvent ev;
    std::memcpy(&ev, payload, sizeof(ev));
    g_pending_corpse_hits.push_back(ev);
}

// ---- Screen/Single: the player's body, corpse hits, impact sounds (every game frame, around the physics step) ----
bool camera_first_person() {
    int third = -1, fov = 0;
    return BLSE_HOST_HAS(g_host, camera_get) && g_host->camera_get(g_host->context, &third, &fov) && third == 0;
}

// The player's feet and height from client.dll's own player entity (index 1; live predicted m_vecOrigin +0x254), else
// from the first-person camera. In first person both must agree tightly, or the camera wins.
void update_player_proxy() {
    jr::PlayerProxy p;
    g_have_player_eye = false;
    float cam[3] = {}, ang[3] = {};
    const bool cam_ok = BLSE_HOST_HAS(g_host, camera_view) && g_host->camera_view(g_host->context, cam, ang);
    const bool first = cam_ok && camera_first_person();
    float o[3], mn[3], mx[3], view_z = 0.0f;
    if (jr::read_local_player(o, mn, mx, &view_z)) {
        const bool sane_height = mx[2] >= 24.0f && mx[2] <= 96.0f;
        const float dx = cam[0] - o[0], dy = cam[1] - o[1], dz = cam[2] - o[2];
        const bool agrees = !first || (dx * dx + dy * dy < 24.0f * 24.0f && dz > 8.0f && dz < 96.0f);
        if (agrees) {
            p.valid = true;
            std::memcpy(p.origin, o, sizeof(o));
            p.height = sane_height ? mx[2] : (view_z > 0.0f ? std::clamp(view_z + 8.0f, 32.0f, 72.0f) : 72.0f);
        }
    }
    if (!p.valid && first) {
        const float eye_off = (view_z > 0.0f) ? view_z : 64.0f;
        p.valid = true;
        p.origin[0] = cam[0]; p.origin[1] = cam[1]; p.origin[2] = cam[2] - eye_off;
        p.height = std::clamp(eye_off + 8.0f, 36.0f, 72.0f);
    }
    if (p.valid) {
        g_have_player_eye = true;
        g_have_player_feet = true;
        std::memcpy(g_player_feet, p.origin, sizeof(g_player_feet));
        if (first) {
            std::memcpy(g_player_eye, cam, sizeof(cam));
        } else {
            g_player_eye[0] = p.origin[0]; g_player_eye[1] = p.origin[1]; g_player_eye[2] = p.origin[2] + p.height - 8.0f;
        }
    } else {
        g_have_player_feet = false;
    }
    g_physics.set_player(p);
}

// ---- v0.8.6: Hold-E Skyrim-style corpse dragging (Screen/Single process) ----
bool is_drag_key_held() {
    if (!g_host || g_drag_key.empty()) return false;
    if (g_drag_key[0] == '+') {
        if (!BLSE_HOST_HAS(g_host, control_state)) return false;
        return g_host->control_state(g_host->context, g_drag_key.c_str()) == 1;
    }
    if (!BLSE_HOST_HAS(g_host, key_state)) return false;
    return g_host->key_state(g_host->context, g_drag_key.c_str()) == 1;
}

bool any_menu_open() {
    if (!g_host || !BLSE_HOST_HAS(g_host, open_menus)) return false;
    char buf[64];
    size_t n = 0;
    return g_host->open_menus(g_host->context, buf, sizeof(buf), &n) && n > 0;
}

bool player_using_world_entity() {
    if (!g_host || g_split_role == BLSE_SPLIT_SCREEN || !BLSE_HOST_HAS(g_host, player_target)) return false;
    char buf[128];
    size_t n = 0;
    return g_host->player_target(g_host->context, 1, buf, sizeof(buf), &n) && n > 0;
}

bool compute_drag_aim(float out_eye[3], float out_dir[3], float out_feet[3]) {
    float cam[3] = {}, ang[3] = {};
    if (!g_host || !BLSE_HOST_HAS(g_host, camera_view) || !g_host->camera_view(g_host->context, cam, ang)) return false;
    constexpr float kDeg2Rad = 3.14159265358979323846f / 180.0f;
    const float sp = std::sin(ang[0] * kDeg2Rad), cp = std::cos(ang[0] * kDeg2Rad);
    const float sy = std::sin(ang[1] * kDeg2Rad), cy = std::cos(ang[1] * kDeg2Rad);
    out_dir[0] = cp * cy; out_dir[1] = cp * sy; out_dir[2] = -sp;

    if (g_have_player_eye && !camera_first_person()) {
        std::memcpy(out_eye, g_player_eye, 3 * sizeof(float));
        const float ax = cam[0] + out_dir[0] * 110.0f - g_player_eye[0];
        const float ay = cam[1] + out_dir[1] * 110.0f - g_player_eye[1];
        const float az = cam[2] + out_dir[2] * 110.0f - g_player_eye[2];
        const float al = std::sqrt(ax * ax + ay * ay + az * az);
        if (std::isfinite(al) && al > 1.0f) {
            out_dir[0] = ax / al; out_dir[1] = ay / al; out_dir[2] = az / al;
        }
    } else {
        std::memcpy(out_eye, cam, 3 * sizeof(float));
    }

    if (g_have_player_feet) {
        std::memcpy(out_feet, g_player_feet, 3 * sizeof(float));
    } else {
        out_feet[0] = out_eye[0];
        out_feet[1] = out_eye[1];
        out_feet[2] = out_eye[2] - 64.0f;
    }
    return true;
}

void release_active_drag(bool send_sync) {
    const bool was_dragging = g_physics.is_dragging_corpse();
    g_physics.stop_drag_corpse();
    if (send_sync && (was_dragging || g_drag_entity_index > 1) && g_drag_have_pelvis) {
        CorpsePosMsg m;
        m.entity_index = g_drag_entity_index;
        m.entity_handle = g_drag_entity_handle;
        std::memcpy(m.pos, g_drag_last_pelvis, sizeof(m.pos));
        m.dragging = 0;
        dispatch_corpse_pos(m);
    }
    g_drag_entity_index = -1;
    g_drag_entity_handle = BLSE_NO_ENTITY;
    g_drag_have_pelvis = false;
    g_drag_last_sync_time = -1.0;
}

void update_corpse_drag(float game_dt) {
    if (!g_enabled || !g_level_active || !g_physics.tuning().corpse.drag_corpses || any_menu_open()) {
        if (g_physics.is_dragging_corpse()) release_active_drag(true);
        g_drag_hold_accum = 0.0f;
        g_drag_attempt_locked = false;
        return;
    }

    const bool held = is_drag_key_held();
    if (!held) {
        if (g_physics.is_dragging_corpse()) {
            if (g_debug_level > 0) logf("corpse drag: released entity %d", g_drag_entity_index);
            release_active_drag(true);
        }
        g_drag_hold_accum = 0.0f;
        g_drag_attempt_locked = false;
        return;
    }

    float eye[3] = {}, dir[3] = {}, feet[3] = {};
    if (!compute_drag_aim(eye, dir, feet)) return;

    if (g_physics.is_dragging_corpse()) {
        jr::DragTargetInfo info;
        if (g_physics.update_drag_corpse(eye, dir, feet, &info)) {
            g_drag_entity_index = info.entity_index;
            g_drag_entity_handle = info.entity_handle;
            std::memcpy(g_drag_last_pelvis, info.pelvis_pos, sizeof(g_drag_last_pelvis));
            g_drag_have_pelvis = true;
            if (g_drag_last_sync_time < 0.0 || g_game_time - g_drag_last_sync_time >= 0.20) {
                g_drag_last_sync_time = g_game_time;
                CorpsePosMsg m;
                m.entity_index = info.entity_index;
                m.entity_handle = info.entity_handle;
                std::memcpy(m.pos, info.pelvis_pos, sizeof(m.pos));
                m.dragging = 1;
                dispatch_corpse_pos(m);
            }
        } else {
            if (g_debug_level > 0) logf("corpse drag: auto-released entity %d", g_drag_entity_index);
            release_active_drag(true);
            g_drag_attempt_locked = true; // wait until key is released before grabbing again
        }
        return;
    }

    if (g_drag_attempt_locked || player_using_world_entity()) return;
    g_drag_hold_accum += std::max(game_dt, 0.0f);
    if (g_drag_hold_accum < g_physics.tuning().corpse.drag_hold_time) return;

    jr::DragTargetInfo info;
    if (g_physics.start_drag_corpse(eye, dir, feet, &info)) {
        g_drag_entity_index = info.entity_index;
        g_drag_entity_handle = info.entity_handle;
        std::memcpy(g_drag_last_pelvis, info.pelvis_pos, sizeof(g_drag_last_pelvis));
        g_drag_have_pelvis = true;
        g_drag_last_sync_time = g_game_time;
        CorpsePosMsg m;
        m.entity_index = info.entity_index;
        m.entity_handle = info.entity_handle;
        std::memcpy(m.pos, info.pelvis_pos, sizeof(m.pos));
        m.dragging = 1;
        dispatch_corpse_pos(m);
        if (BLSE_HOST_HAS(g_host, play_sound_at) && !g_soft_sounds.empty()) {
            g_host->play_sound_at(g_host->context, g_soft_sounds[0].c_str(), info.grab_pos, 0.35f, 95, g_sound_attenuation);
            ++g_sounds_played;
        }
        if (g_debug_level > 0) {
            logf("corpse drag: grabbed entity %d (handle %u) part %d", info.entity_index, info.entity_handle, info.part);
        }
    }
}

void handle_player_attack(const PlayerAttackMsg& a) {
    float org[3] = {}, ang[3] = {};
    if (!BLSE_HOST_HAS(g_host, camera_view) || !g_host->camera_view(g_host->context, org, ang)) return;
    constexpr float kDeg2Rad = 3.14159265358979323846f / 180.0f;
    const float sp = std::sin(ang[0] * kDeg2Rad), cp = std::cos(ang[0] * kDeg2Rad);
    const float sy = std::sin(ang[1] * kDeg2Rad), cy = std::cos(ang[1] * kDeg2Rad);
    jr::CorpseAttack ca;
    std::memcpy(ca.origin, org, sizeof(org));
    ca.dir[0] = cp * cy; ca.dir[1] = cp * sy; ca.dir[2] = -sp;
    ca.shots = a.shots;
    if (a.ranged) {
        const int w = jr::classify_corpse_weapon(a.weapon);
        if (w == 2) return; // flames, thrown things: no bullet to push with
        ca.kind = (w == 1) ? jr::HitKind::Shotgun : jr::HitKind::Bullet;
        // v0.7.1: third person: the shot starts where the camera ray passes the player (nothing behind the player counts).
        if (g_have_player_eye && !camera_first_person()) {
            std::memcpy(ca.shooter_eye, g_player_eye, sizeof(g_player_eye));
            ca.has_shooter_eye = true;
        }
    } else {
        ca.kind = a.potence > 0 ? jr::HitKind::Potence : jr::HitKind::Melee;
        ca.mult = 1.0f + g_impulse_cfg.potence_per_level * static_cast<float>(a.potence);
        if (g_have_player_eye) {
            std::memcpy(ca.melee_origin, g_player_eye, sizeof(g_player_eye));
            ca.has_melee_origin = true;
            // In third person the camera sits behind and above the player: project its aim point ~120 in ahead and aim from the eyes.
            if (!camera_first_person()) {
                const float ax = org[0] + ca.dir[0] * 120.0f - g_player_eye[0];
                const float ay = org[1] + ca.dir[1] * 120.0f - g_player_eye[1];
                const float az = org[2] + ca.dir[2] * 120.0f - g_player_eye[2];
                const float al = std::sqrt(ax * ax + ay * ay + az * az);
                if (std::isfinite(al) && al > 1.0f) {
                    ca.dir[0] = ax / al; ca.dir[1] = ay / al; ca.dir[2] = az / al;
                }
            }
        }
    }
    const int n = g_physics.corpse_attack(ca);
    g_corpse_hits += static_cast<unsigned>(n);
    // Every attack is logged at debug 1 (also misses), so the whole path (world event -> screen ray) can be checked in game.
    if (g_debug_level > 0) {
        logf("corpse %s: %d hit(s) (%s, shots %u, potence %u, ragdolls=%u, player_body=%d, from %.0f %.0f %.0f, pitch %.1f yaw %.1f)",
             a.ranged ? "shot" : "strike", n, a.weapon, a.shots, a.potence,
             static_cast<unsigned>(g_physics.active_ragdoll_count()),
             g_physics.player_body_present() ? 1 : 0,
             org[0], org[1], org[2], ang[0], ang[1]);
        // v0.7.1: why a shot missed: the first thing its ray stopped at.
        const jr::ShotTrace& st = g_physics.last_shot_trace();
        if (a.ranged && n == 0 && st.rays > 0) {
            static const char* const kBlocker[] = {"nothing", "world", "door/prop", "live ragdoll", "other"};
            const int bk = (st.blocker >= 0 && st.blocker <= 4) ? st.blocker : 4;
            logf("corpse shot missed: ray from %.0f %.0f %.0f stopped at %s (entity %d) after %.0f in, %d grate(s) passed",
                 st.from[0], st.from[1], st.from[2], kBlocker[bk], st.blocker_entity, st.blocker_dist, st.passed);
        }
    }
}

// v0.7.0: a bumped NPC's body gives way from the contact (live_anim.h) and a soft body thud plays.
void handle_bump(const BumpMsg& b) {
    if (b.impulse > 0.0f && std::isfinite(b.impulse)) {
        jr::KillEvent ev;
        ev.entity_index = b.entity_index;
        ev.entity_handle = b.entity_handle;
        std::memcpy(ev.hit_pos, b.hit_pos, sizeof(ev.hit_pos));
        ev.force[0] = b.push[0] * 1000.0f;
        ev.force[1] = b.push[1] * 1000.0f;
        ev.force[2] = 80.0f; // the shoulder check lifts the chest a little
        ev.damage = b.impulse;
        ev.hit_kind = static_cast<std::uint8_t>(jr::HitKind::Bump);
        ev.bump_reaction = b.reaction;
        g_physics.trigger_hit_flinch(ev);
    }
    if (g_bump_cfg.sound && g_bump_cfg.sound_volume > 0.0f && BLSE_HOST_HAS(g_host, play_sound_at) && !g_soft_sounds.empty()) {
        static unsigned seed = 0x2545F491u;
        seed = seed * 1664525u + 1013904223u;
        const std::string& file = g_soft_sounds[(seed >> 8) % g_soft_sounds.size()];
        const float vol = g_bump_cfg.sound_volume * (b.reaction >= static_cast<std::uint8_t>(jr::BumpReaction::Stagger) ? 1.0f : 0.7f);
        if (g_host->play_sound_at(g_host->context, file.c_str(), b.hit_pos, vol, 96 + static_cast<int>((seed >> 20) % 9u), g_sound_attenuation)) {
            ++g_sounds_played;
        }
    }
}

void BLSE_CALL on_split_bump(const char*, const void* payload, size_t size, void*) {
    if (!g_enabled || !payload || size != sizeof(BumpMsg) || g_pending_bumps.size() >= 8) return;
    BumpMsg b;
    std::memcpy(&b, payload, sizeof(b));
    g_pending_bumps.push_back(b);
}

void process_corpse_events() {
    g_attacks_seen += static_cast<unsigned>(g_pending_attacks.size());
    for (const auto& a : g_pending_attacks) handle_player_attack(a);
    for (const auto& b : g_pending_bumps) handle_bump(b);
    g_pending_bumps.clear();
    for (const auto& b : g_pending_blasts) {
        const int n = g_physics.blast_corpses(b.center, b.mult);
        g_corpse_hits += static_cast<unsigned>(n);
        if (n > 0 && g_debug_level > 0) logf("blast at (%.0f %.0f %.0f): %d corpse(s)", b.center[0], b.center[1], b.center[2], n);
    }
    for (const auto& ev : g_pending_corpse_hits) {
        if (g_physics.hit_corpse_entity(ev)) ++g_corpse_hits;
    }
    g_pending_attacks.clear();
    g_pending_blasts.clear();
    g_pending_corpse_hits.clear();
}

// Sounds found during the step are played now, on the main thread, never from inside Jolt's contact callbacks.
void play_impact_sounds() {
    g_physics.take_impact_sounds(g_sound_scratch);
    if (g_sound_scratch.empty() || !BLSE_HOST_HAS(g_host, play_sound_at)) return;
    for (const auto& s : g_sound_scratch) {
        const std::vector<std::string>* list = s.hard ? &g_hard_sounds : &g_soft_sounds;
        if (list->empty()) list = s.hard ? &g_soft_sounds : &g_hard_sounds;
        if (list->empty()) continue;
        const std::string& file = (*list)[s.variant % list->size()];
        if (g_host->play_sound_at(g_host->context, file.c_str(), s.pos, s.volume, s.pitch, g_sound_attenuation)) ++g_sounds_played;
        if (g_debug_level >= 2) logf("impact %s %.1f m/s vol %.2f pitch %d (entity %d)", file.c_str(), s.speed, s.volume, s.pitch, s.entity_index);
    }
    g_sound_scratch.clear();
}

// v0.8.0: what became of each burning vampire's skeleton (debug >= 1): which ragdoll it follows, or its own.
void log_skeleton_notes() {
    jr::SkeletonNote n;
    while (g_physics.take_skeleton_note(n)) {
        if (g_debug_level <= 0) continue;
        if (n.merge_gap >= 0.0f) {
            logf("vampire skeleton %d: the game's own bones for it were %.1f in from the ragdoll of %d after 0.5 s (%s)",
                 n.skeleton_index, n.merge_gap, n.source_index,
                 n.merge_gap < 1.0f ? "merged with the body's bones" : "a pose of its own: the bone merge did not apply");
        } else if (n.own_ragdoll) {
            logf("vampire skeleton %d: ragdoll of its own (%d bones)", n.skeleton_index, n.total_bones);
        } else if (n.source_index >= 0) {
            logf("vampire skeleton %d: follows the ragdoll of %d (pelvis %.1f in apart, %d of %d bones by name)", n.skeleton_index,
                 n.source_index, n.pelvis_gap, n.mapped_bones, n.total_bones);
        } else {
            logf("vampire skeleton %d: no ragdoll could be made (%d bones)", n.skeleton_index, n.total_bones);
        }
    }
}

void BLSE_CALL on_client_bones(const BLSE_ClientBones* b, void*) {
    if (!g_enabled || !g_level_active || !b || !b->bones || b->bone_count <= 0) return;
    g_physics.on_client_bones(b->entity_index, b->entity_handle, b->client_entity, b->studio_hdr, b->bones, b->bone_count,
                             g_game_time, b->computed_bits);
}

void BLSE_CALL on_level_init(const char*, const void* payload, size_t size, void*) {
    char map[64];
    payload_field(payload, size, 0, map, sizeof(map));
    g_level_active = true;
    g_last_frame_time = now_seconds();
    g_potence_level.clear();
    g_knockbacks.clear();
    g_pending_staggers.clear();
    g_last_flinch_time.clear();
    clear_corpse_state();

    if (g_split_role != BLSE_SPLIT_SCREEN) {
        g_current_map_name = map;
        g_cleanup.on_enter_map(map, g_cleanup_cfg);
        ensure_world_ragdoll_hook();
    }
    if (g_split_role == BLSE_SPLIT_WORLD) return;
    ensure_render_bounds_hooks();
    std::string summary;
    if (g_physics.load_world_for_map(map, summary)) {
        logf("world collision ready (%s)", summary.c_str());
    } else {
        logf("world collision not loaded for '%s': %s", map, summary.c_str());
    }
    sync_debug_draw_callback();
}

void BLSE_CALL on_level_shutdown(const char*, const void*, size_t, void*) {
    if (g_split_role != BLSE_SPLIT_WORLD && g_physics.is_dragging_corpse()) {
        release_active_drag(false);
    }
    if (g_split_role != BLSE_SPLIT_SCREEN) {
        g_cleanup.on_leave_map();
        save_cleanup_state();
        g_current_map_name.clear();
    }
    g_level_active = false;
    g_potence_level.clear();
    g_knockbacks.clear();
    g_pending_staggers.clear();
    g_last_flinch_time.clear();
    clear_corpse_state();
    if (g_split_role != BLSE_SPLIT_WORLD) {
        g_physics.unload_world();
    }
}

void BLSE_CALL on_engine_restart(const char*, const void*, size_t, void*) {
    g_level_active = false;
    g_potence_level.clear();
    g_knockbacks.clear();
    g_pending_staggers.clear();
    g_last_flinch_time.clear();
    clear_corpse_state();
    g_cleanup.reset_all();
    g_current_map_name.clear();
    g_hooked_bounds = false;
    g_hooked_world_bounds = false;
    g_hooked_check_ragdoll_bounds = false;
    g_orig_get_render_bounds = nullptr;
    g_orig_get_render_bounds_worldspace = nullptr;
    g_orig_check_ragdoll_bounds = nullptr;
    g_hooked_client_mod = nullptr;
    g_hooked_become_ragdoll = false;
    g_orig_become_ragdoll = nullptr;
    g_hooked_sub_vanish = false;
    g_orig_sub_vanish = nullptr;
    g_hooked_sub_fadeout = false;
    g_orig_sub_fadeout = nullptr;
    g_hooked_vampire_mod = nullptr;
    if (g_split_role != BLSE_SPLIT_WORLD) {
        g_physics.unload_world();
    }
}

void BLSE_CALL on_game_frame(const char*, const void* payload, size_t size, void*) {
    if (!g_enabled) return;
    const double now = now_seconds();
    const float dt = (g_last_frame_time > 0.0) ? static_cast<float>(now - g_last_frame_time) : 0.0f;
    g_last_frame_time = now;

    // Payload '0' means paused.
    if (size >= 1 && static_cast<const char*>(payload)[0] != '1') return;

    float ts = 1.0f;
    if (BLSE_HOST_HAS(g_host, time_scale_current)) {
        ts = g_host->time_scale_current(g_host->context);
    }
    // The game's own frame time is capped at 0.1 s too, so blends stay in step with its animations.
    const float game_dt = (std::isfinite(ts) && ts > 0.0f && dt > 0.0f) ? std::min(dt * ts, 0.1f) : 0.0f;
    if (game_dt > 0.0f) g_game_time += static_cast<double>(game_dt);

    if (g_split_role != BLSE_SPLIT_SCREEN) {
        start_pending_staggers();
        measure_knockbacks();
        update_npc_bumps(game_dt);
        update_corpse_cleanup(game_dt);
    }
    if (g_split_role == BLSE_SPLIT_WORLD || !g_level_active) return;
    g_physics.sync_client_props(dt * ts);
    update_player_proxy();
    process_corpse_events();
    update_corpse_drag(game_dt);
    g_physics.step(dt, ts);
    play_impact_sounds();
    log_skeleton_notes();
}

// ---- Console commands (BLSE 0.7.2 forwards console commands from screen -> world automatically) ----
void BLSE_CALL cmd_status(int, const char* const*, const char*, void*) {
    const auto& t = g_physics.tuning();
    if (g_split_role == BLSE_SPLIT_WORLD) {
        status_printf("jolt_ragdolls v%s: enabled=%d dead_tracked=%u ragdoll_hook=%d kb=%d flinch=%d stagger=%d\n",
                      kVersion, g_enabled ? 1 : 0, static_cast<unsigned>(g_dead_handles.size()),
                      g_hooked_become_ragdoll ? 1 : 0,
                      t.knockback_ragdolls ? 1 : 0, t.powered_flinches ? 1 : 0, g_stagger_knockdowns);
    }
    if (g_split_role != BLSE_SPLIT_SCREEN) {
        const jr::NpcBumpConfig& b = g_bump_cfg;
        status_printf("  npc bump: enabled=%d require_sprint=%d sprinting=%d sprint_mod=%d runscale=%.2f run_speed=%.0f celerity=%d "
                      "game_stumble=%d | brush=%u stumble=%u stagger=%u knockdown=%u | knockdowns=%d combat=%d\n",
                      b.enabled ? 1 : 0, b.require_sprint ? 1 : 0, g_sprint.sprinting() ? 1 : 0, g_sprint.sprint_mod() ? 1 : 0,
                      g_runscale, g_sprint.run_speed(), g_player_celerity, g_knock.ready() ? 1 : (g_knock_checked ? 0 : -1),
                      g_bumps[1], g_bumps[2], g_bumps[3], g_bumps[4], b.knockdowns, b.bump_combat ? 1 : 0);
        status_printf("  corpse cleanup: enabled=%d hooks=%d/2 map='%s' (%s) tracked=%u counting=%u departed_maps=%u | vicinity=%.0f in delay=%.0f s interior_delay=%.0f s\n",
                      g_cleanup_cfg.enabled ? 1 : 0, (g_hooked_sub_vanish ? 1 : 0) + (g_hooked_sub_fadeout ? 1 : 0),
                      g_cleanup.current_map().c_str(), g_cleanup.current_is_interior() ? "interior" : "exterior",
                      static_cast<unsigned>(g_cleanup.tracked_count()), static_cast<unsigned>(g_cleanup.counting_down_count()),
                      static_cast<unsigned>(g_cleanup.departed_map_count()),
                      g_cleanup_cfg.vicinity_radius, g_cleanup_cfg.cleanup_delay, g_cleanup_cfg.interior_leave_delay);
    }
    if (g_split_role == BLSE_SPLIT_WORLD) return;
    const char* role_name = (g_split_role == BLSE_SPLIT_SCREEN) ? "screen" : "single";
    const int bounds_hooks = (g_hooked_world_bounds ? 1 : 0) + (g_hooked_bounds ? 1 : 0) + (g_hooked_check_ragdoll_bounds ? 1 : 0);
    status_printf("jolt_ragdolls v%s: enabled=%d role=%s init=%d map='%s' world_tris=%u ragdolls=%u props=%u test_boxes=%u debug=%d bounds_hooks=%d/3 ragdoll_hook=%d kb=%d flinch=%d stagger=%d\n",
                  kVersion, g_enabled ? 1 : 0, role_name, g_physics.is_initialized() ? 1 : 0,
                  g_physics.loaded_map().c_str(),
                  static_cast<unsigned>(g_physics.world_triangle_count()),
                  static_cast<unsigned>(g_physics.active_ragdoll_count()),
                  static_cast<unsigned>(g_physics.kinematic_prop_count()),
                  static_cast<unsigned>(g_physics.test_body_count()),
                  g_debug_level, bounds_hooks, g_hooked_become_ragdoll ? 1 : 0,
                  t.knockback_ragdolls ? 1 : 0, t.powered_flinches ? 1 : 0, g_stagger_knockdowns);
    const jr::MapCollisionInfo& mi = g_physics.map_info();
    status_printf("  static collision: world_brushes=%d disps=%d brush_entities=%d static_props=%d/%d (models %d, without collision %d, tris %u)\n",
                  mi.world_brushes, mi.displacements, mi.brush_entities, mi.props.loaded, mi.props.solid, mi.props.models,
                  mi.props.missing, static_cast<unsigned>(mi.props.triangles));
    status_printf("  living: hit_reactions=%d physics=%d (impulse %.1f N*s, tone %.2f) strength=%.2f replace_game_flinch=%d "
                  "smooth_stumbles=%d (%.2f/%.2f s) | watched=%u transitions=%u game_flinches_off=%u | corpse_weight=%.2f "
                  "shudder=%.2f\n",
                  t.powered_flinches ? 1 : 0, t.physical_hits ? 1 : 0, t.hit_rig.impulse, t.hit_rig.tone, t.flinch_strength,
                  t.replace_game_flinch ? 1 : 0, t.smooth_stumbles ? 1 : 0, t.stumble_blend_in, t.stumble_blend_out,
                  static_cast<unsigned>(g_physics.live().size()), g_physics.live().transitions_started(),
                  g_physics.live().flinch_cancels(), t.corpse.weight, t.corpse.shudder);
    status_printf("  hands: wrist_joints=%d hand_relax=%.2f | death_collapse=%d (%.2f s, %.2fx) | airborne=%d (%.2fx, death=%d) | vampire skeletons: enabled=%d following=%u\n",
                  t.ragdoll.wrist_joints ? 1 : 0, t.ragdoll.hand_relax, t.death_collapse ? 1 : 0, t.death_collapse_time,
                  t.death_collapse_strength, t.airborne_reactions ? 1 : 0, t.airborne_strength,
                  t.airborne_on_death ? 1 : 0, t.skeleton_ragdolls ? 1 : 0,
                  static_cast<unsigned>(g_physics.skeleton_link_count()));
    status_printf("  corpses: nudge=%d player_body=%d push_distance=%.0f shoot=%d attacks_seen=%u hits=%u dead_tracked=%u | drag=%d (key=%s hold=%.2f s active=%d) | impact sounds: enabled=%d played=%u soft=%u hard=%u\n",
                  t.corpse.player_nudge ? 1 : 0, g_physics.player_body_present() ? 1 : 0, t.corpse.player_push_distance,
                  t.corpse.shoot_corpses ? 1 : 0, g_attacks_seen, g_corpse_hits, static_cast<unsigned>(g_dead_handles.size()),
                  t.corpse.drag_corpses ? 1 : 0, g_drag_key.c_str(), t.corpse.drag_hold_time, g_physics.is_dragging_corpse() ? 1 : 0,
                  t.impact.enabled ? 1 : 0, g_sounds_played,
                  static_cast<unsigned>(g_soft_sounds.size()), static_cast<unsigned>(g_hard_sounds.size()));
}

void BLSE_CALL cmd_reload(int, const char* const*, const char*, void*) {
    load_config();
    if (g_split_role == BLSE_SPLIT_WORLD) {
        logf("reloaded jolt_ragdolls.ini (npc bump enabled=%d require_sprint=%d knockdowns=%d)",
             g_bump_cfg.enabled ? 1 : 0, g_bump_cfg.require_sprint ? 1 : 0, g_bump_cfg.knockdowns);
        return;
    }
    sync_debug_draw_callback();
    const auto& t = g_physics.tuning();
    con_printf("jolt_reload: reloaded jolt_ragdolls.ini (gravity=%.2f impulse=%.2f damp=%.2f/%.2f joint_fric=%.2f bounds=%d nudge=%d shoot=%d sounds=%d %.1f/%.1f m/s npc_bump=%d)\n",
               t.gravity_scale, t.impulse_scale, t.ragdoll.linear_damping, t.ragdoll.angular_damping,
               t.ragdoll.joint_friction, g_bounds_enabled ? 1 : 0, t.corpse.player_nudge ? 1 : 0,
               t.corpse.shoot_corpses ? 1 : 0, t.impact.enabled ? 1 : 0, t.impact.min_speed, t.impact.hard_speed,
               g_bump_cfg.enabled ? 1 : 0);
    con_printf("  (static props, brush entities and displacements change at the next map load)\n");
}

void BLSE_CALL cmd_debug(int argc, const char* const* argv, const char*, void*) {
    if (argc >= 2) {
        g_debug_level = std::atoi(argv[1]);
    } else {
        g_debug_level = (g_debug_level == 0) ? 1 : 0;
    }
    if (g_split_role == BLSE_SPLIT_WORLD) return; // the world logs its bump decisions at 1 and up
    sync_debug_draw_callback();
    con_printf("jolt_debug = %d (0=off, 1=ragdolls+bounds, 2=+world mesh)\n", g_debug_level);
}

void BLSE_CALL cmd_drop(int, const char* const*, const char*, void*) {
    if (g_split_role == BLSE_SPLIT_WORLD) return;
    float org[3] = {}, ang[3] = {};
    if (!BLSE_HOST_HAS(g_host, camera_view) || !g_host->camera_view(g_host->context, org, ang)) {
        con_printf("jolt_drop: camera_view unavailable.\n");
        return;
    }
    constexpr float kDeg2Rad = 3.14159265358979323846f / 180.0f;
    const float sp = std::sin(ang[0] * kDeg2Rad), cp = std::cos(ang[0] * kDeg2Rad);
    const float sy = std::sin(ang[1] * kDeg2Rad), cy = std::cos(ang[1] * kDeg2Rad);
    const float fwd[3] = {cp * cy, cp * sy, -sp};
    const float spawn[3] = {org[0] + fwd[0] * 48.0f, org[1] + fwd[1] * 48.0f, org[2] + fwd[2] * 48.0f};
    if (g_physics.spawn_test_box(spawn, fwd, 180.0f)) {
        if (g_debug_level == 0) { g_debug_level = 1; sync_debug_draw_callback(); }
        con_printf("jolt_drop: spawned test box (total=%u)\n", static_cast<unsigned>(g_physics.test_body_count()));
    } else {
        con_printf("jolt_drop: failed.\n");
    }
}

void BLSE_CALL cmd_clear(int, const char* const*, const char*, void*) {
    if (g_split_role == BLSE_SPLIT_WORLD) return;
    g_physics.clear_dynamic();
    con_printf("jolt_clear: cleared all ragdolls and test bodies.\n");
}

void BLSE_CALL cmd_ragdoll_target(int, const char* const*, const char*, void*) {
    if (g_split_role == BLSE_SPLIT_SCREEN) {
        if (!BLSE_HOST_HAS(g_host, split_linked) || !g_host->split_linked(g_host->context)) {
            con_printf("jolt_ragdoll_target: world process not linked.\n");
        }
        return;
    }
    if (!BLSE_HOST_HAS(g_host, player_target)) { con_printf("jolt_ragdoll_target: player_target unavailable.\n"); return; }
    char buf[256];
    size_t n = 0;
    if (!g_host->player_target(g_host->context, 3, buf, sizeof(buf), &n) || n == 0) {
        con_printf("jolt_ragdoll_target: no entity under crosshair.\n");
        return;
    }
    char cls[64], name[64], handle_s[32];
    payload_field(buf, n, 0, cls, sizeof(cls));
    payload_field(buf, n, 1, name, sizeof(name));
    payload_field(buf, n, 2, handle_s, sizeof(handle_s));
    const uint32_t handle = static_cast<uint32_t>(std::strtoul(handle_s, nullptr, 10));
    if (handle == BLSE_NO_ENTITY) { con_printf("jolt_ragdoll_target: invalid handle.\n"); return; }

    const int32_t idx = static_cast<int32_t>(handle & 0x1fffu);
    g_knockbacks.erase(idx);
    g_last_flinch_time.erase(idx);
    jr::KillEvent ev;
    ev.entity_index = idx;
    ev.entity_handle = handle;
    ev.damage = 50.0f;
    dispatch_kill_event(ev);
    logf("ragdoll_target: queued %s '%s' (index %d)", cls, name, ev.entity_index);
    con_printf("jolt_ragdoll_target: queued ragdoll for %s '%s' (index %d)\n", cls, name, ev.entity_index);
}

} // namespace

extern "C" BLSE_EXPORT int BLSE_CALL BLSE_PluginLoad(const BLSE_HostAPI* host) {
    if (!host || host->api_version != BLSE_API_VERSION) return 0;
    if (!BLSE_HOST_HAS(host, add_client_bone_callback)) {
        host->log("jolt_ragdolls requires BLSE 0.7.2+ (add_client_bone_callback missing)");
        return 0;
    }

    g_host = host;
    QueryPerformanceFrequency(&g_qpc_freq);
    g_split_role = BLSE_HOST_HAS(host, split_role) ? host->split_role(host->context) : BLSE_SPLIT_NONE;

    load_config();

    // Screen/Single process runs Jolt Physics, renders ragdoll bones, and expands render bounds.
    if (g_split_role != BLSE_SPLIT_WORLD) {
        std::string err;
        if (!g_physics.init(err)) {
            logf("Jolt Physics init failed: %s", err.c_str());
            return 0;
        }
        // Static props' collision models come through the game's own file system (its folders, packs, mod folders).
        if (BLSE_HOST_HAS(host, read_file)) {
            g_physics.set_file_reader([](const std::string& path, std::vector<std::uint8_t>& out) -> bool {
                out.clear();
                if (!g_host || !BLSE_HOST_HAS(g_host, read_file)) return false;
                std::vector<char> buf(256 * 1024);
                size_t n = 0;
                if (!g_host->read_file(g_host->context, path.c_str(), buf.data(), buf.size(), &n)) return false;
                if (n + 1 > buf.size()) {
                    if (n > 4u * 1024u * 1024u) return false;
                    buf.resize(n + 1);
                    size_t again = 0;
                    if (!g_host->read_file(g_host->context, path.c_str(), buf.data(), buf.size(), &again) || again != n) return false;
                }
                const auto* b = reinterpret_cast<const std::uint8_t*>(buf.data());
                out.assign(b, b + n);
                return true;
            });
        }
        // v0.8.1: what the living-character layer asks the engine (hit reactions, smooth stumbles).
        {
            jr::LiveHooks hooks;
            hooks.read_state = [](const void* ent, jr::LiveAnimState& out) { return jr::read_client_anim_state(ent, out); };
            hooks.read_sequence = [](const void* ent, int sequence, jr::LiveSequenceInfo& out) {
                return jr::read_client_sequence_info(ent, sequence, out);
            };
            hooks.cancel_game_flinch = [](void* ent) { jr::cancel_client_game_flinch(ent); };
            g_physics.set_live_hooks(std::move(hooks));
        }
        if (!host->add_client_bone_callback(host->context, on_client_bones, nullptr)) {
            logf("failed to register client bone callback");
            return 0;
        }
        ensure_render_bounds_hooks();
        host->subscribe(host->context, BLSE_MSG_LEVEL_INIT, on_level_init, nullptr);
        host->subscribe(host->context, BLSE_MSG_LEVEL_SHUTDOWN, on_level_shutdown, nullptr);
        host->subscribe(host->context, BLSE_MSG_GAME_FRAME, on_game_frame, nullptr);
        host->subscribe(host->context, BLSE_MSG_ENGINE_RESTART, on_engine_restart, nullptr);
        if (g_split_role == BLSE_SPLIT_SCREEN) {
            host->subscribe(host->context, kTopicKill, on_split_kill, nullptr);
            host->subscribe(host->context, kTopicRemove, on_split_remove, nullptr);
            host->subscribe(host->context, kTopicKnockbackStart, on_split_knockback_start, nullptr);
            host->subscribe(host->context, kTopicKnockbackDown, on_split_knockback_down, nullptr);
            host->subscribe(host->context, kTopicKnockbackEnd, on_split_knockback_end, nullptr);
            host->subscribe(host->context, kTopicHitFlinch, on_split_hit_flinch, nullptr);
            host->subscribe(host->context, kTopicPlayerAttack, on_split_player_attack, nullptr);
            host->subscribe(host->context, kTopicBlast, on_split_blast, nullptr);
            host->subscribe(host->context, kTopicCorpseHit, on_split_corpse_hit, nullptr);
            host->subscribe(host->context, kTopicBump, on_split_bump, nullptr);
        }
        sync_debug_draw_callback();
    }

    // World/Single process tracks disciplines (Potence), knockback animations, damage hits, kills, and entity removals.
    if (g_split_role != BLSE_SPLIT_SCREEN) {
        ensure_world_ragdoll_hook();
        if (BLSE_HOST_HAS(host, add_damage_filter)) {
            host->add_damage_filter(host->context, on_damage_filter, nullptr);
        }
        host->subscribe(host->context, BLSE_MSG_DISCIPLINE_ACTIVATED, on_discipline_activated, nullptr);
        host->subscribe(host->context, BLSE_MSG_DISCIPLINE_ENDED, on_discipline_ended, nullptr);
        host->subscribe(host->context, BLSE_MSG_ANIM_STARTED, on_anim_started, nullptr);
        host->subscribe(host->context, BLSE_MSG_ENTITY_KILLED, on_entity_killed, nullptr);
        host->subscribe(host->context, BLSE_MSG_ENTITY_REMOVED, on_entity_removed, nullptr);
        host->subscribe(host->context, BLSE_MSG_ATTACK, on_attack, nullptr);
        host->subscribe(host->context, BLSE_MSG_BEFORE_SAVE, on_before_save, nullptr);
        host->subscribe(host->context, BLSE_MSG_GAME_LOADED, on_game_loaded, nullptr);
        host->subscribe(host->context, BLSE_MSG_NEW_GAME, on_new_game, nullptr);
        if (g_split_role == BLSE_SPLIT_WORLD) {
            host->subscribe(host->context, kTopicCorpsePos, on_split_corpse_pos, nullptr);
            host->subscribe(host->context, BLSE_MSG_LEVEL_INIT, on_level_init, nullptr);
            host->subscribe(host->context, BLSE_MSG_LEVEL_SHUTDOWN, on_level_shutdown, nullptr);
            host->subscribe(host->context, BLSE_MSG_ENGINE_RESTART, on_engine_restart, nullptr);
            host->subscribe(host->context, BLSE_MSG_GAME_FRAME, on_game_frame, nullptr);
        }
    }

    if (BLSE_HOST_HAS(host, add_command)) {
        host->add_command(host->context, "jolt_status", "Show Jolt Ragdolls status.", cmd_status, nullptr);
        host->add_command(host->context, "jolt_reload", "Reload jolt_ragdolls.ini settings.", cmd_reload, nullptr);
        host->add_command(host->context, "jolt_debug", "Toggle Jolt wireframe overlay (0/1/2).", cmd_debug, nullptr);
        host->add_command(host->context, "jolt_drop", "Drop a test physics box in front of the camera.", cmd_drop, nullptr);
        host->add_command(host->context, "jolt_clear", "Clear all active ragdolls and test bodies.", cmd_clear, nullptr);
        host->add_command(host->context, "jolt_ragdoll_target", "Ragdoll the entity under the crosshair.", cmd_ragdoll_target, nullptr);
    }

    logf("loaded v%s (role=%d, enabled=%d, bounds_hooks=%d, ragdoll_hook=%d, npc_bump=%d)",
         kVersion, g_split_role, g_enabled ? 1 : 0,
         (g_hooked_world_bounds ? 1 : 0) + (g_hooked_bounds ? 1 : 0) + (g_hooked_check_ragdoll_bounds ? 1 : 0),
         g_hooked_become_ragdoll ? 1 : 0,
         g_bump_cfg.enabled ? 1 : 0);
    return 1;
}
