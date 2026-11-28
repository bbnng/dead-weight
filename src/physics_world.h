#pragma once

#include "bsp_world.h"
#include "client_props.h"
#include "game_files.h"
#include "live_anim.h"
#include "math_util.h"
#include "studio_ragdoll.h"
#include <Jolt/Jolt.h>
#include <Jolt/Core/JobSystemSingleThreaded.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyID.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Ragdoll/Ragdoll.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace jr {

enum class HitKind : std::uint8_t {
    Generic = 0,
    Bullet  = 1,
    Shotgun = 2,
    Melee   = 3,
    Blast   = 4,
    Potence = 5,
    Bump    = 6, // v0.7.0: the player ran into a live NPC (KillEvent::damage carries the impulse in N*s)
};

struct KillEvent {
    std::int32_t entity_index = -1;
    std::uint32_t entity_handle = 0xFFFFFFFFu;
    float hit_pos[3] = {};    // Source units
    float force[3] = {};      // Source force vector
    float damage = 0.0f;
    std::uint32_t damage_type = 0;
    float impulse_mult = 1.0f;
    std::uint8_t hit_kind = 0; // HitKind
    std::uint8_t bump_reaction = 0; // HitKind::Bump: the BumpReaction (npc_bump.h) the run-in got
    std::uint8_t pad_[2] = {};
};

// What knocked the NPC off its feet (decided in the world process from the game's own animation).
enum class KnockbackKind : std::uint8_t {
    Flight    = 0, // ACT_KNOCKBACK_FLYING_INTO_* -> _IDLE -> _LAND: the server entity really flies and lands
    Knockdown = 1, // one sequence with the fall, the lying and the get-up (knockback_biguppercut*)
    Stagger   = 2, // opt-in: a standing stagger turned into a knockdown with the game's getup_front/getup_back
};

struct KnockbackStart {
    KillEvent ev;
    std::uint8_t kind = 0; // KnockbackKind
    std::uint8_t pad_[3] = {};
};

// The game's animation that contains the get-up has started (duration / elapsed in game seconds).
struct KnockbackDown {
    std::int32_t entity_index = -1;
    std::uint32_t entity_handle = 0xFFFFFFFFu;
    float duration = 0.0f;
    float elapsed = 0.0f;
};

// v0.6.0: dead bodies the player can walk into, shoot, hit and blow up.
struct CorpseTuning {
    bool player_nudge = true;            // the player's body pushes corpses aside
    bool nudge_knockdowns = false;       // ... and live NPCs lying after a knockdown
    float player_nudge_max_speed = 4.0f; // m/s: the player's body never pushes faster (Celerity, sprinting)
    float player_radius = 14.0f;         // inches
    float player_lift = 0.5f;            // inches between the feet and the bottom of the player's body
    // v0.7.0: how far (inches) the player may shove a body's center of mass in one go before wading through it; the
    // allowance comes back at half that many inches a second while the player does not push it.
    float player_push_distance = 30.0f;
    // v0.8.1: how heavy a dead body feels to walk into (1 = default; 2 = half as easy to move).
    float weight = 1.0f;
    bool shoot_corpses = true;
    // v0.8.1: a shot gives about the same momentum whatever it strikes, so how far a part goes depends on how much it has
    // to move: a hand or forearm is whipped away, the chest and hips only take a heavy jolt (see kick_corpse_part).
    float bullet_impulse = 10.0f;        // N*s per bullet
    float shotgun_impulse = 32.0f;       // N*s for all pellets of one shot together
    float melee_impulse = 32.0f;         // N*s per swing (times the Potence bonus)
    float melee_range = 84.0f;           // inches from the eyes
    float min_kick = 0.25f;              // m/s: the struck part moves at least this fast
    float max_kick = 6.0f;               // m/s: one shot or swing never makes the struck part faster than this
    float shudder = 1.0f;                // the visible tremor of a body struck in the trunk or head (0 = off)
    float shot_radius = 5.5f;            // inches: a shot that grazes a limb still catches it (not through walls)
    float melee_cone = 45.0f;            // degrees: a swing strikes the body part nearest the aim within this cone
    float blast_impulse = 260.0f;        // N*s on a whole body at the center of an explosion
    float blast_radius = 192.0f;         // inches
    float max_speed = 12.0f;             // m/s: no part of a corpse moves faster after a hit
    // v0.8.6: Skyrim-style body dragging (hold E / +use on a corpse to pick up and carry/drag it).
    bool drag_corpses = true;
    float drag_reach = 85.0f;            // inches (~2.15 m): max distance from eye to grab a corpse
    float drag_hold_time = 0.25f;        // seconds to hold the drag key before picking up (preserves tap-E)
    float drag_strength = 1.0f;          // pull strength multiplier (0.25..3.0)
    float drag_max_speed = 3.2f;         // m/s: max body speed while being dragged
    float drag_break_distance = 115.0f;  // inches: auto-release if body snags farther than this from hand target
};

struct ImpactSoundTuning {
    bool enabled = true;
    float min_speed = 2.0f;       // m/s towards the floor or a wall: slower contacts are silent
    float hard_speed = 4.5f;      // m/s: from here on the heavy sound plays
    float volume = 0.8f;          // loudest volume (0..1)
    float cooldown = 0.22f;       // seconds between two sounds of one body
    float global_cooldown = 0.08f;// seconds between any two sounds
    int max_per_frame = 2;
};

// A sound to play (built inside step(), played by the plugin afterwards on the main thread).
struct ImpactSound {
    float pos[3] = {};            // Source units
    float speed = 0.0f;           // m/s
    float volume = 0.0f;
    int pitch = 100;
    bool hard = false;
    std::int32_t entity_index = -1;
    std::uint32_t variant = 0;    // random number: which file of the list
    double time = 0.0;            // simulation seconds
};

// The player's body (screen / single process): feet position and standing height in Source units.
struct PlayerProxy {
    bool valid = false;
    float origin[3] = {};
    float height = 72.0f;
};

// The player swung or fired: what is cast against the corpses.
struct CorpseAttack {
    float origin[3] = {};         // ray start (the camera), Source units
    float dir[3] = {1.0f, 0.0f, 0.0f};
    float melee_origin[3] = {};   // the player's eyes (melee reach is measured from here)
    bool has_melee_origin = false;
    HitKind kind = HitKind::Bullet;
    int shots = 1;
    float mult = 1.0f;            // Potence etc.
    // v0.7.1: the shooter's eyes. In third person the camera sits behind the player: a shot starts where the camera ray
    // passes the player, not at the camera (whatever is between the camera and the player is not in the bullet's way).
    float shooter_eye[3] = {};
    bool has_shooter_eye = false;
};

// v0.7.1: what the last corpse shot ray met first (for the debug log): why a shot missed.
struct ShotTrace {
    enum Blocker : int { None = 0, World = 1, Prop = 2, LiveRagdoll = 3, Other = 4 };
    int rays = 0;            // rays cast for the last attack
    int hits = 0;            // ... that reached a corpse
    int blocker = None;      // first thing a missing ray stopped at
    int blocker_entity = -1; // its entity index (props, ragdolls)
    float blocker_dist = 0.0f; // inches from the ray start
    int passed = 0;          // grates passed and solids the ray started inside
    float from[3] = {};      // where the rays started (Source units)
};

struct CorpseHit {
    std::int32_t entity_index = -1;
    int part = -1;
    float pos[3] = {};
};

// v0.8.6: live state of a dragged corpse (for server PVS teleport & cleanup tracking).
struct DragTargetInfo {
    std::int32_t entity_index = -1;
    std::uint32_t entity_handle = 0xFFFFFFFFu;
    int part = -1;
    float grab_pos[3] = {};
    float pelvis_pos[3] = {};
};

// Test and debug view of a ragdoll.
struct RagdollProbe {
    float center[3] = {};         // center of mass, Source units
    float min_z = 0.0f;           // lowest point of its parts, Source units
    int lowest_part = -1;         // v0.8.0: the part that point belongs to
    float max_speed = 0.0f;       // fastest part, m/s
    bool awake = false;
    int parts = 0;
};

struct PhysicsTuning {
    RagdollTuning ragdoll;
    CorpseTuning corpse;
    ImpactSoundTuning impact;
    float gravity_scale = 1.0f;
    float sleep_time = 0.6f;
    float sleep_velocity = 0.06f;
    float impulse_scale = 1.0f;
    float limb_share = 0.65f;         // fraction of impulse on struck limb; remainder goes to torso
    float upward_lift = 0.12f;        // subtle vertical lift fraction for heavy hits
    float max_initial_speed = 14.0f;  // m/s cap to prevent wall tunneling
    float bounds_padding = 24.0f;     // Source inches added around ragdoll world AABB
    bool include_displacements = true;
    bool include_static_props = true;   // v0.7.0: prop_static (dumpsters, cars, benches) block bodies
    bool include_brush_entities = true; // v0.7.0: static func_lod / func_wall / func_brush block bodies
    bool sync_doors_and_props = true;
    float prop_sync_radius = 512.0f;  // Source inches (~13m) around active ragdolls/test boxes

    // Phase 2: Live knockback & powered hit-reaction ragdolls
    bool knockback_ragdolls = true;
    float knockback_impulse_mult = 1.25f;
    float knockback_follow = 1.0f;       // 0..1: how closely the flying ragdoll follows the game's own flight path
    float knockback_min_time = 0.45f;    // never recover earlier than this after the hit
    float knockback_max_time = 6.0f;     // safety net when the game never reports a landing or an end
    float knockback_blend_time = 0.90f;  // rise-to-pose when there is no get-up animation to blend into
    float getup_start = 0.36f;           // fractions of the game's landing/get-up animation:
    float getup_latest = 0.52f;          //   earliest start (body at rest), latest start (body still moving)
    float getup_blend = 0.30f;           //   length of the ragdoll -> animation blend
    float getup_muscle = 1.0f;           // 0..1: how much strength returns to the lying body before the blend (0 = limp)
    // v0.8.1: living characters (live_anim.h). Hit reactions laid over the game's animation ...
    bool powered_flinches = true;      // on / off
    float flinch_strength = 1.0f;      // 1 = natural
    bool replace_game_flinch = true;   // the game's own flinch (a linear blend to one frozen pose) is switched off
    // v0.8.2: blows move the upper body through a Jolt active ragdoll (hit_rig.h); off: v0.8.1's springs alone.
    bool physical_hits = true;
    HitRigTuning hit_rig;
    // ... and smooth transitions into and out of stumbles, staggers and get-ups.
    bool smooth_stumbles = true;
    float stumble_blend_in = 0.24f;    // seconds
    float stumble_blend_out = 0.55f;   // seconds

    // v0.8.3: active death (dying collapse): brief decaying joint muscle tone on upright kills so NPCs buckle and
    // slump with weight instead of going 100% limp on frame 0 (legs give out first, then spine/head, arms last).
    bool death_collapse = true;
    float death_collapse_time = 0.45f;     // seconds for trunk collapse (legs ~0.35x, arms ~1.35x)
    float death_collapse_strength = 1.0f;  // 0..2 initial muscle tone multiplier

    // v0.8.4: Euphoria-inspired airborne reactions (ArmsWindmill + Pedal while airborne, CatchFall reach before impact,
    // and speed-scaled RollUp tuck on high-speed touchdown before relaxing).
    bool airborne_reactions = true;
    float airborne_strength = 1.0f;        // 0..2 motor strength multiplier
    bool airborne_on_death = true;         // also run briefly on high-speed / elevated lethal launches (never standing kills)

    // v0.8.0: a burning vampire's skeleton (vampire.dll CBaseAnimating::BurnModel spawns a "dynamic_prop" with
    // models/character/npc/common/skeleton/skeleton_male|female.mdl, MOVETYPE_FOLLOW on the dying vampire) falls with the
    // vampire's ragdoll instead of standing upright while it burns away.
    bool skeleton_ragdolls = true;
    std::string skeleton_models = "npc/common/skeleton/skeleton_"; // comma-separated parts of the model names that count
    float skeleton_link_radius = 96.0f;  // inches: how far the skeleton's pelvis may be from the dead vampire's
    float skeleton_link_window = 8.0f;   // seconds after the vampire's death in which its skeleton may appear
    float skeleton_wait = 0.25f;         // seconds a skeleton waits for its vampire's ragdoll before it gets its own
};

// v0.8.0: what happened to a burning vampire's skeleton (offline tests, debug log).
struct SkeletonNote {
    std::int32_t skeleton_index = -1;
    std::int32_t source_index = -1;  // the vampire whose ragdoll it follows (-1: none)
    bool own_ragdoll = false;        // it got a ragdoll of its own
    float pelvis_gap = -1.0f;        // inches between its incoming pelvis and the vampire ragdoll's when linked
    int mapped_bones = 0;            // its bones found by name in the vampire's model
    int total_bones = 0;
    // Once, 0.5 s after it started following: how far the bones the game gave the skeleton were from the vampire's ragdoll
    // (inches). ~0: the game's bone merge copies the body's bones (MOVETYPE_FOLLOW works); large: it stands in its own pose.
    float merge_gap = -1.0f;
};

enum class RagdollMode : std::uint8_t {
    Dead = 0,
    Knockback = 1,
    Recovering = 3,
};

struct DebugLine {
    float x0, y0, z0;
    float x1, y1, z1;
    std::uint32_t color; // D3DCOLOR (0xAARRGGBB)
};

class PhysicsWorld {
public:
    PhysicsWorld();
    ~PhysicsWorld();

    bool init(std::string& err);
    void shutdown();

    bool load_world_for_map(const std::string& map_name, std::string& summary);
    // v0.7.0: where static props' collision models come from (BLSE's read_file in game; the disk in tests).
    void set_file_reader(GameFileReader reader) { file_reader_ = std::move(reader); }
    const MapCollisionInfo& map_info() const { return map_info_; }
    bool load_world_from_triangles(const JPH::TriangleList& tris);
    void unload_world();

    // Advance simulation by real frame dt (seconds), scaled by time_scale.
    void step(float dt_seconds, float time_scale);

    // Sync nearby solid doors/props as kinematic Jolt bodies (also callable directly in offline tests).
    void sync_kinematic_props(const std::vector<KinematicPropDesc>& props, float dt_seconds);
    void sync_client_props(float dt_seconds);
    void clear_kinematic_props();

    // Queue a ragdoll for entity_index (instantiated on next client bone callback so we have live studiohdr + bones).
    void queue_ragdoll(const KillEvent& ev);
    // Phase 2: Live knockback flight & powered hit-reaction flinch.
    void start_knockback(const KillEvent& ev, KnockbackKind kind = KnockbackKind::Flight);
    // The game's landing / get-up animation started (or its timing became known more exactly).
    void knockback_down(const KnockbackDown& down, double now_seconds);
    void end_knockback(std::int32_t entity_index);
    // A hit or a run-in on a living character: it reacts at its next bone pass (live_anim.h).
    void trigger_hit_flinch(const KillEvent& ev);
    // What the engine knows about living characters (animation, position), for the stumble transitions.
    void set_live_hooks(LiveHooks hooks) { live_.set_hooks(std::move(hooks)); }
    const LiveAnimator& live() const { return live_; }
    // Offline tests: a stand-in studiohdr_t pointer for a synthetic model (what on_client_bones is then given).
    void register_model_for_test(const void* studio_hdr, const StudioModelDesc& desc);

    void remove_entity(std::int32_t entity_index);
    // v0.8.0: burning vampires' skeletons (see PhysicsTuning::skeleton_ragdolls).
    std::size_t skeleton_link_count() const { return skeleton_links_.size(); }
    std::int32_t skeleton_source(std::int32_t skeleton_index) const;
    bool take_skeleton_note(SkeletonNote& out);
    void clear_dynamic();

    // Called from BLSE's client bone callback (main thread, inside C_BaseAnimating::SetupBones).
    // now_seconds: game time (stops while paused, follows the time scale). computed_bits: the bones the game built in
    // THIS pass. The client builds bones incrementally (client.dll 0x919c0: a later call in the same frame with a larger
    // mask builds only the missing bones), so every other matrix is what we wrote in an earlier pass, not animation.
    void on_client_bones(
        std::int32_t entity_index,
        std::uint32_t entity_handle,
        void* client_entity,
        const void* studio_hdr,
        float* bones,
        std::int32_t bone_count,
        double now_seconds,
        const std::uint32_t* computed_bits = nullptr);

    // Render bounds anti-culling queries (fast O(N), N <= 32, called from client.dll GetRenderBounds hooks).
    bool get_ragdoll_world_bounds(const void* client_entity, float out_mins[3], float out_maxs[3], bool* out_dead = nullptr) const;
    bool get_ragdoll_local_bounds(const void* client_entity, const float render_origin[3], float out_mins[3], float out_maxs[3], bool* out_dead = nullptr) const;

    // ---- v0.6.0: interactive corpses and impact sounds (screen / single process, main thread) ----
    // Where the player is this frame; the body follows it inside step().
    void set_player(const PlayerProxy& p);
    bool player_body_present() const { return !player_body_.IsInvalid(); }
    // A bullet / pellets / a swing from the camera along the view. Returns how many corpse parts were hit.
    int corpse_attack(const CorpseAttack& a, std::vector<CorpseHit>* hits = nullptr);
    // One ray against the world and the corpses; a corpse part it reaches first gets `impulse` (N*s) at the hit point
    // (at least min_kick, at most max_kick on that part). A ray that passes within shot_radius of a corpse part before it
    // reaches a wall also hits it.
    bool hit_corpse_ray(const float origin[3], const float dir[3], float range, float impulse, CorpseHit* out = nullptr);
    // An explosion: every corpse part within the radius is pushed away. Returns the number of corpses moved.
    int blast_corpses(const float center[3], float magnitude_mult);
    // The game damaged a dead NPC (not the player's own attacks): push its ragdoll like a hit.
    bool hit_corpse_entity(const KillEvent& ev);
    // v0.8.6: Skyrim-style corpse dragging (hold E / +use to pick up and carry/drag a dead body).
    bool start_drag_corpse(const float eye[3], const float dir[3], const float feet[3], DragTargetInfo* out = nullptr);
    bool update_drag_corpse(const float eye[3], const float dir[3], const float feet[3], DragTargetInfo* out = nullptr);
    void stop_drag_corpse();
    bool is_dragging_corpse() const { return drag_.active; }
    // Impact sounds that passed the speed / cooldown gates since the last call.
    void take_impact_sounds(std::vector<ImpactSound>& out);
    // Whether the player's body may push this entity's ragdoll (Dead; lying knockdowns if enabled).
    bool player_can_push(std::int32_t entity_index) const;
    const ShotTrace& last_shot_trace() const { return shot_trace_; }
    bool probe_ragdoll(std::int32_t entity_index, RagdollProbe& out) const;
    bool ragdoll_part_position(std::int32_t entity_index, int part, float out[3]) const;
    double sim_time() const { return sim_time_; }

    // Spawn a test dynamic box (in Source coordinates & forward dir) to verify world collision.
    bool spawn_test_box(const float origin[3], const float forward[3], float speed_source_units);

    // Collect 3D wireframe lines in Source world coordinates for D3D9 debug rendering.
    void collect_debug_lines(const float cam_pos[3], int debug_level, std::vector<DebugLine>& out) const;

    void set_max_ragdolls(int n) { max_ragdolls_ = (n > 0 && n <= 48) ? n : 24; }
    void set_impulse_scale(float s) { tuning_.impulse_scale = (s >= 0.0f && s <= 10.0f) ? s : 1.0f; }
    void apply_tuning(const PhysicsTuning& tuning);
    const PhysicsTuning& tuning() const { return tuning_; }

    // Offline-testable helper: instantiate directly from a StudioModelDesc without a live studiohdr_t.
    bool spawn_ragdoll_for_test(
        std::int32_t entity_index,
        void* client_entity,
        const StudioModelDesc& desc,
        const float* bones,
        const KillEvent& ev,
        double now_seconds,
        RagdollMode mode = RagdollMode::Dead,
        KnockbackKind kind = KnockbackKind::Flight,
        const std::uint32_t* computed_bits = nullptr,
        const float* template_bones = nullptr); // the pose the model's template is built from (default: bones)
    RagdollMode entity_ragdoll_mode(std::int32_t entity_index) const;
    bool entity_collapse_active(std::int32_t entity_index) const;
    // v0.8.4 test probe: 0 = idle, 1 = Windmill+Pedal, 2 = CatchFall, 3 = RollUp.
    int entity_airborne_phase(std::int32_t entity_index) const;
    // Offline tests: an impulse (N*s, Jolt axes = Source axes) on one part's center of mass.
    bool push_part_for_test(std::int32_t entity_index, int part, const float impulse[3]);
    // Offline tests: the joint of `part` with its parent as Jolt sees it: twist, swing about Y and Z (degrees) and its limits.
    bool joint_state_for_test(std::int32_t entity_index, int part, float out_twist_y_z[3], float out_limits[4]) const;
    // Offline tests: the part a studio bone is simulated by in this entity's ragdoll (-1: none / passive).
    int part_for_bone_for_test(std::int32_t entity_index, int studio_bone) const;
    // Offline tests: what the game's last bone passes of a live entity are remembered as (see PoseHistory::built).
    void note_bones_for_test(std::int32_t entity_index, const StudioModelDesc& desc, const float* bones,
                             const std::uint32_t* computed_bits, double now_seconds,
                             std::uint32_t entity_handle = 0xFFFFFFFFu, const void* studio_hdr = nullptr) {
        std::vector<int> parents;
        for (const auto& b : desc.bones) parents.push_back(b.parent);
        note_built_bones(entity_index, entity_handle, studio_hdr, bones, static_cast<int>(desc.bones.size()), computed_bits, parents, now_seconds);
        record_pose_history(entity_index, entity_handle, studio_hdr, bones, static_cast<int>(desc.bones.size()), now_seconds);
    }

    bool is_initialized() const { return initialized_; }
    std::size_t world_triangle_count() const { return world_tri_count_; }
    std::size_t active_ragdoll_count() const { return ragdolls_.size(); }
    std::size_t test_body_count() const { return test_bodies_.size(); }
    std::size_t kinematic_prop_count() const { return kinematic_props_.size(); }
    const std::string& loaded_map() const { return loaded_map_; }

private:
    struct PoseSnapshot {
        double time = 0.0;
        int bone_count = 0;
        std::vector<float> matrices; // 12 * bone_count
    };
    struct PoseHistory {
        std::uint32_t entity_handle = 0xFFFFFFFFu;
        const void* studio_hdr = nullptr;
        PoseSnapshot prev;
        PoseSnapshot curr;
        // v0.7.2: per bone, the last matrix the game really built for it (and its parent's matrix in that pass). The client
        // builds only the bones a pass asks for (hitboxes, attachments, the vertices of the current level of detail): the
        // rest of the array is whatever an older frame left there. A distant NPC's low-detail model has no finger or toe
        // bones, so theirs can be seconds old; a body made from them kept that offset for good (stretched palms and feet).
        std::vector<float> built;        // 24 floats per bone: the bone's matrix, then its parent's
        std::vector<std::uint8_t> built_ok;
    };
    struct ActiveRagdoll {
        std::int32_t entity_index = -1;
        std::uint32_t entity_handle = 0xFFFFFFFFu;
        void* client_entity = nullptr;
        std::shared_ptr<const RagdollTemplate> tmpl;
        JPH::Ref<JPH::Ragdoll> ragdoll;
        std::vector<BoneTRS> child_local; // per studio bone: offset from its anchor part (simulated bones: scale only)
        std::vector<JPH::Quat> helper_rel0; // v0.7.2: per limb helper: the joint's bend (child part in parent part) at spawn
        std::vector<BoneTRS> anim_local;  // per studio bone: the game's animation, relative to the parent bone (roots: world)
        std::vector<BoneTRS> anim_world;  // anim_local composed
        std::vector<BoneTRS> frozen;      // Recovering (full body): the ragdoll's pose when the get-up started
        JPH::Vec3 frozen_vel = JPH::Vec3::sZero(); // pelvis velocity then (inches/s, horizontal), runs out
        std::vector<JPH::Vec3> frozen_spin;        // per part: angular velocity then (rad/s), runs out
        bool in_world = true;             // its bodies are in the physics system
        std::vector<JPH::Vec3> limb_out;  // per part: the horizontal direction a limb is swung out of the floor to
        double limb_time = 0.0;
        std::vector<BlendArc> arcs;       // per studio bone: which way round its blend goes
        std::vector<JPH::RVec3> prev_pos; // per part: transform before the last physics step (render interpolation)
        std::vector<JPH::Quat> prev_rot;
        double spawn_time = 0.0;
        double mode_start_time = -1.0;    // < 0: set on the next bone callback
        double last_seen = 0.0;           // game time of the last bone callback
        float unseen = 0.0f;              // game seconds simulated since then
        float shown_weight = 1.0f;        // ragdoll weight written last
        // Recovery: the animation is turned about the vertical so it lies the way the ragdoll lies, then turns back.
        bool yaw_pending = false;         // measure it at the next write
        float yaw_start = 0.0f;           // radians
        float yaw_duration = 0.0f;
        float yaw_now = 0.0f;
        // Knockback
        KnockbackKind kb_kind = KnockbackKind::Flight;
        bool kb_down = false;
        double kb_down_time = 0.0;
        float kb_down_duration = 0.0f;
        JPH::Vec3 anim_root_pos = JPH::Vec3::sZero(); // animated pelvis (meters)
        JPH::Vec3 anim_root_vel = JPH::Vec3::sZero();
        JPH::Quat anim_torso_rot = JPH::Quat::sIdentity();
        double anim_root_time = -1.0;
        float anim_still = 0.0f;   // how long the animated pelvis has been at rest
        bool motors_on = false;    // wake_ragdoll drives the joints
        bool kb_grounded = false;  // the animation came to rest: stop holding the ragdoll on its flight path
        // A hit while the shown pose is a blend: rebuild the ragdoll from that pose at the next bone callback.
        bool promote = false;
        RagdollMode promote_mode = RagdollMode::Dead;
        KillEvent promote_ev;
        float blend_duration = 0.0f;
        float blend_start_weight = 1.0f;
        bool end_requested = false;
        RagdollMode mode = RagdollMode::Dead;
        JPH::CollisionGroup::GroupID group_id = 0;
        float world_mins[3] = {};
        float world_maxs[3] = {};
        bool bounds_valid = false;
        double last_sound = -1e9;  // sim_time_ of its last impact sound
        double last_hit = -1e9;    // sim_time_ of the last shot / swing / blast on it
        double last_nudge = -1e9;  // sim_time_ of the last player push on it
        // v0.7.0: the player's shove allowance (inches of center-of-mass travel; see CorpseTuning::player_push_distance).
        float shove_left = -1.0f;  // < 0: not set yet (full)
        bool shove_locked = false; // used up: waded through until half of it is back
        bool shove_com_valid = false;
        JPH::Vec3 shove_com = JPH::Vec3::sZero(); // horizontal center of mass after the last substep (inches)
        // v0.7.1: a push stroke starts when the player turns towards the body again (S then W) or comes back after a pause;
        // each new stroke gives back at least half the allowance at once.
        JPH::Vec3 stroke_dir = JPH::Vec3::sZero(); // horizontal direction the player moved in last while in the body
        double still_since = -1.0;                 // sim_time_ the player stopped near the body (< 0: moving)
        bool stroke_fresh = false;                 // a new stroke began and has not reached the body yet
        double impact_time = -1e9;                 // v0.8.1: sim_time_ the legs last met the body anew (the first bump)
        // v0.7.1: dead: since when (sim_time_), whether the trunk joints' relax motors are on, and passive bridge blend (0..1).
        double dead_since = -1.0;
        bool relax_on = false;
        float relax_fade = 0.0f;
        float finger_fade = 0.0f; // v0.8.0: dead: 0 = fingers as at death, 1 = relaxed (RagdollTemplate::fingers)
        // v0.8.3: active death (dying collapse): decaying muscle tone over the first ~0.6 s of an upright death.
        bool collapse_active = false;
        float collapse_scale = 1.0f;
        float collapse_trunk_end = 0.0f;
        int collapse_weak_side = 0; // v0.8.6: 0 = left leg gives out first, 1 = right leg (breaks kneeling symmetry)
        int collapse_style = 0;     // v0.8.6: 0=stiff topple, 1=spin/pivot, 2=forward fold, 3=knee-drop, 4=instant limp
        std::uint32_t collapse_seed = 0; // v0.8.6: per-death per-joint timing & stiffness jitter
        // v0.8.6: upright standing deaths tip cleanly to the floor instead of balancing in a kneeling squat.
        bool born_upright = false;
        bool topple_done = true;
        JPH::Vec3 topple_dir = JPH::Vec3::sZero();
        // v0.8.6: smooth post-drag settling (no torque jump or twitching after release).
        double drag_released_at = -1e9;
        // v0.8.5: final settled floor-rescue check (so no sleeping corpse keeps a limb under a single-sided floor).
        bool floor_checked_asleep = false;
        // v0.8.4: Euphoria-inspired airborne reactions (shock delay -> loose Windmill+Pedal -> soft CatchFall -> limp impact).
        bool air_init = false;
        std::uint32_t air_seed = 0;
        float air_phase_rad = 0.0f;
        float air_freq_mult = 1.0f;
        float air_spin_dir = 1.0f;
        float air_time = 0.0f;
        float air_height = 0.0f;
        float air_catch_blend = 0.0f;
        float air_contact_decay = 1.0f;
        bool air_was_airborne = false;
        bool air_impacted = false;
        float air_impact_time = 0.0f;
        int air_phase = 0; // 0 idle/limp, 1 windmill+pedal, 2 catchfall
        // v0.8.1: dead: the visible tremor of a hit, laid over the ragdoll's bones.
        HitReaction shudder;
        std::vector<ReactHit> shudder_hits;
        double shudder_time = -1.0;
        std::shared_ptr<const ReactRig> shudder_rig;
    };
    // v0.8.0: a burning vampire's skeleton and the dead vampire whose ragdoll it shows.
    struct SkeletonLink {
        std::int32_t index = -1;
        std::uint32_t handle = 0xFFFFFFFFu;
        const void* studio_hdr = nullptr;
        void* client_entity = nullptr;
        std::int32_t source = -1;
        std::uint32_t source_handle = 0xFFFFFFFFu;
        std::vector<int> parents;        // its bones' parents
        std::vector<std::string> names;  // its bones' names, lower case
        std::vector<int> map;            // its bone -> the vampire's bone (-1: rides on its parent)
        std::vector<float> rest_local_pos; // 3 per bone (Source units) for unmapped / unbuilt bones
        std::vector<float> rest_local_rot; // 4 per bone (x y z w)
        std::vector<std::uint8_t> has_rest_local;
        double first_seen = 0.0;         // game time
        float unseen = 0.0f;
        std::vector<float> last_out;     // the pose written last (a seamless start for a ragdoll of its own)
        double linked_at = -1.0;         // game time it started following
        bool merge_checked = false;      // SkeletonNote::merge_gap sent
        bool failed = false;             // own ragdoll creation failed: do not retry in a loop
    };
    struct RecentKill {
        KillEvent ev;
        double time = 0.0; // sim_time_
    };

    class ContactRelay; // JPH::ContactListener (physics_world.cpp)
    struct RawImpact {
        std::int32_t entity_index = -1;
        JPH::RVec3 pos;
        float speed = 0.0f;
    };
    // Per entity index: what the contact listener lets happen (rebuilt before every step / query).
    // kFlagPlayer: the player's body may touch it at all; kFlagPushNow: ... and shove it right now (else it wades through).
    // kFlagLimbsOnly: the shove allowance is used up; the player still swings the light parts (arms, legs, head) aside but
    // walks through the heavy ones (pelvis, chest), so stepping over a body always moves it a little, never carries it.
    enum : std::uint8_t { kFlagSound = 1, kFlagPlayer = 2, kFlagCorpse = 4, kFlagPushNow = 8, kFlagLimbsOnly = 16 };
    static constexpr int kMaxEntities = 8192;
    void refresh_contact_flags();
    std::uint8_t compute_flags(const ActiveRagdoll& r) const;
    void drive_player(int substep, int substeps, float dt);
    void nudge_corpses_under_player(float dt);
    void remove_player_body();
    void process_contacts();
    void clamp_ragdoll_speed(ActiveRagdoll& r, float max_linear, float max_angular);
    JPH::Vec3 ragdoll_com_inches(const ActiveRagdoll& r) const;
    // v0.7.0 corpse hits: find what a shot reaches first (exact ray, then a fat ray up to the first wall).
    struct CorpseRayHit {
        ActiveRagdoll* r = nullptr;
        int part = -1;
        JPH::RVec3 at = JPH::RVec3::sZero();
    };
    bool cast_corpse_ray(const JPH::RVec3& from, const JPH::Vec3& dir_unit, float range_m, CorpseRayHit& out, bool record_trace = true);
    // v0.8.6: Skyrim-style body dragging.
    struct CorpseDragState {
        bool active = false;
        std::int32_t entity_index = -1;
        std::uint32_t entity_handle = 0xFFFFFFFFu;
        int part = -1;
        JPH::Vec3 local_anchor = JPH::Vec3::sZero();
        float hold_dist_m = 1.15f;
        float feet_z_m = 0.0f;
        JPH::RVec3 target_m = JPH::RVec3::sZero();
    };
    JPH::RVec3 clamp_drag_target(const JPH::RVec3& eye_m, const JPH::Vec3& dir_unit, float hold_dist_m, float feet_z_m) const;
    void step_drag_corpse(float dt);
    // v0.7.1: a part pressed against a wall or the floor in the push direction is pushed along it (and up) instead.
    JPH::Vec3 deflect_from_walls(const JPH::BodyID& part, float part_radius, JPH::Vec3 push) const;
    // Pushes one part of a corpse (impulse in N*s, at least min_kick and at most max_dv m/s on that part).
    void kick_corpse_part(ActiveRagdoll& r, int part, JPH::Vec3 dir, float impulse, const JPH::RVec3& at, float max_dv);
    int corpse_melee(const CorpseAttack& a, std::vector<CorpseHit>* hits);
    ActiveRagdoll* ragdoll_of_body(const JPH::BodyID& id, int* part_out);
    std::uint32_t next_random();

    void instantiate_ragdoll_with_template(
        const KillEvent& ev,
        void* client_entity,
        const void* studio_hdr,
        std::shared_ptr<const RagdollTemplate> tmpl,
        const float* bones,
        int bone_count,
        double now_seconds,
        RagdollMode mode,
        KnockbackKind kind = KnockbackKind::Flight,
        const std::uint32_t* computed_bits = nullptr,
        bool allow_collapse = true);
    void instantiate_ragdoll(
        const KillEvent& ev,
        void* client_entity,
        const void* studio_hdr,
        const float* bones,
        int bone_count,
        double now_seconds,
        RagdollMode mode,
        KnockbackKind kind = KnockbackKind::Flight,
        const std::uint32_t* computed_bits = nullptr);
    void apply_hit_impulse(
        const ActiveRagdoll& r,
        const KillEvent& ev,
        float scale_override);
    void disable_ragdoll_motors(ActiveRagdoll& r);
    void step_airborne_reaction(ActiveRagdoll& r, float dt);
    void collapse_dead_ragdoll(ActiveRagdoll& r);
    void prevent_kneeling_balance(ActiveRagdoll& r, float dt);
    void settle_post_drag(ActiveRagdoll& r, float dt);
    void relax_dead_trunk(ActiveRagdoll& r);
    bool is_burn_skeleton(const void* studio_hdr);
    bool drive_burn_skeleton(std::int32_t entity_index, std::uint32_t entity_handle, void* client_entity, const void* studio_hdr,
                             float* bones, int bone_count, double now_seconds, const std::uint32_t* computed_bits);
    bool skeleton_own_ragdoll(SkeletonLink& link, float* bones, int bone_count, double now_seconds, bool from_last,
                              const std::uint32_t* computed_bits);
    const ActiveRagdoll* bounds_owner(const void* client_entity) const;
    std::shared_ptr<const ReactRig> react_rig_for(const void* studio_hdr);
    // The living-character layer (live_anim.h) on this bone pass. True: it changed the bones.
    bool apply_live(std::int32_t entity_index, std::uint32_t entity_handle, void* client_entity, const void* studio_hdr,
                    float* bones, int bone_count, double now_seconds, const std::uint32_t* computed_bits);
    void apply_corpse_shudder(ActiveRagdoll& r, float* bones, int bone_count, double now_seconds);
    void update_anim_pose(ActiveRagdoll& r, const float* bones, int bone_count, const std::uint32_t* computed_bits, double now_seconds);
    void compute_ragdoll_world(const ActiveRagdoll& r, std::vector<BoneTRS>& out) const;
    void write_ragdoll_bones(ActiveRagdoll& r, float* bones, int bone_count, float ragdoll_weight, float limb_weight, bool keep_grounded);
    void begin_recovery(ActiveRagdoll& r, double now_seconds, float duration, float yaw_duration);
    float measure_lying_yaw(const ActiveRagdoll& r, const std::vector<BoneTRS>& rag) const;
    bool is_settled(const ActiveRagdoll& r) const;
    void follow_knockback(ActiveRagdoll& r, float dt);
    void wake_ragdoll(ActiveRagdoll& r);
    void store_previous_transforms();
    void expire_unseen(float dt);
    void record_pose_history(std::int32_t entity_index, std::uint32_t entity_handle, const void* studio_hdr,
                             const float* bones, int bone_count, double now_seconds);
    void note_built_bones(std::int32_t entity_index, std::uint32_t entity_handle, const void* studio_hdr,
                          const float* bones, int bone_count, const std::uint32_t* computed_bits,
                          const std::vector<int>& parents, double now_seconds);
    void resolve_spawn_locals(const RagdollTemplate& t, std::int32_t entity_index, std::uint32_t entity_handle,
                              const void* studio_hdr, const float* bones, int bone_count,
                              const std::uint32_t* computed_bits, std::vector<BoneTRS>& local) const;
    ActiveRagdoll* find_ragdoll(std::int32_t entity_index);
    void remove_ragdoll_at(std::size_t index);
    static void detach(ActiveRagdoll& r);
    void keep_legs_above_ground(ActiveRagdoll& r, const std::vector<BoneTRS>& rag, const std::vector<BoneTRS>& anim,
                                 std::vector<BoneTRS>& out, float w, float ground, float lowered);
    static void attach_passive_bones(const ActiveRagdoll& r, std::vector<BoneTRS>& out);
    void frozen_ragdoll_world(const ActiveRagdoll& r, std::vector<BoneTRS>& out) const;
    void update_ragdoll_bounds(ActiveRagdoll& r);
    void update_all_ragdoll_bounds();
    void rescue_tunneled_limbs();
    void evict_oldest_ragdoll();

    bool initialized_ = false;
    std::unique_ptr<JPH::TempAllocatorImpl> temp_alloc_;
    std::unique_ptr<JPH::JobSystemSingleThreaded> job_system_;
    std::unique_ptr<JPH::BroadPhaseLayerInterface> bp_layer_iface_;
    std::unique_ptr<JPH::ObjectVsBroadPhaseLayerFilter> obj_vs_bp_filter_;
    std::unique_ptr<JPH::ObjectLayerPairFilter> obj_vs_obj_filter_;
    std::unique_ptr<JPH::PhysicsSystem> physics_;

    JPH::BodyID world_body_id_;
    std::size_t world_tri_count_ = 0;
    GameFileReader file_reader_;
    MapCollisionInfo map_info_;
    std::string loaded_map_;
    JPH::TriangleList debug_world_tris_; // retained for jolt_debug 2

    RagdollTemplateCache templates_;
    struct KinematicPropBody {
        JPH::BodyID body_id;
        float half_extents[3] = {}; // Jolt meters
        bool is_door = false;
    };

    std::unordered_map<std::int32_t, PoseHistory> pose_history_;
    std::unordered_map<const void*, std::vector<int>> bone_parents_; // v0.7.2: studiohdr_t* -> parent of every bone
    std::unordered_map<std::int32_t, KillEvent> pending_kills_;
    struct PendingKnockback {
        KillEvent ev;
        KnockbackKind kind = KnockbackKind::Flight;
        bool down = false;
        double down_time = 0.0;
        float down_duration = 0.0f;
        float age = 0.0f;
    };
    std::unordered_map<std::int32_t, PendingKnockback> pending_knockbacks_;
    LiveAnimator live_;                                                        // v0.8.1
    std::unordered_map<const void*, std::shared_ptr<const ReactRig>> react_rigs_; // studiohdr_t* -> rig (null: none)
    std::vector<ActiveRagdoll> ragdolls_;
    std::vector<SkeletonLink> skeleton_links_;                  // v0.8.0
    std::unordered_map<const void*, bool> skeleton_hdr_;        // v0.8.0: studiohdr_t* -> is a burn skeleton
    std::vector<RecentKill> recent_kills_;                      // v0.8.0: kill events of the last seconds (skeleton impulse)
    std::vector<SkeletonNote> skeleton_notes_;                  // v0.8.0
    std::vector<JPH::BodyID> test_bodies_;
    std::unordered_map<std::int32_t, KinematicPropBody> kinematic_props_;
    std::vector<KinematicPropDesc> prop_scan_scratch_;
    std::vector<BoneTRS> rag_scratch_;
    std::vector<BoneTRS> out_scratch_;
    std::vector<BoneTRS> anim_scratch_;
    std::vector<std::uint8_t> done_scratch_;

    float accumulator_ = 0.0f;
    int max_ragdolls_ = 24;
    PhysicsTuning tuning_;
    CorpseDragState drag_;
    JPH::CollisionGroup::GroupID next_group_id_ = 1;

    // v0.6.0: contacts, the player's body, impact sounds.
    std::unique_ptr<ContactRelay> contact_relay_;
    std::vector<std::uint8_t> contact_flags_;     // kMaxEntities
    std::vector<float> contact_limb_kg_;          // kMaxEntities: with kFlagLimbsOnly, the heaviest part still pushed (kg)
    std::vector<std::uint32_t> contact_hand_mask_; // v0.8.0, kMaxEntities: parts (sub-group bits) the player never touches
    std::vector<std::int32_t> flagged_entities_;  // which entries of contact_flags_ are set
    std::mutex contact_mutex_;                    // the listener may run on Jolt's job threads
    std::vector<RawImpact> raw_impacts_;
    std::vector<std::int32_t> player_touched_;   // shoved this substep
    std::vector<std::int32_t> player_overlap_;   // touched or overlapped (also while wading through)
    std::vector<RawImpact> raw_scratch_;
    std::vector<std::int32_t> touched_scratch_;
    std::vector<std::int32_t> overlap_scratch_;
    std::vector<ImpactSound> impact_sounds_;
    int sounds_this_frame_ = 0;
    double last_global_sound_ = -1e9;
    double sim_time_ = 0.0;
    std::uint32_t rng_ = 0x9E3779B9u;
    PlayerProxy player_target_;
    JPH::BodyID player_body_;
    JPH::RVec3 player_from_ = JPH::RVec3::sZero(); // body center when the frame's substeps began
    JPH::Vec3 player_move_vel_ = JPH::Vec3::sZero(); // horizontal player velocity this substep (m/s)
    ShotTrace shot_trace_;
    float player_half_height_ = 0.0f;              // meters, of the current cylinder
    float player_radius_m_ = 0.0f;
};

} // namespace jr
