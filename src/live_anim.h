#pragma once

// What a LIVING character's body does on top of the game's animation (the plugin hands in what the engine knows through
// LiveHooks; nothing here calls the engine).
//
// 1. Hit reactions (HitReaction). v0.8.2: a bullet, pellet, blade or fist moves the upper body through a real Jolt active
//    ragdoll (hit_rig.h): the impulse lands on the struck part, that part and its neighbours lose muscle tone for a moment
//    and regain it smoothly, and the momentum runs through the shoulder, spine, neck and arms with their real masses. The
//    hips and legs keep v0.8.1's damped springs: the pelvis shifts and dips over feet that stay planted (two-bone leg IK).
//    A run-in (Push) and a corpse's tremor (Shudder) are the v0.8.1 springs alone. At rest the pose is exactly the game's.
// 2. Stumble transitions (LiveAnimator): the game snaps into every knockback animation (all of them carry the studio
//    "snap" flag, so its own crossfade is skipped) and blends out in 0.2 s. The last shown pose keeps moving for a moment
//    and fades into the new animation instead. v0.8.2: the fade holds the old pose where it was IN THE WORLD, so the
//    entity's own jerk (a knockback's extracted root motion moves it 20 in within two frames) is blended too.
// 3. The game's own flinch (vampire.dll CBaseCombatCharacter::DamageFlinch -> AddFlinch: ACT_HIT_TORSO / ACT_HIT_HEAD, a
//    one-frame pose faded in over 0.1 s and out over 0.3 s through three networked client "pulse" layers) is switched
//    off on every bone pass of a character this file reacts for, so it never shows, however late our own hit arrives.
//
// Positions are Source units (inches), Z up. Game bone matrices: matrix3x4_t[bone_count].

#include "math_util.h"
#include "studio_ragdoll.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace jr {

class HitRig;

// ---- The joints a reaction moves ----
enum ReactJoint : int {
    kJointPelvis = 0, kJointSpine, kJointSpine1, kJointSpine2, kJointNeck, kJointHead,
    kJointClavL, kJointClavR, kJointUpperArmL, kJointUpperArmR, kJointForearmL, kJointForearmR, kJointHandL, kJointHandR,
    kJointThighL, kJointThighR, kJointCalfL, kJointCalfR,
    kReactJoints
};

struct ReactRig {
    int bone_count = 0;
    std::vector<int> parents;
    int joint[kReactJoints] = {};               // studio bone per joint, -1: the model has none
    int foot[2] = {-1, -1};                     // [0] left, [1] right
    std::vector<int> moved[kReactJoints];       // the bones that turn with the joint
    std::vector<int> body;                      // the bones the pelvis carries (moves and tips)
    std::vector<int> foot_bones[2];
    // Skin helper bones at a joint (VTMB's Bip01 Elbow / Wrist / Ankle / Knee): they take half of that joint's turn.
    struct Helper {
        int bone = -1;
        int follows = -1;                       // ReactJoint, or kReactJoints + side for a foot
        float share = 0.5f;
        std::vector<int> moved;
    };
    std::vector<Helper> helpers;
};

// Bip01 humanoids only (pelvis, upper spine, head, arms and legs with feet). False: no reactions for this model.
bool build_react_rig(const std::vector<std::string>& bone_names, const std::vector<int>& parents, ReactRig& out);

// The way the character faces in this pose (turn about Z): forward = (left hip - right hip) x up.
JPH::Quat react_facing(const ReactRig& rig, const std::vector<BoneTRS>& world);

// v0.8.2: the Jolt active ragdoll that carries a hit (hit_rig.h).
struct HitRigTuning {
    float impulse = 42.0f;      // N*s a pistol bullet gives the body (strength 1; upper body is ~42 kg)
    float window = 0.052f;      // seconds the blow is spread over (crisp bullet punch without a jerky corner)
    float tone = 1.0f;          // muscle strength at full tone (scales every motor's frequency)
    float loosen = 0.88f;       // how much tone the struck part loses (0..0.95)
    float hold = 0.11f;         // seconds the lost tone stays lost
    float recover = 0.50f;      // seconds to regain it (smoothly)
    float spine_brace = 0.25f;  // the trunk keeps at least this share of its tone (visibly yields without folding)
};

enum class ReactZone : std::uint8_t { Head = 0, Chest, Gut, ShoulderL, ShoulderR, ArmL, ArmR, LegL, LegR };

enum class ReactStyle : std::uint8_t {
    Shot = 0,    // bullets, pellets, blades, fists: a sharp but smooth jolt
    Push = 1,    // a body running into this one: a longer, heavier shove
    Shudder = 2, // a dead body struck in the trunk or head: a small, quickly dying tremor (no pelvis, no legs)
};

struct ReactHit {
    ReactStyle style = ReactStyle::Shot;
    float point[3] = {};       // where it struck, Source units
    bool has_point = false;
    float dir[3] = {};         // the way the blow travels (any length; zero: from the front)
    float strength = 1.0f;     // 1 = an ordinary pistol hit / sprint bump
};

class HitReaction {
public:
    // Which part of the body a hit at `point` struck, in this pose.
    static ReactZone classify(const ReactRig& rig, const std::vector<BoneTRS>& world, const float point[3], bool has_point);

    // v0.8.2: Shot blows go through the Jolt active ragdoll when `on` (and Jolt is set up); otherwise all springs.
    void set_physics(bool on, const HitRigTuning& tuning) { physics_ = on; phys_tuning_ = tuning; }
    void add(const ReactRig& rig, const std::vector<BoneTRS>& world, const ReactHit& hit);
    void advance(float dt);
    // Lays the reaction over `world` (rig.bone_count bone transforms). plant_feet: keep the feet where they are.
    void apply(const ReactRig& rig, std::vector<BoneTRS>& world, bool plant_feet) const;
    bool active() const { return active_; }
    void clear();
    // Tests: the present turn of a joint in degrees (before the soft limit) and the present pelvis offset in inches.
    float joint_degrees(int joint) const;
    JPH::Vec3 pelvis_offset() const { return move_; }
    // Tests: the active ragdoll under the reaction (null: none now).
    const HitRig* physics_rig() const { return rig_.get(); }
    bool physical() const;

private:
    struct Spring {
        JPH::Vec3 x = JPH::Vec3::sZero(); // turn (rotation vector, radians), in the character's facing frame
        JPH::Vec3 v = JPH::Vec3::sZero();
        float frequency = 10.0f;          // rad/s
        float damping = 0.8f;
    };
    struct Kick {
        int joint = 0;                    // ReactJoint, or -1: the pelvis offset
        JPH::Vec3 dv = JPH::Vec3::sZero();// total change of the spring's speed
        float delay = 0.0f;
        float window = 0.06f;             // the push is spread over this long, so even its onset is smooth
        float age = 0.0f;
    };
    float next_unit(); // -1..1

    Spring joint_[kReactJoints];
    JPH::Vec3 move_ = JPH::Vec3::sZero();
    JPH::Vec3 move_v_ = JPH::Vec3::sZero();
    float move_frequency_ = 9.0f;
    float move_damping_ = 0.85f;
    std::vector<Kick> kicks_;
    float quiet_ = 0.0f;                  // seconds since the last hit
    float accumulator_ = 0.0f;
    bool active_ = false;
    std::uint32_t rng_ = 0x6A09E667u;
    bool physics_ = false;
    HitRigTuning phys_tuning_;
    std::shared_ptr<HitRig> rig_; // (shared only so a HitReaction stays copyable; never shared in practice)
};

// ---- Living characters ----
struct LiveAnimState {
    int sequence = -1;
    float cycle = 0.0f;
    float origin[3] = {};
    float yaw = 0.0f; // degrees
};

struct LiveSequenceInfo {
    std::string name;
    std::string activity;
};

// A stumble, stagger, flinch or get-up animation: transitions into and out of these are smoothed.
bool is_stumble_sequence(const LiveSequenceInfo& s);

struct LiveHooks {
    // The client entity's animation sequence and where it is drawn. Not set / false: transitions are not smoothed.
    std::function<bool(const void* client_entity, LiveAnimState& out)> read_state;
    std::function<bool(const void* client_entity, int sequence, LiveSequenceInfo& out)> read_sequence;
    // Switches off the game's own flinch layers on this entity (its linear in-and-out blend to one frozen pose). Called on
    // every bone pass of a humanoid while replace_game_flinch is on.
    std::function<void(void* client_entity)> cancel_game_flinch;
};

struct LiveTuning {
    float strength = 1.0f;            // hit reactions: 1 = normal
    bool physical_hits = true;        // v0.8.2: blows move the upper body through the Jolt active ragdoll
    HitRigTuning rig;
    bool replace_game_flinch = true;
    bool smooth_stumbles = true;
    float blend_in = 0.24f;           // seconds into a stumble
    float blend_out = 0.55f;          // seconds out of it
};

class LiveAnimator {
public:
    void set_hooks(LiveHooks hooks) { hooks_ = std::move(hooks); }
    LiveTuning tuning;

    // A hit on a living character; used at its next bone pass (dropped if it is not drawn within a third of a second).
    void queue_hit(std::int32_t entity_index, std::uint32_t entity_handle, const ReactHit& hit);
    void drop_queued_hits(std::int32_t entity_index);

    // One bone pass of a living humanoid (client.dll builds bones in several passes: computed_bits says which are fresh
    // animation). Writes the whole pose into `bones` and returns true while a reaction or a transition changes it;
    // otherwise it only watches and leaves `bones` alone.
    bool update(std::int32_t entity_index, std::uint32_t entity_handle, void* client_entity, const void* model_key,
                const std::shared_ptr<const ReactRig>& rig, float* bones, int bone_count, double now_seconds,
                const std::uint32_t* computed_bits);

    void remove(std::int32_t entity_index);
    void expire(float dt);
    void clear();

    bool reacting(std::int32_t entity_index) const;
    bool blending(std::int32_t entity_index) const;
    const HitReaction* reaction_of(std::int32_t entity_index) const;
    std::size_t size() const { return bodies_.size(); }
    unsigned transitions_started() const { return transitions_; }
    unsigned flinch_cancels() const { return flinch_cancels_; }

private:
    struct Shown {
        std::vector<BoneTRS> local; // roots relative to the entity, the others to their parent
        BoneTRS entity;             // where the entity was then
        double time = -1.0;
    };
    struct Body {
        std::uint32_t handle = 0xFFFFFFFFu;
        const void* model_key = nullptr;
        std::shared_ptr<const ReactRig> rig;
        std::vector<BoneTRS> anim;  // the game's animation, clean of anything we add
        Shown shown, before;        // the last two frames' poses, without the hit reaction (roots relative to the entity)
        double last_time = -1.0;
        float unseen = 0.0f;
        float origin[3] = {};
        // Sequence watching and the running transition.
        int sequence = -1;
        float cycle = 0.0f;
        bool stumbling = false;
        std::vector<BoneTRS> from;         // roots: in the world (v0.8.2); the others: relative to the parent
        std::vector<JPH::Vec3> from_spin;  // rad/s, in the parent's frame (roots: the world's)
        std::vector<JPH::Vec3> from_move;  // inches/s (roots: in the world)
        std::vector<BlendArc> arcs;
        double fade_start = -1.0;
        float fade_time = 0.0f;
        HitReaction reaction;
    };
    struct Queued {
        std::uint32_t handle = 0xFFFFFFFFu;
        std::vector<ReactHit> hits;
        float age = 0.0f;
    };
    bool stumble_sequence(const void* client_entity, const void* model_key, int sequence);
    void start_fade(Body& b, const BoneTRS& entity, float seconds, double now_seconds);

    LiveHooks hooks_;
    std::unordered_map<std::int32_t, Body> bodies_;
    std::unordered_map<std::int32_t, Queued> queued_;
    std::unordered_map<std::uint64_t, bool> sequence_kind_; // (model, sequence) -> is a stumble
    std::vector<BoneTRS> stage_, world_;
    unsigned transitions_ = 0;
    unsigned flinch_cancels_ = 0;
};

} // namespace jr
