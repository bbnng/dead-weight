#pragma once

#include <Jolt/Jolt.h>
#include <Jolt/Core/Reference.h>
#include <Jolt/Physics/Ragdoll/Ragdoll.h>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace jr {

struct RagdollTuning {
    float friction = 0.65f;
    float restitution = 0.06f;
    float linear_damping = 0.18f;
    float angular_damping = 0.40f;
    float joint_friction = 1.0f;
    float mass_scale = 1.0f;
    float motor_frequency = 18.0f;
    float motor_damping = 0.95f;
    // v0.7.1: how strongly a dead body's back and neck return to the model's own straight rest pose when nothing holds them
    // bent (1 = default, 0 = off: the trunk joints only have their friction, as before).
    float trunk_relax = 1.0f;
    // v0.7.2: shoulder, elbow, hip and knee joints built from the model's own rest pose (elbow and knee bend one way only,
    // like real ones) instead of around the pose the first NPC of the model died in (false: v0.7.1's joints).
    bool anatomical_limbs = true;
    // v0.8.0: the hands are simulated bodies on a wrist joint (bend, tilt and turn within a real wrist's range; the palm and
    // fingers collide with floors and walls). false: hands ride rigidly on the forearm as before.
    bool wrist_joints = true;
    // v0.8.0: how far a dead body's fingers relax from the pose of the moment of death into a loosely curled dead hand
    // (1 = natural, 0 = off: the fingers keep the death pose, up to 2 = more curled).
    float hand_relax = 1.0f;
};

struct StudioBoneInfo {
    StudioBoneInfo() = default;
    StudioBoneInfo(std::string n, int p) : name(std::move(n)), parent(p) {}
    std::string name;
    int parent = -1;
    // v0.7.1: the model's rest pose (studio bone +0x20 pos, +0x2C quaternion x y z w; relative to the parent bone).
    bool has_rest = false;
    float rest_pos[3] = {};
    float rest_quat[4] = {0.0f, 0.0f, 0.0f, 1.0f};
};

struct StudioHitboxInfo {
    int bone = -1;
    int group = 0;
    float bbmin[3] = {};
    float bbmax[3] = {};
};

struct StudioModelDesc {
    std::string name;
    std::vector<StudioBoneInfo> bones;
    std::vector<StudioHitboxInfo> hitboxes;
};

enum class LimbKind : int {
    Generic = 0,
    Pelvis,
    Spine,
    Head,
    UpperArm,
    Forearm,
    Thigh,
    Calf,
    Hand,     // v0.8.0: palm and fingers on a wrist joint
};

struct RagdollPartDesc {
    int studio_bone = -1;       // index in studiohdr_t
    int parent_part = -1;       // index in RagdollTemplate::parts (-1 for root)
    LimbKind kind = LimbKind::Generic;
    float local_center[3] = {}; // meters, in bone-local frame
    float half_extents[3] = {}; // meters, in bone-local frame
    float mass_kg = 4.0f;
    // v0.7.1: a trunk joint (back, neck) whose limits are centred on the model's rest pose; a dead body relaxes it back
    // there (constraint-space target: identity).
    bool relax = false;
};

struct TrunkBridgeBone {
    int studio_bone = -1;      // passive bone strictly between parent_part and child_part (e.g. Spine1, Neck)
    int parent_part = -1;      // simulated parent part
    int child_part = -1;       // simulated child part (relax == true)
    float weight = 0.5f;       // share of live bend applied to this bridge bone
    float rest_pos[3] = {};    // rest offset from parent_part's studio bone (Source units)
    float rest_rot[4] = {0.0f, 0.0f, 0.0f, 1.0f};       // rest rotation relative to parent_part
    float rest_child_rel[4] = {0.0f, 0.0f, 0.0f, 1.0f}; // rest rotation of child_part relative to parent_part
};

struct TrunkBridgeChild {
    int studio_bone = -1;        // passive child of a TrunkBridgeBone (e.g. L/R Clavicle on Neck)
    int bridge_studio_bone = -1; // studio bone of its parent bridge bone
    float rest_pos[3] = {};      // rest offset from the bridge bone (Source units)
    float rest_rot[4] = {0.0f, 0.0f, 0.0f, 1.0f};
};

// v0.7.2: a passive helper bone at a limb hinge (VTMB's Bip01 L/R Elbow on the upper arm, Bip01 L/R Knee on the thigh): the
// animation turns it about halfway with the joint so the skin there keeps its volume. It follows `share` of the live bend.
struct LimbHelperBone {
    int studio_bone = -1;  // the helper (a direct child of parent_part's bone, at child_part's joint)
    int parent_part = -1;  // e.g. UpperArm
    int child_part = -1;   // e.g. Forearm
    float share = 0.5f;    // how much of the joint's bend it follows
};

// v0.8.0: a finger bone (or a bone hanging below one) that a dead hand relaxes. Its transform relative to its parent goes from
// the death pose to `relax_rot` (only the rotation; `curl` false: it keeps the death pose and just rides on its parent).
struct FingerBone {
    int studio_bone = -1;
    int parent = -1;       // studio parent (the hand, or the previous finger bone)
    bool curl = true;
    float relax_rot[4] = {0.0f, 0.0f, 0.0f, 1.0f}; // relaxed rotation relative to the parent (x y z w)
};

struct RagdollTemplate {
    std::string model_name;
    int total_studio_bones = 0;
    std::vector<int> studio_parent;      // parent bone index per studio bone
    std::vector<RagdollPartDesc> parts;  // simulated rigid bodies (topological order: parent < child)
    std::vector<int> bone_to_part;       // studio_bone -> part index, or -1
    std::vector<int> bone_anchor_part;   // studio_bone -> nearest simulated ancestor part index, or -1
    std::vector<std::uint8_t> ground_bone; // 1 for bones the body rests on (trunk, head, legs, feet)
    std::vector<TrunkBridgeBone> trunk_bridges;   // v0.7.1: passive spine/neck bridge bones that follow live trunk bend
    std::vector<TrunkBridgeChild> trunk_children; // v0.7.1: passive bones riding on a trunk bridge bone (clavicles)
    std::vector<LimbHelperBone> limb_helpers;     // v0.7.2: elbow / knee helper bones that follow the joint's bend
    // v0.7.2: the model's rest pose per studio bone, relative to its parent (Source units; has_rest_local = 0 if unknown).
    // Used for bones the game has not built yet when a body is created (fingers and toes of a distant, low-detail model).
    std::vector<float> rest_local_pos;  // 3 per bone
    std::vector<float> rest_local_rot;  // 4 per bone (x y z w)
    std::vector<std::uint8_t> has_rest_local;
    bool anatomical = false;            // v0.7.2: the limb joints were built from the rest pose
    int anatomical_joints = 0;          // v0.7.2: how many limb joints got rest-pose frames (v0.8.0: wrists included)
    int hands = 0;                      // v0.8.0: simulated hands (0 or 2 on a humanoid with wrist_joints)
    std::vector<FingerBone> fingers;    // v0.8.0: finger bones a dead hand relaxes, parents first
    std::vector<std::string> bone_names_lc; // v0.8.0: lower-case bone names (bone-name matching, e.g. a burning vampire's skeleton)
    JPH::Ref<JPH::RagdollSettings> settings;
};

// v0.7.2: only the parent index of every bone (SEH-guarded, cheap). False if the header is unreadable.
bool read_studio_parents(const void* studio_hdr, std::vector<int>& out);

// v0.8.0: the model's name (studiohdr_t +0x0C, e.g. "character/npc/common/skeleton/skeleton_male.mdl"), lower case. SEH-guarded.
bool read_studio_model_name(const void* studio_hdr, std::string& out);

// Reads bones and hitboxes from a live VTMB studiohdr_t* (SEH-guarded).
bool read_studio_model_desc(const void* studio_hdr, StudioModelDesc& out);

// Pure offline-testable builder: creates a JPH::RagdollSettings template from bones + hitboxes.
// `initial_bones_world` may be null (uses synthetic rest pose) or matrix3x4_t[numbones] in Source units.
bool build_ragdoll_template_from_desc(
    const StudioModelDesc& desc,
    const float* initial_bones_world,
    RagdollTemplate& out,
    const RagdollTuning& tuning = RagdollTuning{});

class RagdollTemplateCache {
public:
    std::shared_ptr<const RagdollTemplate> get_or_build(
        const void* studio_hdr,
        const float* initial_bones_world,
        int bone_count,
        const RagdollTuning& tuning = RagdollTuning{});
    void clear();
    std::size_t size() const { return cache_.size(); }

private:
    std::unordered_map<const void*, std::shared_ptr<RagdollTemplate>> cache_;
};

} // namespace jr
