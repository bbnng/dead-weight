#include "studio_ragdoll.h"
#include "math_util.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <Jolt/Physics/Collision/GroupFilterTable.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Constraints/SwingTwistConstraint.h>
#include <Jolt/Skeleton/Skeleton.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>

namespace jr {
namespace {

// Verified VTMB studiohdr_t offsets (from BLSE models.cpp / appearance.cpp and IDA client.dll 0x10095160):
constexpr std::size_t kHdrName          = 0x0C; // char name[64]
constexpr std::size_t kHdrBoneCount     = 0xF0;
constexpr std::size_t kHdrBoneTable     = 0xF4;
constexpr std::size_t kBoneSize         = 0xA0;
constexpr std::size_t kBoneParent       = 0x04;
// v0.7.1, verified in IDA (client.dll sub_100896C0, the studio "init pose" loop): the rest pose of each bone, relative to its
// parent: +0x20 float pos[3], +0x2C float quat[4] (x y z w).
constexpr std::size_t kBoneRestPos      = 0x20;
constexpr std::size_t kBoneRestQuat     = 0x2C;
constexpr std::size_t kHdrHitboxSetCnt  = 0x100;
constexpr std::size_t kHdrHitboxSetIdx  = 0x104;
constexpr std::size_t kHitboxSetSize    = 12;   // +0 nameindex, +4 numhitboxes, +8 hitboxindex
constexpr std::size_t kHitboxSize       = 32;   // +0 bone, +4 group, +8 bbmin[3], +20 bbmax[3]
constexpr int kMaxStudioBones = 350;
constexpr int kMaxHitboxes = 128;

// Object layers (must match physics_world.h).
constexpr JPH::ObjectLayer kObjLayerMoving = 1;

struct RawStudioData {
    char model_name[64] = {};
    int num_bones = 0;
    int parents[kMaxStudioBones] = {};
    char bone_names[kMaxStudioBones][64] = {};
    float rest_pos[kMaxStudioBones][3] = {};
    float rest_quat[kMaxStudioBones][4] = {};
    int num_hitboxes = 0;
    StudioHitboxInfo hitboxes[kMaxHitboxes] = {};
};

bool read_studio_seh(const unsigned char* hdr, RawStudioData& out) {
    __try {
        std::memcpy(out.model_name, hdr + kHdrName, sizeof(out.model_name) - 1);
        out.model_name[sizeof(out.model_name) - 1] = '\0';

        const int nb = *reinterpret_cast<const int*>(hdr + kHdrBoneCount);
        const int bidx = *reinterpret_cast<const int*>(hdr + kHdrBoneTable);
        if (nb <= 0 || nb > kMaxStudioBones || bidx <= 0) return false;
        out.num_bones = nb;

        for (int i = 0; i < nb; ++i) {
            const unsigned char* b = hdr + bidx + static_cast<std::size_t>(i) * kBoneSize;
            const int name_off = *reinterpret_cast<const int*>(b);
            const int parent = *reinterpret_cast<const int*>(b + kBoneParent);
            out.parents[i] = (parent >= 0 && parent < i) ? parent : -1;
            std::memcpy(out.rest_pos[i], b + kBoneRestPos, sizeof(out.rest_pos[i]));
            std::memcpy(out.rest_quat[i], b + kBoneRestQuat, sizeof(out.rest_quat[i]));
            const char* name = reinterpret_cast<const char*>(b + name_off);
            std::size_t len = 0;
            while (len + 1 < sizeof(out.bone_names[i]) && name[len]) {
                out.bone_names[i][len] = name[len];
                ++len;
            }
            out.bone_names[i][len] = '\0';
        }

        const int nsets = *reinterpret_cast<const int*>(hdr + kHdrHitboxSetCnt);
        const int sidx = *reinterpret_cast<const int*>(hdr + kHdrHitboxSetIdx);
        if (nsets > 0 && sidx > 0) {
            const unsigned char* set0 = hdr + sidx;
            const int nhb = *reinterpret_cast<const int*>(set0 + 4);
            const int hb_off = *reinterpret_cast<const int*>(set0 + 8);
            if (nhb > 0 && hb_off > 0) {
                const int count = (nhb < kMaxHitboxes) ? nhb : kMaxHitboxes;
                for (int i = 0; i < count; ++i) {
                    const unsigned char* hb = set0 + hb_off + static_cast<std::size_t>(i) * kHitboxSize;
                    StudioHitboxInfo info;
                    info.bone = *reinterpret_cast<const int*>(hb + 0);
                    info.group = *reinterpret_cast<const int*>(hb + 4);
                    std::memcpy(info.bbmin, hb + 8, sizeof(info.bbmin));
                    std::memcpy(info.bbmax, hb + 20, sizeof(info.bbmax));
                    if (info.bone >= 0 && info.bone < nb &&
                        std::isfinite(info.bbmin[0]) && std::isfinite(info.bbmax[0])) {
                        out.hitboxes[out.num_hitboxes++] = info;
                    }
                }
            }
        }
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

bool read_parents_seh(const unsigned char* hdr, int* parents, int& count) {
    __try {
        const int nb = *reinterpret_cast<const int*>(hdr + kHdrBoneCount);
        const int bidx = *reinterpret_cast<const int*>(hdr + kHdrBoneTable);
        if (nb <= 0 || nb > kMaxStudioBones || bidx <= 0) return false;
        for (int i = 0; i < nb; ++i) {
            const int parent = *reinterpret_cast<const int*>(hdr + bidx + static_cast<std::size_t>(i) * kBoneSize + kBoneParent);
            parents[i] = (parent >= 0 && parent < i) ? parent : -1;
        }
        count = nb;
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

bool read_name_seh(const unsigned char* hdr, char* out, std::size_t cap) {
    __try {
        std::memcpy(out, hdr + kHdrName, cap - 1);
        out[cap - 1] = '\0';
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

std::string to_lower(const std::string& s) {
    std::string r = s;
    for (char& c : r) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return r;
}

bool contains(const std::string& hay, const char* needle) {
    return hay.find(needle) != std::string::npos;
}

bool ends_with(const std::string& s, const char* tail) {
    const std::size_t n = std::strlen(tail);
    return s.size() >= n && s.compare(s.size() - n, n, tail) == 0;
}

// v0.8.0: "Bip01 L Hand" / "Bip01 R Hand" (not a finger, nub or attachment below it).
bool is_hand_bone_name(const std::string& lower) {
    return (ends_with(lower, " hand") || ends_with(lower, "_hand")) && !contains(lower, "finger") && !contains(lower, "nub") &&
           !contains(lower, "attach") && !contains(lower, "weapon");
}

// Classify standard VTMB Bip01 humanoid ragdoll bones.
bool classify_humanoid_bone(const std::string& name, LimbKind& out_kind, float& out_mass, bool hands) {
    const std::string n = to_lower(name);
    if (hands && is_hand_bone_name(n)) { out_kind = LimbKind::Hand; out_mass = 0.45f; return true; }
    // Exclude twist/helper/weapon/finger/face bones.
    if (contains(n, "finger") || contains(n, "toe") || contains(n, "ponytail") ||
        contains(n, "nub") || contains(n, "attach") || contains(n, "weapon") ||
        contains(n, "eye") || contains(n, "jaw") || contains(n, "brow") ||
        contains(n, "lip") || contains(n, "cheek") || contains(n, "hair") ||
        contains(n, "clavicle") || contains(n, "hand") || contains(n, "foot")) {
        return false;
    }
    if (contains(n, "pelvis")) { out_kind = LimbKind::Pelvis; out_mass = 16.0f; return true; }
    if (n == "bip01 spine2" || n == "bip01_spine2" || contains(n, "spine2") || contains(n, "chest")) {
        out_kind = LimbKind::Spine; out_mass = 18.0f; return true;
    }
    if (n == "bip01 spine" || n == "bip01_spine") {
        out_kind = LimbKind::Spine; out_mass = 12.0f; return true;
    }
    if (contains(n, "head") && !contains(n, "head1") && !contains(n, "headnub")) {
        out_kind = LimbKind::Head; out_mass = 5.0f; return true;
    }
    if (contains(n, "upperarm")) { out_kind = LimbKind::UpperArm; out_mass = 3.5f; return true; }
    if (contains(n, "forearm"))  { out_kind = LimbKind::Forearm;  out_mass = 2.5f; return true; }
    if (contains(n, "thigh"))    { out_kind = LimbKind::Thigh;    out_mass = 8.0f; return true; }
    if (contains(n, "calf"))     { out_kind = LimbKind::Calf;     out_mass = 5.0f; return true; }
    return false;
}

void joint_limits_for(LimbKind kind, float& half_cone_y, float& half_cone_z, float& twist_min, float& twist_max, float& friction_torque) {
    constexpr float kDeg = 3.14159265f / 180.0f;
    switch (kind) {
    case LimbKind::Spine:
        half_cone_y = 22.0f * kDeg; half_cone_z = 22.0f * kDeg;
        twist_min = -18.0f * kDeg;  twist_max = 18.0f * kDeg;
        friction_torque = 4.5f;
        break;
    case LimbKind::Head:
        half_cone_y = 30.0f * kDeg; half_cone_z = 28.0f * kDeg;
        twist_min = -40.0f * kDeg;  twist_max = 40.0f * kDeg;
        friction_torque = 2.5f;
        break;
    case LimbKind::UpperArm:
        half_cone_y = 70.0f * kDeg; half_cone_z = 55.0f * kDeg;
        twist_min = -40.0f * kDeg;  twist_max = 40.0f * kDeg;
        friction_torque = 2.5f;
        break;
    case LimbKind::Forearm:
        half_cone_y = 55.0f * kDeg; half_cone_z = 12.0f * kDeg;
        twist_min = -20.0f * kDeg;  twist_max = 20.0f * kDeg;
        friction_torque = 2.0f;
        break;
    case LimbKind::Thigh:
        half_cone_y = 55.0f * kDeg; half_cone_z = 35.0f * kDeg;
        twist_min = -22.0f * kDeg;  twist_max = 22.0f * kDeg;
        friction_torque = 3.5f;
        break;
    case LimbKind::Calf:
        half_cone_y = 55.0f * kDeg; half_cone_z = 8.0f * kDeg;
        twist_min = -8.0f * kDeg;   twist_max = 8.0f * kDeg;
        friction_torque = 2.5f;
        break;
    case LimbKind::Hand:
        half_cone_y = 10.0f * kDeg; half_cone_z = 42.0f * kDeg;
        twist_min = -6.0f * kDeg;   twist_max = 6.0f * kDeg;
        friction_torque = 0.38f;
        break;
    default:
        half_cone_y = 35.0f * kDeg; half_cone_z = 35.0f * kDeg;
        twist_min = -25.0f * kDeg;  twist_max = 25.0f * kDeg;
        friction_torque = 2.5f;
        break;
    }
}

bool is_limb(LimbKind k) {
    return k == LimbKind::UpperArm || k == LimbKind::Forearm || k == LimbKind::Thigh || k == LimbKind::Calf;
}

// v0.7.2: the thickest a limb's capsule may be (meters). VTMB's hitboxes are generous (the thigh's is ~0.4 m across, the
// calf's includes the foot): capsules that fat lay the limbs on the floor at the wrong height and overlap each other in
// the standing pose (two thighs 18 cm apart with 18 cm radii), so the solver pushed them apart all the time.
float limb_radius_cap(LimbKind k) {
    switch (k) {
    case LimbKind::UpperArm: return 0.055f;
    case LimbKind::Forearm:  return 0.045f;
    case LimbKind::Thigh:    return 0.080f;
    case LimbKind::Calf:     return 0.060f;
    default:                 return 1.0f;
    }
}

JPH::RefConst<JPH::Shape> make_limb_shape(const RagdollPartDesc& part, bool slim_limbs) {
    if (part.kind == LimbKind::Hand) {
        // v0.8.0: a flat box over the palm and the fingers (sized in build_ragdoll_template_from_desc), lying in the bone's frame.
        const JPH::Vec3 he(std::max(part.half_extents[0], 0.02f), std::max(part.half_extents[1], 0.012f),
                           std::max(part.half_extents[2], 0.02f));
        JPH::RefConst<JPH::Shape> box = new JPH::BoxShape(he, 0.006f);
        return new JPH::RotatedTranslatedShape(JPH::Vec3(part.local_center[0], part.local_center[1], part.local_center[2]),
                                               JPH::Quat::sIdentity(), box);
    }
    // Clamp dimensions to safe Jolt minimums.
    const float hx = std::max(part.half_extents[0], 0.04f);
    const float hy = std::max(part.half_extents[1], 0.04f);
    const float hz = std::max(part.half_extents[2], 0.04f);

    // Choose capsule along the longest axis for arms/legs/spine, box for pelvis if wide.
    JPH::RefConst<JPH::Shape> inner;
    JPH::Quat local_rot = JPH::Quat::sIdentity();
    if (part.kind == LimbKind::Pelvis || part.kind == LimbKind::Spine) {
        inner = new JPH::BoxShape(JPH::Vec3(hx, hy, hz), 0.015f);
    } else {
        // Capsule in Jolt is aligned along local Y axis.
        float dims[3] = {hx, hy, hz};
        int major = 0;
        if (dims[1] > dims[major]) major = 1;
        if (dims[2] > dims[major]) major = 2;
        float radius = std::max(0.04f, 0.5f * (dims[(major + 1) % 3] + dims[(major + 2) % 3]));
        if (slim_limbs && is_limb(part.kind)) radius = std::clamp(radius, 0.03f, limb_radius_cap(part.kind));
        const float half_height = std::max(0.01f, dims[major] - radius);
        inner = new JPH::CapsuleShape(half_height, radius);
        if (slim_limbs && is_limb(part.kind)) {
            // The slim capsule lies on the bone's line (the calf's hitbox reaches forward over the foot, the thighs' sideways
            // towards each other: off the line the two thighs would overlap standing and could never collide).
            float c[3] = {part.local_center[0], part.local_center[1], part.local_center[2]};
            for (int k = 0; k < 3; ++k) {
                if (k != major) c[k] = 0.0f;
            }
            const JPH::Vec3 off(c[0], c[1], c[2]);
            return new JPH::RotatedTranslatedShape(off, (major == 0) ? JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), -0.5f * JPH::JPH_PI)
                                                      : (major == 2) ? JPH::Quat::sRotation(JPH::Vec3::sAxisX(), 0.5f * JPH::JPH_PI)
                                                                     : JPH::Quat::sIdentity(), inner);
        }
        if (major == 0) {
            // Rotate Y -> X (90 deg around Z).
            local_rot = JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), -0.5f * JPH::JPH_PI);
        } else if (major == 2) {
            // Rotate Y -> Z (90 deg around X).
            local_rot = JPH::Quat::sRotation(JPH::Vec3::sAxisX(), 0.5f * JPH::JPH_PI);
        }
    }

    const JPH::Vec3 offset(part.local_center[0], part.local_center[1], part.local_center[2]);
    if (offset.LengthSq() < 1e-6f && local_rot == JPH::Quat::sIdentity()) {
        return inner;
    }
    return new JPH::RotatedTranslatedShape(offset, local_rot, inner);
}

constexpr float kDegToRad = 3.14159265f / 180.0f;

JPH::Quat quat_from_axes(JPH::Vec3Arg x, JPH::Vec3Arg y) {
    const JPH::Vec3 z = x.Cross(y);
    const JPH::Mat44 m(JPH::Vec4(x, 0.0f), JPH::Vec4(y, 0.0f), JPH::Vec4(z, 0.0f), JPH::Vec4(0.0f, 0.0f, 0.0f, 1.0f));
    return m.GetQuaternion().Normalized();
}

// `v` without its part along unit `d`, normalized (zero if it is (nearly) parallel to d).
JPH::Vec3 perp_dir(JPH::Vec3Arg v, JPH::Vec3Arg d) {
    const float vl = v.Length();
    if (!(vl > 1e-6f)) return JPH::Vec3::sZero();
    const JPH::Vec3 u = v / vl;
    const JPH::Vec3 p = u - d * u.Dot(d);
    const float l = p.Length();
    return (l > 0.2f) ? p / l : JPH::Vec3::sZero();
}

// v0.7.2: one limb joint, set up from the model's rest pose. In the constraint frame X is the child bone (twist), Z the
// axis of the main swing and Y = Z x X the second one. Rotating the child by +a about Z turns it towards `dir1`, by +b
// about Y towards `-Z`. The limits are given relative to the rest pose (degrees) and may be lopsided: the parent's frame
// is the child's frame turned to the middle of both ranges, so Jolt's symmetric limits end up where the ranges end.
// Jolt's own constraint space is (twist, plane x twist, plane) = (X, -Z, Y) of this frame: its "plane half cone" limits
// the turn about our Z (Jolt's normal axis), its "normal half cone" the turn about our Y, and its pyramid splits a swing
// as a turn about our Z inside a turn about our Y (hence the order of `centre`).
struct AnatomicalJoint {
    bool ok = false;
    JPH::Quat frame_world = JPH::Quat::sIdentity(); // the child's constraint frame in the rest pose (world)
    JPH::Quat centre = JPH::Quat::sIdentity();      // parent frame = child frame * centre (constraint space)
    float half_z = 0.0f, half_y = 0.0f;             // radians
    float twist_min = 0.0f, twist_max = 0.0f;       // radians
    JPH::ESwingType swing = JPH::ESwingType::Cone;
};

AnatomicalJoint make_joint(JPH::Vec3Arg x, JPH::Vec3Arg z, float lo_z, float hi_z, float lo_y, float hi_y,
                           float twist, JPH::ESwingType swing) {
    AnatomicalJoint j;
    if (x.IsNearZero() || z.IsNearZero() || std::fabs(x.Dot(z)) > 0.05f) return j;
    const JPH::Vec3 y = z.Cross(x).Normalized();
    j.frame_world = quat_from_axes(x, y);
    const float cz = 0.5f * (lo_z + hi_z) * kDegToRad, cy = 0.5f * (lo_y + hi_y) * kDegToRad;
    j.centre = (JPH::Quat::sRotation(JPH::Vec3::sAxisY(), cy) * JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), cz)).Normalized();
    j.half_z = std::max(0.5f, 0.5f * (hi_z - lo_z)) * kDegToRad;
    j.half_y = std::max(0.5f, 0.5f * (hi_y - lo_y)) * kDegToRad;
    j.twist_min = -twist * kDegToRad;
    j.twist_max = twist * kDegToRad;
    j.swing = swing;
    j.ok = true;
    return j;
}

// v0.8.0: RagdollSettings::Stabilize (Jolt 5, "Stop my Constraints from Blowing Up!", O. Strunk) with one change: a hand's mass
// is `hand_share` of its forearm's instead of 0.8..1.2 of it. 1. Mass ratios along the chain (total mass kept). 2. Every
// parent's inertia at least the sum of its children's (at most doubled). Parts are in topological order with one root.
void stabilize_with_light_hands(JPH::RagdollSettings& settings, const std::vector<RagdollPartDesc>& parts, float hand_share) {
    const int np = static_cast<int>(parts.size());
    if (np < 2 || static_cast<int>(settings.mParts.size()) != np) { settings.Stabilize(); return; }
    for (auto& p : settings.mParts) {
        if (p.mOverrideMassProperties != JPH::EOverrideMassProperties::MassAndInertiaProvided) {
            p.mMassPropertiesOverride = p.GetMassProperties();
            p.mOverrideMassProperties = JPH::EOverrideMassProperties::MassAndInertiaProvided;
        }
    }
    std::vector<float> ratio(static_cast<std::size_t>(np), 1.0f);
    float total_ratio = 1.0f, total_mass = settings.mParts[0].mMassPropertiesOverride.mMass;
    for (int i = 1; i < np; ++i) {
        const int par = parts[static_cast<std::size_t>(i)].parent_part;
        if (par < 0 || par >= i) { settings.Stabilize(); return; }
        const float r = settings.mParts[static_cast<std::size_t>(i)].mMassPropertiesOverride.mMass /
                        settings.mParts[static_cast<std::size_t>(par)].mMassPropertiesOverride.mMass;
        ratio[static_cast<std::size_t>(i)] = ratio[static_cast<std::size_t>(par)] *
            ((parts[static_cast<std::size_t>(i)].kind == LimbKind::Hand) ? hand_share : std::clamp(r, 0.8f, 1.2f));
        total_ratio += ratio[static_cast<std::size_t>(i)];
        total_mass += settings.mParts[static_cast<std::size_t>(i)].mMassPropertiesOverride.mMass;
    }
    const float ratio_to_mass = total_mass / total_ratio;
    for (int i = 0; i < np; ++i) {
        JPH::MassProperties& mp = settings.mParts[static_cast<std::size_t>(i)].mMassPropertiesOverride;
        const float new_mass = ratio[static_cast<std::size_t>(i)] * ratio_to_mass;
        mp.mInertia *= new_mass / mp.mMass;
        mp.mInertia.SetColumn4(3, JPH::Vec4(0, 0, 0, 1));
        mp.mMass = new_mass;
    }
    struct Principal { JPH::Mat44 rot; JPH::Vec3 diag; float child_sum = 0.0f; };
    std::vector<Principal> pr(static_cast<std::size_t>(np));
    for (int i = 0; i < np; ++i) {
        if (!settings.mParts[static_cast<std::size_t>(i)].mMassPropertiesOverride.DecomposePrincipalMomentsOfInertia(
                pr[static_cast<std::size_t>(i)].rot, pr[static_cast<std::size_t>(i)].diag)) {
            return; // masses are set; leave the inertia as it is
        }
    }
    for (int i = np - 1; i > 0; --i) {
        Principal& par = pr[static_cast<std::size_t>(parts[static_cast<std::size_t>(i)].parent_part)];
        par.child_sum += pr[static_cast<std::size_t>(i)].diag.GetX() + pr[static_cast<std::size_t>(i)].child_sum;
    }
    for (int i = 0; i < np; ++i) {
        Principal& q = pr[static_cast<std::size_t>(i)];
        if (q.child_sum == 0.0f) continue;
        const float minimum = std::min(2.0f * q.diag.GetX(), q.child_sum);
        q.diag = JPH::Vec3::sMax(q.diag, JPH::Vec3::sReplicate(minimum));
        settings.mParts[static_cast<std::size_t>(i)].mMassPropertiesOverride.mInertia =
            q.rot * JPH::Mat44::sScale(q.diag) * q.rot.Inversed3x3();
    }
}

} // namespace

bool read_studio_parents(const void* studio_hdr, std::vector<int>& out) {
    out.clear();
    if (!studio_hdr) return false;
    int parents[kMaxStudioBones];
    int count = 0;
    if (!read_parents_seh(static_cast<const unsigned char*>(studio_hdr), parents, count)) return false;
    out.assign(parents, parents + count);
    return true;
}

bool read_studio_model_name(const void* studio_hdr, std::string& out) {
    out.clear();
    if (!studio_hdr) return false;
    char name[65] = {};
    if (!read_name_seh(static_cast<const unsigned char*>(studio_hdr), name, sizeof(name))) return false;
    out = to_lower(name);
    return !out.empty();
}

bool read_studio_model_desc(const void* studio_hdr, StudioModelDesc& out) {
    out = StudioModelDesc{};
    if (!studio_hdr) return false;
    auto raw = std::make_unique<RawStudioData>();
    if (!read_studio_seh(static_cast<const unsigned char*>(studio_hdr), *raw)) return false;

    out.name = raw->model_name;
    out.bones.resize(static_cast<std::size_t>(raw->num_bones));
    for (int i = 0; i < raw->num_bones; ++i) {
        StudioBoneInfo& b = out.bones[static_cast<std::size_t>(i)];
        b.name = raw->bone_names[i];
        b.parent = raw->parents[i];
        const float* q = raw->rest_quat[i];
        const float* p = raw->rest_pos[i];
        const float qlen2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
        bool ok = std::isfinite(qlen2) && qlen2 > 0.81f && qlen2 < 1.21f;
        for (int k = 0; k < 3 && ok; ++k) ok = std::isfinite(p[k]) && std::fabs(p[k]) < 10000.0f;
        if (ok) {
            const float inv = 1.0f / std::sqrt(qlen2);
            b.has_rest = true;
            std::memcpy(b.rest_pos, p, sizeof(b.rest_pos));
            for (int k = 0; k < 4; ++k) b.rest_quat[k] = q[k] * inv;
        }
    }
    out.hitboxes.assign(raw->hitboxes, raw->hitboxes + raw->num_hitboxes);
    return !out.bones.empty();
}

bool build_ragdoll_template_from_desc(
    const StudioModelDesc& desc,
    const float* initial_bones_world,
    RagdollTemplate& out,
    const RagdollTuning& tuning)
{
    out = RagdollTemplate{};
    const int nb = static_cast<int>(desc.bones.size());
    if (nb <= 0 || nb > kMaxStudioBones) return false;

    out.model_name = desc.name;
    out.total_studio_bones = nb;
    out.studio_parent.resize(static_cast<std::size_t>(nb), -1);
    for (int i = 0; i < nb; ++i) out.studio_parent[static_cast<std::size_t>(i)] = desc.bones[static_cast<std::size_t>(i)].parent;

    out.bone_names_lc.resize(static_cast<std::size_t>(nb));
    bool all_rest = true;
    for (int i = 0; i < nb; ++i) {
        out.bone_names_lc[static_cast<std::size_t>(i)] = to_lower(desc.bones[static_cast<std::size_t>(i)].name);
        all_rest = all_rest && desc.bones[static_cast<std::size_t>(i)].has_rest;
    }
    // v0.8.0: hands as parts only with the rest-pose joints (their wrist is built from the rest pose).
    const bool want_hands = all_rest && tuning.anatomical_limbs && tuning.wrist_joints;

    // 1. Select simulated bones: prefer humanoid Bip01 classification; fallback to hitbox-owning bones.
    std::vector<RagdollPartDesc> parts;
    std::vector<LimbKind> kind_of(static_cast<std::size_t>(nb), LimbKind::Generic);
    std::vector<std::uint8_t> classified(static_cast<std::size_t>(nb), 0);
    for (int i = 0; i < nb; ++i) {
        LimbKind kind = LimbKind::Generic;
        float mass = 4.0f;
        if (classify_humanoid_bone(desc.bones[static_cast<std::size_t>(i)].name, kind, mass, want_hands)) {
            // v0.8.0: a hand is only a part below a simulated forearm (its nearest classified ancestor).
            if (kind == LimbKind::Hand) {
                int cur = desc.bones[static_cast<std::size_t>(i)].parent;
                while (cur >= 0 && cur < i && !classified[static_cast<std::size_t>(cur)]) cur = desc.bones[static_cast<std::size_t>(cur)].parent;
                if (cur < 0 || cur >= i || kind_of[static_cast<std::size_t>(cur)] != LimbKind::Forearm) continue;
                // ... and a Bip01 hand: it sits on its parent's +X (the wrist, at the forearm's end) and points along its own
                // +X (box, wrist and finger curl are built in that frame). Other rigs keep their hands on the forearm.
                const StudioBoneInfo& hb = desc.bones[static_cast<std::size_t>(i)];
                const float hl = std::sqrt(hb.rest_pos[0] * hb.rest_pos[0] + hb.rest_pos[1] * hb.rest_pos[1] + hb.rest_pos[2] * hb.rest_pos[2]);
                if (!(hl > 1.0f) || hb.rest_pos[0] < 0.9f * hl) continue;
            }
            classified[static_cast<std::size_t>(i)] = 1;
            kind_of[static_cast<std::size_t>(i)] = kind;
            RagdollPartDesc p;
            p.studio_bone = i;
            p.kind = kind;
            p.mass_kg = mass;
            parts.push_back(p);
        }
    }

    if (parts.size() < 4) {
        // Generic fallback for non-humanoid models (dogs, gargoyles, monsters): pick unique hitbox-bearing bones.
        parts.clear();
        std::vector<bool> has_hb(static_cast<std::size_t>(nb), false);
        for (const auto& hb : desc.hitboxes) {
            if (hb.bone >= 0 && hb.bone < nb) has_hb[static_cast<std::size_t>(hb.bone)] = true;
        }
        for (int i = 0; i < nb && parts.size() < 16; ++i) {
            if (has_hb[static_cast<std::size_t>(i)]) {
                RagdollPartDesc p;
                p.studio_bone = i;
                p.kind = parts.empty() ? LimbKind::Pelvis : LimbKind::Generic;
                p.mass_kg = parts.empty() ? 15.0f : 4.0f;
                parts.push_back(p);
            }
        }
    }
    if (parts.empty()) return false;

    // Studio bones are in topological order (parent < child), so `parts` is already in topological order.
    const int np = static_cast<int>(parts.size());
    out.bone_to_part.assign(static_cast<std::size_t>(nb), -1);
    for (int pi = 0; pi < np; ++pi) {
        out.bone_to_part[static_cast<std::size_t>(parts[static_cast<std::size_t>(pi)].studio_bone)] = pi;
    }

    // Resolve each part's parent_part (nearest simulated ancestor; if none and pi > 0, attach to part 0).
    for (int pi = 0; pi < np; ++pi) {
        if (pi == 0) { parts[0].parent_part = -1; continue; }
        int cur = out.studio_parent[static_cast<std::size_t>(parts[static_cast<std::size_t>(pi)].studio_bone)];
        int found = -1;
        while (cur >= 0 && cur < nb) {
            if (out.bone_to_part[static_cast<std::size_t>(cur)] >= 0) {
                found = out.bone_to_part[static_cast<std::size_t>(cur)];
                break;
            }
            cur = out.studio_parent[static_cast<std::size_t>(cur)];
        }
        parts[static_cast<std::size_t>(pi)].parent_part = (found >= 0) ? found : 0;
    }

    // Resolve every studio bone's nearest simulated ancestor (for non-simulated bone reconstruction).
    out.bone_anchor_part.assign(static_cast<std::size_t>(nb), 0);
    for (int b = 0; b < nb; ++b) {
        int cur = b;
        int anchor = 0;
        while (cur >= 0 && cur < nb) {
            if (out.bone_to_part[static_cast<std::size_t>(cur)] >= 0) {
                anchor = out.bone_to_part[static_cast<std::size_t>(cur)];
                break;
            }
            cur = out.studio_parent[static_cast<std::size_t>(cur)];
        }
        out.bone_anchor_part[static_cast<std::size_t>(b)] = anchor;
    }

    // Bones the body rests on (used to keep it on the ground while it gets up): trunk, head, legs. Not the arms: rolling
    // over an outstretched arm would lift the whole body by the arm's length.
    out.ground_bone.assign(static_cast<std::size_t>(nb), 0);
    for (int b = 0; b < nb; ++b) {
        const int pi = out.bone_to_part[static_cast<std::size_t>(b)];
        if (pi >= 0) {
            const LimbKind k = parts[static_cast<std::size_t>(pi)].kind;
            if (k != LimbKind::UpperArm && k != LimbKind::Forearm && k != LimbKind::Hand) out.ground_bone[static_cast<std::size_t>(b)] = 1;
            continue;
        }
        const std::string n = to_lower(desc.bones[static_cast<std::size_t>(b)].name);
        if ((contains(n, "foot") || contains(n, "toe")) && !contains(n, "nub") && !contains(n, "attach")) {
            out.ground_bone[static_cast<std::size_t>(b)] = 1;
        }
    }

    // v0.7.1: the model's own rest pose (standing straight), composed from the studio bones' rest rotations. The trunk
    // joints (back, neck) are centred on it instead of on the pose the first NPC of this model happened to die in: with
    // the old frames a body that died hunched (or fell on its head) could only straighten to that pose's limits, and the
    // template is shared by every later NPC of the model.
    std::vector<JPH::Vec3> rest_pos_world(static_cast<std::size_t>(nb), JPH::Vec3::sZero());
    std::vector<JPH::Quat> rest_rot(static_cast<std::size_t>(nb), JPH::Quat::sIdentity());
    bool have_rest = true;
    for (int b = 0; b < nb && have_rest; ++b) {
        const StudioBoneInfo& bi = desc.bones[static_cast<std::size_t>(b)];
        if (!bi.has_rest) { have_rest = false; break; }
        const JPH::Vec3 lp(bi.rest_pos[0], bi.rest_pos[1], bi.rest_pos[2]);
        const JPH::Quat local = JPH::Quat(bi.rest_quat[0], bi.rest_quat[1], bi.rest_quat[2], bi.rest_quat[3]).Normalized();
        const int par = out.studio_parent[static_cast<std::size_t>(b)];
        if (par >= 0 && par < b) {
            rest_pos_world[static_cast<std::size_t>(b)] = rest_pos_world[static_cast<std::size_t>(par)] + rest_rot[static_cast<std::size_t>(par)] * lp;
            rest_rot[static_cast<std::size_t>(b)] = (rest_rot[static_cast<std::size_t>(par)] * local).Normalized();
        } else {
            rest_pos_world[static_cast<std::size_t>(b)] = lp;
            rest_rot[static_cast<std::size_t>(b)] = local;
        }
    }

    // 2. Size each part from its studio hitboxes (converted to meters).
    for (int pi = 0; pi < np; ++pi) {
        auto& p = parts[static_cast<std::size_t>(pi)];
        bool has_box = false;
        float bmin[3] = {1e9f, 1e9f, 1e9f};
        float bmax[3] = {-1e9f, -1e9f, -1e9f};
        for (const auto& hb : desc.hitboxes) {
            if (hb.bone == p.studio_bone) {
                has_box = true;
                for (int k = 0; k < 3; ++k) {
                    bmin[k] = std::min(bmin[k], hb.bbmin[k]);
                    bmax[k] = std::max(bmax[k], hb.bbmax[k]);
                }
            }
        }
        if (has_box) {
            for (int k = 0; k < 3; ++k) {
                const float lo = std::min(bmin[k], bmax[k]) * kSourceToJolt;
                const float hi = std::max(bmin[k], bmax[k]) * kSourceToJolt;
                p.local_center[k] = 0.5f * (lo + hi);
                p.half_extents[k] = std::clamp(0.5f * (hi - lo), 0.04f, 0.35f);
            }
        } else {
            // Sensible anatomical fallback in meters when a bone lacks a hitbox.
            switch (p.kind) {
            case LimbKind::Pelvis:   p.half_extents[0] = 0.12f; p.half_extents[1] = 0.14f; p.half_extents[2] = 0.10f; break;
            case LimbKind::Spine:    p.half_extents[0] = 0.14f; p.half_extents[1] = 0.16f; p.half_extents[2] = 0.12f; break;
            case LimbKind::Head:     p.half_extents[0] = 0.10f; p.half_extents[1] = 0.10f; p.half_extents[2] = 0.11f; break;
            case LimbKind::UpperArm: p.half_extents[0] = 0.14f; p.half_extents[1] = 0.055f; p.half_extents[2] = 0.055f; break;
            case LimbKind::Forearm:  p.half_extents[0] = 0.13f; p.half_extents[1] = 0.048f; p.half_extents[2] = 0.048f; break;
            case LimbKind::Thigh:    p.half_extents[0] = 0.20f; p.half_extents[1] = 0.08f; p.half_extents[2] = 0.08f; break;
            case LimbKind::Calf:     p.half_extents[0] = 0.19f; p.half_extents[1] = 0.065f; p.half_extents[2] = 0.065f; break;
            default:                 p.half_extents[0] = 0.10f; p.half_extents[1] = 0.08f; p.half_extents[2] = 0.08f; break;
            }
        }
    }

    // v0.8.0: a dead hand's fingers. VTMB's models die with whatever the animation had (often the wide-open, splayed T-pose
    // hand of an idle or a gesture), and v0.7.2 kept that pose rigidly on the forearm for good: mannequin hands. Each finger
    // joint relaxes from the rest pose towards a loose curl (VTMB Bip01 fingers bend about their own Z, towards the palm,
    // sign checked against the model's own resting curl) and the knuckles close up the spread a little. The thumb curls
    // less. Bones hanging below a finger (nubs) just ride along.
    out.fingers.clear();
    float finger_curl_sgn = 1.0f;
    if (have_rest) {
        const float amount = std::isfinite(tuning.hand_relax) ? std::clamp(tuning.hand_relax, 0.0f, 2.0f) : 1.0f;
        auto is_finger = [&](int b) { return b >= 0 && b < nb && contains(out.bone_names_lc[static_cast<std::size_t>(b)], "finger"); };
        auto is_hand = [&](int b) { return b >= 0 && b < nb && is_hand_bone_name(out.bone_names_lc[static_cast<std::size_t>(b)]); };
        float curl_sign_sum = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const int par = out.studio_parent[static_cast<std::size_t>(b)];
            if (is_finger(b) && is_finger(par) && !ends_with(out.bone_names_lc[static_cast<std::size_t>(par)], "finger0")) {
                const float* rq = desc.bones[static_cast<std::size_t>(b)].rest_quat;
                // Canonicalize quaternion hemisphere (q and -q are the same rotation) before checking Z rotation sign.
                curl_sign_sum += (rq[3] < 0.0f) ? -rq[2] : rq[2];
            }
        }
        finger_curl_sgn = (curl_sign_sum < 0.0f) ? -1.0f : 1.0f;
        const float sgn = finger_curl_sgn;
        std::vector<int> depth(static_cast<std::size_t>(nb), -1);     // 0 = knuckle, 1, 2 = finger joints; -1: not a finger
        std::vector<std::uint8_t> thumb(static_cast<std::size_t>(nb), 0), below(static_cast<std::size_t>(nb), 0);
        for (int b = 0; b < nb; ++b) {
            const int par = out.studio_parent[static_cast<std::size_t>(b)];
            if (par < 0 || par >= b) continue;
            if (is_finger(b) && is_hand(par)) {
                depth[static_cast<std::size_t>(b)] = 0;
                thumb[static_cast<std::size_t>(b)] = ends_with(out.bone_names_lc[static_cast<std::size_t>(b)], "finger0") ? 1 : 0;
            } else if (is_finger(b) && depth[static_cast<std::size_t>(par)] >= 0) {
                depth[static_cast<std::size_t>(b)] = depth[static_cast<std::size_t>(par)] + 1;
                thumb[static_cast<std::size_t>(b)] = thumb[static_cast<std::size_t>(par)];
            } else if (depth[static_cast<std::size_t>(par)] >= 0 || below[static_cast<std::size_t>(par)]) {
                below[static_cast<std::size_t>(b)] = 1;
            }
            if (depth[static_cast<std::size_t>(b)] < 0 && !below[static_cast<std::size_t>(b)]) continue;
            FingerBone f;
            f.studio_bone = b;
            f.parent = par;
            f.curl = depth[static_cast<std::size_t>(b)] >= 0 && amount > 0.0f;
            const StudioBoneInfo& bi = desc.bones[static_cast<std::size_t>(b)];
            JPH::Quat q = JPH::Quat(bi.rest_quat[0], bi.rest_quat[1], bi.rest_quat[2], bi.rest_quat[3]).Normalized();
            if (f.curl) {
                const int d = std::min(depth[static_cast<std::size_t>(b)], 2);
                static const float kCurl[2][3] = {{24.0f, 30.0f, 18.0f},  // fingers: knuckle, middle, tip joint (degrees)
                                                  {0.0f, 14.0f, 12.0f}};  // thumb (its base turns in its own odd frame)
                const float deg = kCurl[thumb[static_cast<std::size_t>(b)]][d] * amount;
                if (d == 0 && !thumb[static_cast<std::size_t>(b)]) {
                    // Close the spread: a third of the rest pose's sideways turn at the knuckle (about the finger's Y).
                    q = JPH::Quat(q.GetX(), q.GetY() * 0.35f, q.GetZ(), q.GetW()).Normalized();
                }
                q = (q * JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), sgn * deg * kDegToRad)).Normalized();
            }
            f.relax_rot[0] = q.GetX(); f.relax_rot[1] = q.GetY(); f.relax_rot[2] = q.GetZ(); f.relax_rot[3] = q.GetW();
            out.fingers.push_back(f);
        }
    }

    // v0.8.0: the hand's box covers the palm and the fingers as the model's rest pose has them (in the hand bone's frame:
    // +X towards the fingertips, Y the palm's normal, Z across the knuckles), thin like a real hand. The hand's hitbox alone
    // ends at the knuckles on many models, and v0.7.2 had no hand body at all: a hand bent at the wrist stuck 7-8 in out of
    // the forearm's capsule and went straight through a thin wall (sm_medical_1's 4 in wall below the window).
    // The forearm then ends at the wrist (its hitbox reaches to the fingertips: it would hold the hand straight).
    out.hands = 0;
    for (int pi = 0; pi < np && have_rest; ++pi) {
        auto& p = parts[static_cast<std::size_t>(pi)];
        if (p.kind != LimbKind::Hand) continue;
        ++out.hands;
        const int hb = p.studio_bone;
        const JPH::Quat inv = rest_rot[static_cast<std::size_t>(hb)].Conjugated();
        float mn[3] = {0.0f, -0.5f, -0.9f}, mx[3] = {3.0f, 0.5f, 0.9f}; // inches, a small palm if no fingers are found
        bool any = false;
        for (int b = hb + 1; b < nb; ++b) {
            int cur = out.studio_parent[static_cast<std::size_t>(b)];
            while (cur > hb) cur = out.studio_parent[static_cast<std::size_t>(cur)];
            if (cur != hb || !contains(out.bone_names_lc[static_cast<std::size_t>(b)], "finger")) continue;
            const JPH::Vec3 at = inv * (rest_pos_world[static_cast<std::size_t>(b)] - rest_pos_world[static_cast<std::size_t>(hb)]);
            JPH::Vec3 pts[2] = {at, at};
            bool leaf = true;
            for (int c = b + 1; c < nb && leaf; ++c) {
                leaf = !(out.studio_parent[static_cast<std::size_t>(c)] == b && contains(out.bone_names_lc[static_cast<std::size_t>(c)], "finger"));
            }
            if (leaf) { // the fingertip: the last joint plus most of the length of the segment before it
                const StudioBoneInfo& fb = desc.bones[static_cast<std::size_t>(b)];
                const float seg = std::clamp(JPH::Vec3(fb.rest_pos[0], fb.rest_pos[1], fb.rest_pos[2]).Length() * 0.85f, 0.4f, 1.3f);
                pts[1] = at + (inv * rest_rot[static_cast<std::size_t>(b)]).RotateAxisX() * seg;
            }
            for (const JPH::Vec3& q : pts) {
                const float v[3] = {q.GetX(), q.GetY(), q.GetZ()};
                for (int k = 0; k < 3; ++k) {
                    if (!any) { mn[k] = mx[k] = v[k]; }
                    else { mn[k] = std::min(mn[k], v[k]); mx[k] = std::max(mx[k], v[k]); }
                }
                any = true;
            }
        }
        // ... and as a dead hand has them, curled (the curl goes towards the palm: the box grows on that side, or the curled
        // fingertips of a hand lying palm-down go through the floor and those of a palm against a wall through the wall).
        if (any && !out.fingers.empty()) {
            std::vector<JPH::Vec3> fpos(static_cast<std::size_t>(nb), JPH::Vec3::sZero());
            std::vector<JPH::Quat> frot(static_cast<std::size_t>(nb), JPH::Quat::sIdentity());
            std::vector<std::uint8_t> under(static_cast<std::size_t>(nb), 0);
            under[static_cast<std::size_t>(hb)] = 1;
            for (const FingerBone& f : out.fingers) { // parents first
                const std::size_t fb = static_cast<std::size_t>(f.studio_bone), fp = static_cast<std::size_t>(f.parent);
                if (!under[fp] || !contains(out.bone_names_lc[fb], "finger")) continue;
                under[fb] = 1;
                const StudioBoneInfo& bi = desc.bones[fb];
                fpos[fb] = fpos[fp] + frot[fp] * JPH::Vec3(bi.rest_pos[0], bi.rest_pos[1], bi.rest_pos[2]);
                frot[fb] = (frot[fp] * JPH::Quat(f.relax_rot[0], f.relax_rot[1], f.relax_rot[2], f.relax_rot[3])).Normalized();
            }
            for (const FingerBone& f : out.fingers) {
                const std::size_t fb = static_cast<std::size_t>(f.studio_bone);
                if (!under[fb] || fb == static_cast<std::size_t>(hb)) continue;
                bool leaf = true;
                for (const FingerBone& c : out.fingers) leaf = leaf && !(c.parent == f.studio_bone && under[static_cast<std::size_t>(c.studio_bone)]);
                JPH::Vec3 pts[2] = {fpos[fb], fpos[fb]};
                if (leaf) {
                    const StudioBoneInfo& bi = desc.bones[fb];
                    const float seg = std::clamp(JPH::Vec3(bi.rest_pos[0], bi.rest_pos[1], bi.rest_pos[2]).Length() * 0.85f, 0.4f, 1.3f);
                    pts[1] = fpos[fb] + frot[fb].RotateAxisX() * seg;
                }
                for (const JPH::Vec3& q : pts) {
                    const float v[3] = {q.GetX(), q.GetY(), q.GetZ()};
                    for (int k = 0; k < 3; ++k) { mn[k] = std::min(mn[k], v[k]); mx[k] = std::max(mx[k], v[k]); }
                }
            }
        }
        if (any) {
            mn[0] = std::min(mn[0], 0.0f);           // from the wrist
            mn[1] -= 0.45f; mx[1] += 0.45f;          // the fingers' thickness
            mn[2] -= 0.40f; mx[2] += 0.40f;
        }
        // A hand is ~1.2 in thick (~2.5 in with the fingers curled), at most ~4 in wide and ~8.5 in long.
        const float len = std::clamp(mx[0] - mn[0], 3.0f, 8.5f);
        const float cy = 0.5f * (mn[1] + mx[1]), cz = 0.5f * (mn[2] + mx[2]);
        const float hy = std::clamp(0.5f * (mx[1] - mn[1]), 0.5f, 1.4f), hz = std::clamp(0.5f * (mx[2] - mn[2]), 0.9f, 2.1f);
        p.local_center[0] = (mn[0] + 0.5f * len) * kSourceToJolt;
        p.local_center[1] = cy * kSourceToJolt;
        p.local_center[2] = cz * kSourceToJolt;
        p.half_extents[0] = 0.5f * len * kSourceToJolt;
        p.half_extents[1] = hy * kSourceToJolt;
        p.half_extents[2] = hz * kSourceToJolt;
        // Its forearm: from its hitbox's start to the wrist.
        if (p.parent_part >= 0 && parts[static_cast<std::size_t>(p.parent_part)].kind == LimbKind::Forearm) {
            auto& f = parts[static_cast<std::size_t>(p.parent_part)];
            const float wrist = (rest_pos_world[static_cast<std::size_t>(hb)] -
                                 rest_pos_world[static_cast<std::size_t>(f.studio_bone)]).Length() * kSourceToJolt;
            const float lo = std::max(f.local_center[0] - f.half_extents[0], -0.03f);
            const float hi = std::min(f.local_center[0] + f.half_extents[0], wrist - 0.008f);
            if (wrist > 0.05f && hi - lo > 0.08f) {
                f.local_center[0] = 0.5f * (lo + hi);
                f.half_extents[0] = std::max(0.5f * (hi - lo), std::max(f.half_extents[1], f.half_extents[2]) + 0.002f);
            }
        }
    }

    // 3. Build JPH::Skeleton and JPH::RagdollSettings.
    JPH::Ref<JPH::Skeleton> skeleton = new JPH::Skeleton();
    for (int pi = 0; pi < np; ++pi) {
        const auto& p = parts[static_cast<std::size_t>(pi)];
        skeleton->AddJoint(desc.bones[static_cast<std::size_t>(p.studio_bone)].name, p.parent_part);
    }

    JPH::Ref<JPH::RagdollSettings> settings = new JPH::RagdollSettings();
    settings->mSkeleton = skeleton;
    settings->mParts.resize(static_cast<std::size_t>(np));

    // Reference world transforms for setting up joint frames.
    std::vector<JPH::RVec3> ref_pos(static_cast<std::size_t>(np), JPH::RVec3::sZero());
    std::vector<JPH::Quat> ref_rot(static_cast<std::size_t>(np), JPH::Quat::sIdentity());
    for (int pi = 0; pi < np; ++pi) {
        if (initial_bones_world) {
            const int sb = parts[static_cast<std::size_t>(pi)].studio_bone;
            source_mat3x4_to_jolt(initial_bones_world + sb * 12, ref_pos[static_cast<std::size_t>(pi)], ref_rot[static_cast<std::size_t>(pi)]);
        } else {
            // Synthetic vertical stack for offline tests without initial_bones_world.
            ref_pos[static_cast<std::size_t>(pi)] = JPH::RVec3(0.0f, 0.0f, 1.0f + 0.2f * pi);
        }
    }

    const float mass_scale = std::clamp(tuning.mass_scale, 0.2f, 5.0f);
    const float friction = std::clamp(tuning.friction, 0.05f, 2.0f);
    const float restitution = std::clamp(tuning.restitution, 0.0f, 0.8f);
    const float lin_damp = std::clamp(tuning.linear_damping, 0.0f, 5.0f);
    const float ang_damp = std::clamp(tuning.angular_damping, 0.0f, 5.0f);
    const float joint_fric_mult = std::clamp(tuning.joint_friction, 0.0f, 10.0f);
    const float motor_freq = std::clamp(tuning.motor_frequency, 1.0f, 30.0f);
    const float motor_damp = std::clamp(tuning.motor_damping, 0.1f, 2.0f);

    for (int pi = 0; pi < np; ++pi) {
        auto& p = parts[static_cast<std::size_t>(pi)];
        p.relax = have_rest && p.parent_part >= 0 && (p.kind == LimbKind::Spine || p.kind == LimbKind::Head);
    }

    // v0.7.1: passive bones sitting strictly between two simulated trunk parts (e.g. Bip01 Spine1 between Spine and Spine2,
    // Bip01 Neck between Spine2 and Head) plus passive bones directly parented to them (e.g. L/R Clavicle on Neck). Without
    // this, their death-frame bend stayed permanently baked in child_local even after Jolt straightened the trunk and head.
    if (have_rest) {
        std::vector<std::uint8_t> is_bridge(static_cast<std::size_t>(nb), 0);
        for (int pi = 0; pi < np; ++pi) {
            const auto& p = parts[static_cast<std::size_t>(pi)];
            if (!p.relax || p.parent_part < 0) continue;
            const int parent_sb = parts[static_cast<std::size_t>(p.parent_part)].studio_bone;
            const int child_sb = p.studio_bone;
            std::vector<int> chain;
            int cur = out.studio_parent[static_cast<std::size_t>(child_sb)];
            while (cur >= 0 && cur != parent_sb && cur < nb) {
                if (out.bone_to_part[static_cast<std::size_t>(cur)] >= 0) { chain.clear(); break; }
                chain.push_back(cur);
                cur = out.studio_parent[static_cast<std::size_t>(cur)];
            }
            if (cur != parent_sb || chain.empty()) continue;
            std::reverse(chain.begin(), chain.end()); // parent -> child order
            const JPH::Quat pr_inv = rest_rot[static_cast<std::size_t>(parent_sb)].Conjugated();
            const JPH::Quat q_child_rel = (pr_inv * rest_rot[static_cast<std::size_t>(child_sb)]).Normalized();
            const int m = static_cast<int>(chain.size());
            for (int k = 0; k < m; ++k) {
                const int b = chain[static_cast<std::size_t>(k)];
                TrunkBridgeBone br;
                br.studio_bone = b;
                br.parent_part = p.parent_part;
                br.child_part = pi;
                br.weight = static_cast<float>(k + 1) / static_cast<float>(m + 1);
                const JPH::Vec3 rp = pr_inv * (rest_pos_world[static_cast<std::size_t>(b)] - rest_pos_world[static_cast<std::size_t>(parent_sb)]);
                const JPH::Quat rr = (pr_inv * rest_rot[static_cast<std::size_t>(b)]).Normalized();
                br.rest_pos[0] = rp.GetX(); br.rest_pos[1] = rp.GetY(); br.rest_pos[2] = rp.GetZ();
                br.rest_rot[0] = rr.GetX(); br.rest_rot[1] = rr.GetY(); br.rest_rot[2] = rr.GetZ(); br.rest_rot[3] = rr.GetW();
                br.rest_child_rel[0] = q_child_rel.GetX(); br.rest_child_rel[1] = q_child_rel.GetY();
                br.rest_child_rel[2] = q_child_rel.GetZ(); br.rest_child_rel[3] = q_child_rel.GetW();
                out.trunk_bridges.push_back(br);
                is_bridge[static_cast<std::size_t>(b)] = 1;
            }
        }
        for (int b = 0; b < nb; ++b) {
            if (out.bone_to_part[static_cast<std::size_t>(b)] >= 0 || is_bridge[static_cast<std::size_t>(b)]) continue;
            const int par = out.studio_parent[static_cast<std::size_t>(b)];
            if (par >= 0 && par < b && is_bridge[static_cast<std::size_t>(par)]) {
                TrunkBridgeChild bc;
                bc.studio_bone = b;
                bc.bridge_studio_bone = par;
                const JPH::Quat pr_inv = rest_rot[static_cast<std::size_t>(par)].Conjugated();
                const JPH::Vec3 rp = pr_inv * (rest_pos_world[static_cast<std::size_t>(b)] - rest_pos_world[static_cast<std::size_t>(par)]);
                const JPH::Quat rr = (pr_inv * rest_rot[static_cast<std::size_t>(b)]).Normalized();
                bc.rest_pos[0] = rp.GetX(); bc.rest_pos[1] = rp.GetY(); bc.rest_pos[2] = rp.GetZ();
                bc.rest_rot[0] = rr.GetX(); bc.rest_rot[1] = rr.GetY(); bc.rest_rot[2] = rr.GetZ(); bc.rest_rot[3] = rr.GetW();
                out.trunk_children.push_back(bc);
            }
        }
    }

    // v0.7.2: the model's rest pose per bone (relative to its parent), for bones the game has not built when a body is made.
    out.rest_local_pos.assign(static_cast<std::size_t>(nb) * 3, 0.0f);
    out.rest_local_rot.assign(static_cast<std::size_t>(nb) * 4, 0.0f);
    out.has_rest_local.assign(static_cast<std::size_t>(nb), 0);
    for (int b = 0; b < nb; ++b) {
        const StudioBoneInfo& bi = desc.bones[static_cast<std::size_t>(b)];
        if (!bi.has_rest) continue;
        std::memcpy(&out.rest_local_pos[static_cast<std::size_t>(b) * 3], bi.rest_pos, 3 * sizeof(float));
        std::memcpy(&out.rest_local_rot[static_cast<std::size_t>(b) * 4], bi.rest_quat, 4 * sizeof(float));
        out.has_rest_local[static_cast<std::size_t>(b)] = 1;
    }


    // v0.7.2: shoulder, elbow, hip and knee from the model's rest pose. Before, every limb joint was centred on the pose the
    // first NPC of the model died in, with a twist axis from the parent bone's origin to the joint: the hip's "twist" was
    // the sideways line from the pelvis to the hip (hip bending held to +-22 deg of the death pose: stiff legs), and the
    // elbow / knee bent +-55 deg about an arbitrary axis (backwards, sideways, or folded shut when the first death was
    // crouched). VTMB's Bip01 rigs (all 318 humanoid models in the packs) bend elbow and knee about the bone's own Z axis
    // only, the same axis in upper and lower bone, and flexing is a turn about -Z.
    const bool anatomical = have_rest && tuning.anatomical_limbs;
    out.anatomical = anatomical;
    std::vector<AnatomicalJoint> anat(static_cast<std::size_t>(np));
    if (anatomical) {
        auto at = [](int b) { return static_cast<std::size_t>(b); };
        const JPH::Vec3 pelvis_pos = rest_pos_world[at(parts[0].studio_bone)];
        JPH::Vec3 up = JPH::Vec3::sAxisZ();
        for (const auto& p : parts) {
            if (p.kind != LimbKind::Head) continue;
            const JPH::Vec3 d = rest_pos_world[at(p.studio_bone)] - pelvis_pos;
            if (d.Length() > 1.0f) up = d.Normalized();
            break;
        }
        // Forward: from the feet to the toes.
        JPH::Vec3 fwd = JPH::Vec3::sZero();
        for (int b = 0; b < nb; ++b) {
            const int par = out.studio_parent[at(b)];
            if (par < 0 || par >= b) continue;
            const std::string n = to_lower(desc.bones[at(b)].name), pn = to_lower(desc.bones[at(par)].name);
            if (contains(n, "toe") && !contains(n, "nub") && contains(pn, "foot")) {
                fwd += perp_dir(rest_pos_world[at(b)] - rest_pos_world[at(par)], up);
            }
        }
        if (fwd.Length() < 0.5f) {
            fwd = JPH::Vec3::sZero();
            for (const auto& p : parts) {
                if (p.kind == LimbKind::Thigh) fwd += perp_dir(rest_rot[at(p.studio_bone)].RotateAxisY(), up); // Biped: thigh +Y
            }
        }
        fwd = (fwd.Length() > 0.5f) ? perp_dir(fwd, up) : perp_dir(JPH::Vec3(0.0f, -1.0f, 0.0f), up);
        const JPH::Vec3 right = fwd.IsNearZero() ? JPH::Vec3::sZero() : fwd.Cross(up).Normalized();

        for (int pi = 0; pi < np && !fwd.IsNearZero(); ++pi) {
            const auto& p = parts[at(pi)];
            if ((!is_limb(p.kind) && p.kind != LimbKind::Hand) || p.parent_part < 0) continue;
            const auto& pp = parts[at(p.parent_part)];
            const JPH::Quat rp = rest_rot[at(pp.studio_bone)], rc = rest_rot[at(p.studio_bone)];
            const JPH::Vec3 x = rc.RotateAxisX(); // Bip01 bones point along +X
            if ((p.kind == LimbKind::Forearm && pp.kind == LimbKind::UpperArm) ||
                (p.kind == LimbKind::Calf && pp.kind == LimbKind::Thigh)) {
                const JPH::Quat rel = (rp.Conjugated() * rc).Normalized();
                JPH::Vec3 hinge = -rc.RotateAxisZ();
                float rest_flex = 0.0f; // degrees, > 0 = bent
                if (std::sqrt(rel.GetX() * rel.GetX() + rel.GetY() * rel.GetY()) < 0.08f) {
                    const float sgn = rel.GetW() < 0.0f ? -1.0f : 1.0f;
                    rest_flex = -2.0f * std::atan2(sgn * rel.GetZ(), sgn * rel.GetW()) / kDegToRad;
                } else {
                    // Not a one-axis hinge in the rest pose (not a Bip01 rig): bend the way the rest pose is bent.
                    const JPH::Vec3 xp = rp.RotateAxisX();
                    const JPH::Vec3 a = xp.Cross(x);
                    if (a.Length() > 0.05f) {
                        hinge = a.Normalized();
                        rest_flex = std::atan2(a.Length(), xp.Dot(x)) / kDegToRad;
                    }
                    hinge = perp_dir(hinge, x);
                }
                const bool knee = p.kind == LimbKind::Calf;
                const float lo = -3.0f, hi = knee ? 140.0f : 126.0f, side = knee ? 4.0f : 2.5f;
                anat[at(pi)] = make_joint(x, hinge, std::min(lo - rest_flex, 0.0f), std::max(hi - rest_flex, 0.0f), -side, side,
                                          knee ? 6.0f : 8.0f, JPH::ESwingType::Cone);
            } else if (p.kind == LimbKind::Hand) {
                // v0.8.0: the wrist. Clean hinge flex (-42 deg back .. +45 deg palm-wards) so the hand can rest flat on
                // floors/walls without poking through, while tight sideways (+-10 deg, Cone swing) and near-zero twist
                // (+-6 deg: pronation/supination belongs to the forearm) prevent the wrung-out sausage look.
                if (pp.kind != LimbKind::Forearm) continue;
                anat[at(pi)] = make_joint(x, rc.RotateAxisZ() * finger_curl_sgn, -42.0f, 45.0f, -10.0f, 10.0f, 6.0f,
                                          JPH::ESwingType::Cone);
            } else if (p.kind == LimbKind::Thigh || p.kind == LimbKind::UpperArm) {
                float side = (rest_pos_world[at(p.studio_bone)] - rest_pos_world[at(pp.studio_bone)]).Dot(right);
                if (std::fabs(side) < 0.5f) {
                    const std::string n = to_lower(desc.bones[at(p.studio_bone)].name);
                    side = contains(n, " r ") ? 1.0f : contains(n, " l ") ? -1.0f : 0.0f;
                }
                if (side == 0.0f) continue;
                const JPH::Vec3 outward = right * (side > 0.0f ? 1.0f : -1.0f);
                if (p.kind == LimbKind::Thigh) {
                    // Hip: forward 115 / back 20 deg, out 45 / in 20 deg, twist 30.
                    const JPH::Vec3 toward = perp_dir(fwd, x);
                    if (toward.IsNearZero()) continue;
                    const JPH::Vec3 z = x.Cross(toward).Normalized();
                    const bool out_pos = (-z).Dot(outward) >= 0.0f;
                    anat[at(pi)] = make_joint(x, z, -20.0f, 115.0f, out_pos ? -20.0f : -45.0f, out_pos ? 45.0f : 20.0f, 30.0f,
                                              JPH::ESwingType::Pyramid);
                } else {
                    // Shoulder: down to just past hanging at the side, up to ~65 deg above level; forward 100 / back 45
                    // deg; twist 45. `down`: the rest arm's angle from hanging straight down.
                    const float down = std::acos(std::clamp(x.Dot(-up), -1.0f, 1.0f)) / kDegToRad;
                    JPH::Vec3 toward = perp_dir(up, x);
                    if (toward.IsNearZero()) toward = perp_dir(outward, x);
                    if (toward.IsNearZero()) continue;
                    const JPH::Vec3 z = x.Cross(toward).Normalized();
                    const bool fwd_pos = (-z).Dot(fwd) >= 0.0f;
                    anat[at(pi)] = make_joint(x, z, -down - 5.0f, 155.0f - down, fwd_pos ? -45.0f : -100.0f, fwd_pos ? 100.0f : 45.0f,
                                              45.0f, JPH::ESwingType::Pyramid);
                }
            }
        }

        // Helper bones at the elbow / knee (Bip01 L Elbow on the upper arm, Bip01 L Knee on the thigh): a passive child of
        // the upper bone sitting on the lower bone's joint. Rigid on the upper bone they kept the bend of the moment of
        // death, and the skin around the joint folded in when the joint bent further.
        for (int pi = 0; pi < np; ++pi) {
            const auto& p = parts[at(pi)];
            if (p.parent_part < 0 || (p.kind != LimbKind::Forearm && p.kind != LimbKind::Calf && p.kind != LimbKind::Hand)) continue;
            const auto& pp = parts[at(p.parent_part)];
            if (pp.kind != LimbKind::UpperArm && pp.kind != LimbKind::Thigh && !(p.kind == LimbKind::Hand && pp.kind == LimbKind::Forearm)) continue;
            const int psb = pp.studio_bone, csb = p.studio_bone;
            const float len = (rest_pos_world[at(csb)] - rest_pos_world[at(psb)]).Length();
            const JPH::Quat rp_inv = rest_rot[at(psb)].Conjugated();
            const JPH::Quat qc = (rp_inv * rest_rot[at(csb)]).Normalized();
            const float ac = 2.0f * std::acos(std::clamp(std::fabs(qc.GetW()), 0.0f, 1.0f));
            for (int b = 0; b < nb; ++b) {
                if (out.bone_to_part[at(b)] >= 0 || out.studio_parent[at(b)] != psb) continue;
                if ((rest_pos_world[at(b)] - rest_pos_world[at(csb)]).Length() > std::max(0.6f, 0.06f * len)) continue;
                LimbHelperBone h;
                h.studio_bone = b;
                h.parent_part = p.parent_part;
                h.child_part = pi;
                const JPH::Quat qh = (rp_inv * rest_rot[at(b)]).Normalized();
                const float ah = 2.0f * std::acos(std::clamp(std::fabs(qh.GetW()), 0.0f, 1.0f));
                h.share = (ac > 4.0f * kDegToRad) ? std::clamp(ah / ac, 0.2f, 0.8f) : 0.5f;
                if (p.kind == LimbKind::Hand) h.share = 0.25f; // Bip01 L/R Wrist: gentle cuff transition without curving the forearm
                out.limb_helpers.push_back(h);
            }
        }
    }

    for (int pi = 0; pi < np; ++pi) {
        const auto& p = parts[static_cast<std::size_t>(pi)];
        auto& part = settings->mParts[static_cast<std::size_t>(pi)];
        part.SetShape(make_limb_shape(p, anatomical));
        part.mPosition = ref_pos[static_cast<std::size_t>(pi)];
        part.mRotation = ref_rot[static_cast<std::size_t>(pi)];
        part.mMotionType = JPH::EMotionType::Dynamic;
        // Swept only while a part moves more than ~3/4 of its thickness in a step (free cost otherwise): fast limbs do not
        // tunnel through thin static props (a dumpster's floor plate, railings, signs).
        part.mMotionQuality = JPH::EMotionQuality::LinearCast;
        part.mObjectLayer = kObjLayerMoving;
        part.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
        part.mMassPropertiesOverride.mMass = p.mass_kg * mass_scale;
        part.mFriction = friction;
        part.mRestitution = restitution;
        part.mLinearDamping = lin_damp;
        part.mAngularDamping = ang_damp;
        if (out.hands > 0) {
            // v0.8.0: two more bodies on light wrist joints: a few more solver steps (Jolt's defaults: 10 velocity / 2
            // position) keep the joints together and resolve a landing's penetration within the step. Jolt uses the most any
            // body of a touching island asks for, so ragdolls without hands are unchanged.
            part.mNumVelocityStepsOverride = 12;
            part.mNumPositionStepsOverride = 4;
        }

        if (p.parent_part >= 0) {
            auto* c = new JPH::SwingTwistConstraintSettings();
            c->mSpace = JPH::EConstraintSpace::WorldSpace;
            c->mPosition1 = ref_pos[static_cast<std::size_t>(pi)];
            c->mPosition2 = ref_pos[static_cast<std::size_t>(pi)];

            // Twist axis along parent -> child direction (or child X axis if coincident).
            JPH::Vec3 twist = JPH::Vec3(ref_pos[static_cast<std::size_t>(pi)] - ref_pos[static_cast<std::size_t>(p.parent_part)]);
            if (twist.LengthSq() > 1e-4f) {
                twist = twist.Normalized();
            } else {
                twist = ref_rot[static_cast<std::size_t>(pi)].RotateAxisX();
            }
            JPH::Vec3 plane = twist.GetNormalizedPerpendicular();
            c->mTwistAxis1 = c->mTwistAxis2 = twist;
            c->mPlaneAxis1 = c->mPlaneAxis2 = plane;
            if (p.relax) {
                // Same pivot and axes on the parent; on the child the frame the parent's would be in if the child stood
                // at the rest pose relative to it (R2 = R1 * q_rest  <=>  both frames coincide).
                const auto& pp = parts[static_cast<std::size_t>(p.parent_part)];
                const JPH::Quat r1 = ref_rot[static_cast<std::size_t>(p.parent_part)];
                const JPH::Quat q_rest = (rest_rot[static_cast<std::size_t>(pp.studio_bone)].Conjugated() *
                                          rest_rot[static_cast<std::size_t>(p.studio_bone)]).Normalized();
                const JPH::Vec3 com1 = settings->mParts[static_cast<std::size_t>(p.parent_part)].GetShape()->GetCenterOfMass();
                const JPH::Vec3 com2 = part.GetShape()->GetCenterOfMass();
                const JPH::Vec3 t1 = r1.Conjugated() * twist;
                const JPH::Vec3 n1 = r1.Conjugated() * plane;
                c->mSpace = JPH::EConstraintSpace::LocalToBodyCOM;
                c->mPosition1 = JPH::RVec3(r1.Conjugated() * JPH::Vec3(ref_pos[static_cast<std::size_t>(pi)] -
                                                                         ref_pos[static_cast<std::size_t>(p.parent_part)]) - com1);
                c->mPosition2 = JPH::RVec3(-com2);
                c->mTwistAxis1 = t1;
                c->mPlaneAxis1 = n1;
                c->mTwistAxis2 = (q_rest.Conjugated() * t1).Normalized();
                c->mPlaneAxis2 = (q_rest.Conjugated() * n1).Normalized();
            }

            float hy = 0.0f, hz = 0.0f, tmin = 0.0f, tmax = 0.0f, fric_torque = 2.0f;
            joint_limits_for(p.kind, hy, hz, tmin, tmax, fric_torque);
            const AnatomicalJoint& aj = anat[static_cast<std::size_t>(pi)];
            if (aj.ok) {
                ++out.anatomical_joints;
                // v0.7.2: frames from the rest pose (the pivot as before: the joint where this NPC's bones are).
                const auto& pp = parts[static_cast<std::size_t>(p.parent_part)];
                const JPH::Quat r1 = ref_rot[static_cast<std::size_t>(p.parent_part)];
                const JPH::Vec3 com1 = settings->mParts[static_cast<std::size_t>(p.parent_part)].GetShape()->GetCenterOfMass();
                const JPH::Vec3 com2 = part.GetShape()->GetCenterOfMass();
                c->mSpace = JPH::EConstraintSpace::LocalToBodyCOM;
                c->mPosition1 = JPH::RVec3(r1.Conjugated() * JPH::Vec3(ref_pos[static_cast<std::size_t>(pi)] -
                                                                         ref_pos[static_cast<std::size_t>(p.parent_part)]) - com1);
                c->mPosition2 = JPH::RVec3(-com2);
                const JPH::Quat f1 = (rest_rot[static_cast<std::size_t>(pp.studio_bone)].Conjugated() * aj.frame_world * aj.centre).Normalized();
                const JPH::Quat f2 = (rest_rot[static_cast<std::size_t>(p.studio_bone)].Conjugated() * aj.frame_world).Normalized();
                c->mTwistAxis1 = f1.RotateAxisX();
                c->mPlaneAxis1 = f1.RotateAxisY();
                c->mTwistAxis2 = f2.RotateAxisX();
                c->mPlaneAxis2 = f2.RotateAxisY();
                c->mSwingType = aj.swing;
                hy = aj.half_y; // Jolt's normal half cone: the turn about our Y (see AnatomicalJoint)
                hz = aj.half_z; // Jolt's plane half cone: the turn about our Z (the hinge / main swing)
                tmin = aj.twist_min;
                tmax = aj.twist_max;
                // Crisp joint friction: avoids limp noodle wrists/elbows while still letting arms settle naturally.
                fric_torque = (p.kind == LimbKind::Hand) ? 0.38f : (p.kind == LimbKind::UpperArm) ? 2.4f : (p.kind == LimbKind::Forearm) ? 1.8f
                            : (p.kind == LimbKind::Thigh) ? 3.0f : 2.0f;
            }
            c->mNormalHalfConeAngle = hy;
            c->mPlaneHalfConeAngle = hz;
            c->mTwistMinAngle = tmin;
            c->mTwistMaxAngle = tmax;
            c->mMaxFrictionTorque = fric_torque * joint_fric_mult;
            // Motor settings used when a knocked-down body gets its muscles back to rise (motors stay Off for Dead).
            c->mSwingMotorSettings = JPH::MotorSettings(motor_freq, motor_damp);
            c->mTwistMotorSettings = JPH::MotorSettings(motor_freq, motor_damp);
            part.mToParent = c;
        }
    }

    if (out.hands > 0) {
        // v0.8.0: Jolt's Stabilize() evens the masses along every chain (parent / child within 0.8..1.2): each 0.45 kg hand
        // became a 4.4 kg one and the whole arm a third heavier. Same two rules here, but a hand stays a light leaf (35 % of
        // its forearm), and the inertia rule is applied to the final masses.
        stabilize_with_light_hands(*settings, parts, 0.35f);
    } else {
        settings->Stabilize();
    }
    if (anatomical) {
        // v0.7.2: parts that overlap in the standing pose never collide with each other (VTMB's torso hitboxes reach over
        // the shoulders, the hips and the head: the solver kept pushing arms, head and thighs out of them); all others do,
        // so a forearm still lies on the chest instead of sinking into it and the legs do not pass through each other.
        std::vector<JPH::Mat44> rest_mats(static_cast<std::size_t>(np));
        for (int pi = 0; pi < np; ++pi) {
            const int sb = parts[static_cast<std::size_t>(pi)].studio_bone;
            rest_mats[static_cast<std::size_t>(pi)] = JPH::Mat44::sRotationTranslation(
                rest_rot[static_cast<std::size_t>(sb)], rest_pos_world[static_cast<std::size_t>(sb)] * kSourceToJolt);
        }
        settings->DisableParentChildCollisions(rest_mats.data(), 0.0f);
        // v0.8.0: a hand collides with the world, props and doors, not with its own body. A trunk lying on a hand pressed it
        // into the floor (a 1.4 kg body under ~25 kg): the solver let the wrist come apart by up to 3.4 in.
        if (out.hands > 0 && !settings->mParts.empty()) {
            auto* table = const_cast<JPH::GroupFilterTable*>(
                static_cast<const JPH::GroupFilterTable*>(settings->mParts[0].mCollisionGroup.GetGroupFilter()));
            for (int pi = 0; pi < np && table; ++pi) {
                if (parts[static_cast<std::size_t>(pi)].kind != LimbKind::Hand) continue;
                for (int pj = 0; pj < np; ++pj) {
                    if (pj != pi) table->DisableCollision(static_cast<JPH::CollisionGroup::SubGroupID>(pi),
                                                          static_cast<JPH::CollisionGroup::SubGroupID>(pj));
                }
            }
        }
    } else {
        settings->DisableParentChildCollisions();
    }
    settings->CalculateBodyIndexToConstraintIndex();

    out.parts = std::move(parts);
    out.settings = settings;
    return true;
}

std::shared_ptr<const RagdollTemplate> RagdollTemplateCache::get_or_build(
    const void* studio_hdr, const float* initial_bones_world, int bone_count, const RagdollTuning& tuning)
{
    if (!studio_hdr) return nullptr;
    auto it = cache_.find(studio_hdr);
    if (it != cache_.end()) return it->second;

    StudioModelDesc desc;
    if (!read_studio_model_desc(studio_hdr, desc)) return nullptr;
    if (bone_count > 0 && static_cast<int>(desc.bones.size()) > bone_count) return nullptr;

    auto tmpl = std::make_shared<RagdollTemplate>();
    if (!build_ragdoll_template_from_desc(desc, initial_bones_world, *tmpl, tuning)) return nullptr;
    cache_.emplace(studio_hdr, tmpl);
    return tmpl;
}

void RagdollTemplateCache::clear() {
    cache_.clear();
}

} // namespace jr
