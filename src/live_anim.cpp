#include "live_anim.h"
#include "hit_rig.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>

namespace jr {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDegToRad = kPi / 180.0f;

std::string normalized_bone_name(const std::string& s) {
    std::string r = s;
    for (char& c : r) c = (c == '_') ? ' ' : static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return r;
}

bool ends_with(const std::string& s, const char* tail) {
    const std::size_t n = std::strlen(tail);
    return s.size() >= n && s.compare(s.size() - n, n, tail) == 0;
}

// How each joint's spring behaves: natural frequency (rad/s), damping ratio, and the most it may ever turn (degrees).
// The pelvis and spine are heavy and well damped; the arms hang loose and swing past their rest before they settle.
struct JointFeel {
    float frequency, damping, limit;
};
constexpr JointFeel kFeel[kReactJoints] = {
    {10.0f, 0.80f, 10.0f},                          // pelvis
    {11.0f, 0.74f, 12.0f}, {11.0f, 0.72f, 12.0f}, {11.5f, 0.70f, 13.0f}, // spine, spine1, spine2
    {13.5f, 0.68f, 20.0f}, {14.5f, 0.64f, 34.0f},   // neck, head
    {13.0f, 0.70f, 18.0f}, {13.0f, 0.70f, 18.0f},   // clavicles
    {9.0f, 0.50f, 55.0f},  {9.0f, 0.50f, 55.0f},    // upper arms
    {10.0f, 0.48f, 60.0f}, {10.0f, 0.48f, 60.0f},   // forearms
    {13.0f, 0.48f, 45.0f}, {13.0f, 0.48f, 45.0f},   // hands
    {11.0f, 0.82f, 18.0f}, {11.0f, 0.82f, 18.0f},   // thighs
    {11.0f, 0.82f, 22.0f}, {11.0f, 0.82f, 22.0f},   // calves
};
constexpr float kMoveLimit = 6.5f; // inches the pelvis may leave its animated place

// The peak of a damped spring that is flicked from rest with unit speed, times its frequency.
float peak_factor(float damping) {
    const float z = std::clamp(damping, 0.05f, 0.98f);
    return std::exp(-z * std::acos(z) / std::sqrt(1.0f - z * z));
}

JPH::Quat from_rotation_vector(JPH::Vec3Arg v) {
    const float a = v.Length();
    if (!(a > 1e-6f)) return JPH::Quat::sIdentity();
    return JPH::Quat::sRotation(v / a, a);
}

JPH::Vec3 to_rotation_vector(JPH::QuatArg q_in) {
    JPH::Quat q = q_in.GetW() < 0.0f ? -q_in : q_in;
    const JPH::Vec3 v(q.GetX(), q.GetY(), q.GetZ());
    const float s = v.Length();
    if (!(s > 1e-6f)) return JPH::Vec3::sZero();
    return v / s * (2.0f * std::atan2(s, q.GetW()));
}

// Eases towards `limit` instead of stopping dead at it.
JPH::Vec3 soft_limit(JPH::Vec3Arg v, float limit) {
    const float n = v.Length();
    if (!(n > 1e-6f) || !(limit > 0.0f)) return JPH::Vec3::sZero();
    return v * (limit * std::tanh(n / limit) / n);
}

JPH::Vec3 unit_or(JPH::Vec3Arg v, JPH::Vec3Arg fallback) {
    const float n = v.Length();
    return (std::isfinite(n) && n > 1e-4f) ? v / n : JPH::Vec3(fallback);
}

JPH::Vec3 flat(JPH::Vec3Arg v) { return JPH::Vec3(v.GetX(), v.GetY(), 0.0f); }

// The shortest turn that takes direction `from` to direction `to`.
JPH::Quat turn_between(JPH::Vec3Arg from, JPH::Vec3Arg to) {
    const JPH::Vec3 a = unit_or(from, JPH::Vec3::sAxisX()), b = unit_or(to, a);
    const JPH::Vec3 c = a.Cross(b);
    const float s = c.Length(), d = a.Dot(b);
    if (s < 1e-6f) return JPH::Quat::sIdentity(); // (a half turn cannot happen between neighbouring poses)
    return JPH::Quat::sRotation(c / s, std::atan2(s, d));
}

void turn_bones(std::vector<BoneTRS>& w, const std::vector<int>& bones, JPH::Vec3Arg pivot, JPH::QuatArg q) {
    for (int b : bones) {
        BoneTRS& t = w[static_cast<std::size_t>(b)];
        t.pos = pivot + q * (t.pos - pivot);
        t.rot = (q * t.rot).Normalized();
    }
}

// The way the character faces: forward = (left hip - right hip) x up. Taken from the pose itself, so a reaction turns
// with an NPC that turns while it still plays out.
JPH::Quat facing_of(const ReactRig& rig, const std::vector<BoneTRS>& w) {
    const JPH::Vec3 left = flat(w[static_cast<std::size_t>(rig.joint[kJointThighL])].pos -
                                w[static_cast<std::size_t>(rig.joint[kJointThighR])].pos);
    const JPH::Vec3 fwd = left.Cross(JPH::Vec3::sAxisZ());
    if (!(fwd.LengthSq() > 1e-4f)) return JPH::Quat::sIdentity();
    return JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), std::atan2(fwd.GetY(), fwd.GetX()));
}

float segment_distance(JPH::Vec3Arg p, JPH::Vec3Arg a, JPH::Vec3Arg b, float* along = nullptr) {
    const JPH::Vec3 ab = b - a;
    const float l2 = ab.LengthSq();
    const float t = l2 > 1e-6f ? std::clamp((p - a).Dot(ab) / l2, 0.0f, 1.0f) : 0.0f;
    if (along) *along = t;
    return (p - (a + ab * t)).Length();
}

} // namespace

JPH::Quat react_facing(const ReactRig& rig, const std::vector<BoneTRS>& w) { return facing_of(rig, w); }

bool build_react_rig(const std::vector<std::string>& bone_names, const std::vector<int>& parents, ReactRig& out) {
    out = ReactRig{};
    const int n = static_cast<int>(std::min(bone_names.size(), parents.size()));
    if (n <= 0 || n > 512) return false;
    out.bone_count = n;
    out.parents.assign(parents.begin(), parents.begin() + n);
    for (int& j : out.joint) j = -1;

    static const char* const kNames[kReactJoints] = {
        " pelvis", " spine", " spine1", " spine2", " neck", " head",
        " l clavicle", " r clavicle", " l upperarm", " r upperarm", " l forearm", " r forearm", " l hand", " r hand",
        " l thigh", " r thigh", " l calf", " r calf",
    };
    std::vector<std::string> names(static_cast<std::size_t>(n));
    for (int b = 0; b < n; ++b) names[static_cast<std::size_t>(b)] = normalized_bone_name(bone_names[static_cast<std::size_t>(b)]);
    for (int b = 0; b < n; ++b) {
        const std::string& s = names[static_cast<std::size_t>(b)];
        if (s.compare(0, 3, "bip") != 0) continue;
        for (int j = 0; j < kReactJoints; ++j) {
            if (out.joint[j] < 0 && ends_with(s, kNames[j])) out.joint[j] = b;
        }
        if (out.foot[0] < 0 && ends_with(s, " l foot")) out.foot[0] = b;
        if (out.foot[1] < 0 && ends_with(s, " r foot")) out.foot[1] = b;
    }
    for (int j : {static_cast<int>(kJointPelvis), static_cast<int>(kJointHead), static_cast<int>(kJointUpperArmL),
                  static_cast<int>(kJointUpperArmR), static_cast<int>(kJointForearmL), static_cast<int>(kJointForearmR),
                  static_cast<int>(kJointThighL), static_cast<int>(kJointThighR), static_cast<int>(kJointCalfL),
                  static_cast<int>(kJointCalfR)}) {
        if (out.joint[j] < 0) return false;
    }
    if (out.foot[0] < 0 || out.foot[1] < 0) return false;
    if (out.joint[kJointSpine2] < 0 && out.joint[kJointSpine1] < 0 && out.joint[kJointSpine] < 0) return false;
    for (int b = 0; b < n; ++b) {
        if (out.parents[static_cast<std::size_t>(b)] >= b) return false; // parents come first in every studio model
    }

    // The bones below `top`, leaving out whole branches that start at a bone in `cut`.
    auto below = [&](int top, const std::vector<int>& cut) {
        std::vector<int> list;
        if (top < 0) return list;
        std::vector<std::uint8_t> in(static_cast<std::size_t>(n), 0);
        for (int b = top; b < n; ++b) {
            const int p = out.parents[static_cast<std::size_t>(b)];
            const bool under = b == top || (p >= 0 && in[static_cast<std::size_t>(p)]);
            if (!under || std::find(cut.begin(), cut.end(), b) != cut.end()) continue;
            in[static_cast<std::size_t>(b)] = 1;
            list.push_back(b);
        }
        return list;
    };
    const std::vector<int> legs = {out.joint[kJointThighL], out.joint[kJointThighR]};
    // VTMB's skeletons hang the clavicles on the NECK: turning the neck must not swing the arms.
    const std::vector<int> arm_tops = {
        out.joint[kJointClavL] >= 0 ? out.joint[kJointClavL] : out.joint[kJointUpperArmL],
        out.joint[kJointClavR] >= 0 ? out.joint[kJointClavR] : out.joint[kJointUpperArmR]};
    for (int j = 0; j < kReactJoints; ++j) {
        if (j == kJointPelvis) continue;
        if (j == kJointSpine || j == kJointSpine1 || j == kJointSpine2) out.moved[j] = below(out.joint[j], legs);
        else if (j == kJointNeck) out.moved[j] = below(out.joint[j], arm_tops);
        else out.moved[j] = below(out.joint[j], {});
    }
    out.body = below(out.joint[kJointPelvis], {});
    out.moved[kJointPelvis] = out.body;
    for (int s = 0; s < 2; ++s) out.foot_bones[s] = below(out.foot[s], {});

    auto helper = [&](const char* tail, int under_joint, int follows, float share) {
        if (under_joint < 0) return;
        for (int b = 0; b < n; ++b) {
            if (out.parents[static_cast<std::size_t>(b)] == out.joint[under_joint] && ends_with(names[static_cast<std::size_t>(b)], tail)) {
                ReactRig::Helper h;
                h.bone = b;
                h.follows = follows;
                h.share = share;
                h.moved = below(b, {});
                out.helpers.push_back(std::move(h));
            }
        }
    };
    helper(" l elbow", kJointUpperArmL, kJointForearmL, 0.5f);
    helper(" r elbow", kJointUpperArmR, kJointForearmR, 0.5f);
    helper(" l wrist", kJointForearmL, kJointHandL, 0.5f);
    helper(" r wrist", kJointForearmR, kJointHandR, 0.5f);
    helper(" l knee", kJointThighL, kJointCalfL, 0.5f);
    helper(" r knee", kJointThighR, kJointCalfR, 0.5f);
    helper(" l ankle", kJointCalfL, kReactJoints + 0, 0.5f);
    helper(" r ankle", kJointCalfR, kReactJoints + 1, 0.5f);
    return true;
}

// ---- HitReaction ----

float HitReaction::next_unit() {
    rng_ ^= rng_ << 13;
    rng_ ^= rng_ >> 17;
    rng_ ^= rng_ << 5;
    return static_cast<float>(rng_ & 0xFFFFu) / 32767.5f - 1.0f;
}

void HitReaction::clear() {
    for (Spring& s : joint_) { s.x = JPH::Vec3::sZero(); s.v = JPH::Vec3::sZero(); }
    move_ = move_v_ = JPH::Vec3::sZero();
    kicks_.clear();
    quiet_ = 0.0f;
    accumulator_ = 0.0f;
    active_ = false;
    rig_.reset();
}

bool HitReaction::physical() const { return rig_ && rig_->built(); }

float HitReaction::joint_degrees(int joint) const {
    return (joint >= 0 && joint < kReactJoints) ? joint_[joint].x.Length() / kDegToRad : 0.0f;
}

ReactZone HitReaction::classify(const ReactRig& rig, const std::vector<BoneTRS>& w, const float point[3], bool has_point) {
    if (!has_point || static_cast<int>(w.size()) < rig.bone_count) return ReactZone::Chest;
    const JPH::Vec3 p(point[0], point[1], point[2]);
    if (!std::isfinite(p.LengthSq())) return ReactZone::Chest;
    auto at = [&](int b) { return w[static_cast<std::size_t>(b)].pos; };
    auto J = [&](int j, int fallback) { return rig.joint[j] >= 0 ? rig.joint[j] : fallback; };
    const int pelvis = rig.joint[kJointPelvis], head = rig.joint[kJointHead];
    const int upper = J(kJointSpine2, J(kJointSpine1, J(kJointSpine, pelvis)));
    // Where the chest ends (a model without a neck bone: well below the head).
    const JPH::Vec3 neck_at = rig.joint[kJointNeck] >= 0 ? at(rig.joint[kJointNeck]) : at(upper) + (at(head) - at(upper)) * 0.6f;

    ReactZone best = ReactZone::Chest;
    float best_d = 1e30f;
    // Distance to the bone's line minus how thick the body is there.
    auto consider = [&](ReactZone z, JPH::Vec3Arg a, JPH::Vec3Arg b, float radius) {
        const float d = segment_distance(p, a, b) - radius;
        if (d < best_d) { best_d = d; best = z; }
    };
    const JPH::Vec3 skull = at(head) + unit_or(at(head) - neck_at, JPH::Vec3::sAxisZ()) * 6.0f;
    consider(ReactZone::Head, at(head), skull, 4.5f);
    consider(ReactZone::Chest, at(upper), neck_at, 6.5f);
    consider(ReactZone::Gut, at(pelvis), at(upper), 6.0f);
    for (int s = 0; s < 2; ++s) {
        const int ua = rig.joint[kJointUpperArmL + s], fa = rig.joint[kJointForearmL + s];
        const int hand = rig.joint[kJointHandL + s];
        const int thigh = rig.joint[kJointThighL + s], calf = rig.joint[kJointCalfL + s], foot = rig.foot[s];
        const JPH::Vec3 hand_at = hand >= 0 ? at(hand) : at(fa) + (at(fa) - at(ua)) * 0.9f;
        const JPH::Vec3 fingers = hand_at + unit_or(hand_at - at(fa), -JPH::Vec3::sAxisZ()) * 6.0f;
        const JPH::Vec3 mid_upper = at(ua) + (at(fa) - at(ua)) * 0.4f;
        consider(s == 0 ? ReactZone::ShoulderL : ReactZone::ShoulderR, at(ua), mid_upper, 4.0f);
        consider(s == 0 ? ReactZone::ArmL : ReactZone::ArmR, mid_upper, at(fa), 2.5f);
        consider(s == 0 ? ReactZone::ArmL : ReactZone::ArmR, at(fa), fingers, 2.2f);
        consider(s == 0 ? ReactZone::LegL : ReactZone::LegR, at(thigh), at(calf), 3.8f);
        consider(s == 0 ? ReactZone::LegL : ReactZone::LegR, at(calf), at(foot), 2.8f);
    }
    return best_d > 24.0f ? ReactZone::Chest : best; // the game's hit point is nowhere near this pose: a body hit
}

// What each part of the body does. All peaks are in degrees (inches for the pelvis offset) for strength 1; the springs
// turn them into motion. Directions are worked out from where the blow struck and the way it travels:
//   lean(d)      tips the part's top end towards d
//   swing(t, d)  swings the end that points along t towards d
//   torque(j)    turns joint j the way a force along the blow at the hit point would
void HitReaction::add(const ReactRig& rig, const std::vector<BoneTRS>& w, const ReactHit& hit) {
    if (static_cast<int>(w.size()) < rig.bone_count || !std::isfinite(hit.strength) || hit.strength <= 0.0f) return;
    constexpr float kGain = 1.12f; // the size of every reaction at strength 1
    const float s = std::clamp(hit.strength, 0.05f, 2.5f) * kGain;
    const ReactZone zone = classify(rig, w, hit.point, hit.has_point);
    const JPH::Quat facing = facing_of(rig, w);
    const JPH::Quat to_local = facing.Conjugated();
    const JPH::Vec3 up = JPH::Vec3::sAxisZ();
    const JPH::Vec3 fwd = facing * JPH::Vec3::sAxisX();
    const JPH::Vec3 left = facing * JPH::Vec3::sAxisY();
    const JPH::Vec3 dir = unit_or(JPH::Vec3(hit.dir[0], hit.dir[1], hit.dir[2]), -fwd);
    const JPH::Vec3 dh = unit_or(flat(dir), -fwd);

    auto bone = [&](int j) { return rig.joint[j]; };
    auto pos = [&](int b) { return w[static_cast<std::size_t>(b)].pos; };
    const int pelvis = bone(kJointPelvis);
    const int upper = bone(kJointSpine2) >= 0 ? bone(kJointSpine2) : (bone(kJointSpine1) >= 0 ? bone(kJointSpine1) : bone(kJointSpine));
    const JPH::Vec3 struck = hit.has_point ? JPH::Vec3(hit.point[0], hit.point[1], hit.point[2]) : pos(upper) + up * 6.0f;

    const bool push = hit.style == ReactStyle::Push;
    const bool shudder = hit.style == ReactStyle::Shudder;
    // v0.8.2: a blow that strikes moves the upper body through the Jolt active ragdoll; the springs keep the hips and legs.
    bool phys = false;
    if (hit.style == ReactStyle::Shot && physics_) {
        if (!rig_ || !rig_->built()) {
            rig_ = std::make_shared<HitRig>();
            if (!rig_->build(rig, w, phys_tuning_)) rig_.reset();
        }
        phys = rig_ != nullptr;
    }
    const float stiffness = push ? 0.72f : (shudder ? 1.9f : 1.0f);
    const float window = push ? 0.17f : (shudder ? 0.025f : 0.055f);
    const float onset = push ? 1.6f : 1.0f; // a shove unrolls through the body more slowly than a bullet's jolt

    // A turn about a world axis that peaks at `degrees`.
    auto turn = [&](int j, JPH::Vec3Arg axis, float degrees, float delay) {
        if (rig.joint[j] < 0 || rig.moved[j].empty()) return;
        if (phys && j != kJointPelvis && j < kJointThighL) return; // the active ragdoll moves it
        const JPH::Vec3 a = unit_or(axis, JPH::Vec3::sZero());
        if (!(a.LengthSq() > 0.5f)) return;
        Spring& sp = joint_[j];
        const float zeta = shudder ? 0.30f : kFeel[j].damping;
        sp.frequency = kFeel[j].frequency * stiffness;
        sp.damping = zeta;
        const JPH::Vec3 wobble(next_unit(), next_unit(), next_unit());
        const JPH::Vec3 varied = unit_or(a + wobble * 0.10f, a); // no two hits move a body exactly alike
        const float amount = degrees * kDegToRad * s * (1.0f + 0.10f * next_unit());
        Kick k;
        k.joint = j;
        k.dv = (to_local * varied) * (amount * sp.frequency / peak_factor(zeta));
        k.delay = delay * onset;
        k.window = window;
        kicks_.push_back(k);
    };
    auto shift = [&](JPH::Vec3Arg world_dir, float inches, float delay) {
        if (shudder) return;
        move_frequency_ = 9.0f * stiffness;
        Kick k;
        k.joint = -1;
        k.dv = (to_local * unit_or(world_dir, JPH::Vec3::sZero())) * (inches * s * move_frequency_ / peak_factor(move_damping_));
        k.delay = delay * onset;
        k.window = window * 1.4f;
        kicks_.push_back(k);
    };
    auto lean = [&](JPH::Vec3Arg towards) { return up.Cross(unit_or(flat(towards), fwd)); };
    auto swing = [&](JPH::Vec3Arg tip, JPH::Vec3Arg towards) { return unit_or(tip, -up).Cross(unit_or(towards, fwd)); };
    // The way the bone below joint j points (its child's side).
    auto tip_of = [&](int j) -> JPH::Vec3 {
        const int side = (j >= kJointClavL) ? ((j - kJointClavL) % 2) : 0;
        switch (j) {
        case kJointClavL: case kJointClavR: return pos(bone(kJointUpperArmL + side)) - pos(bone(j) >= 0 ? bone(j) : pelvis);
        case kJointUpperArmL: case kJointUpperArmR: return pos(bone(kJointForearmL + side)) - pos(bone(j));
        case kJointForearmL: case kJointForearmR: {
            const int h = bone(kJointHandL + side);
            return h >= 0 ? pos(h) - pos(bone(j)) : pos(bone(j)) - pos(bone(kJointUpperArmL + side));
        }
        case kJointHandL: case kJointHandR: return pos(bone(j)) - pos(bone(kJointForearmL + side));
        case kJointThighL: case kJointThighR: return pos(bone(kJointCalfL + ((j - kJointThighL) % 2))) - pos(bone(j));
        case kJointCalfL: case kJointCalfR: return pos(rig.foot[(j - kJointCalfL) % 2]) - pos(bone(j));
        default: return up;
        }
    };
    auto torque = [&](int j) {
        if (bone(j) < 0) return JPH::Vec3(JPH::Vec3::sZero());
        // The lever from the joint to the hit, steadied along the bone so a hit right at the joint still turns it.
        const JPH::Vec3 lever = (struck - pos(bone(j))) + unit_or(tip_of(j), up) * 5.0f;
        return JPH::Vec3(unit_or(lever.Cross(dir), swing(tip_of(j), dir)));
    };
    // How far to the side of the spine the hit landed: -1 (the character's right) .. 1, turned into a twist about the
    // vertical (positive = anticlockwise seen from above).
    const float lateral = std::clamp((struck - pos(upper)).Dot(left) / 7.0f, -1.0f, 1.0f);
    const float twist_sign = flat(struck - pos(upper)).Cross(dh).GetZ() >= 0.0f ? 1.0f : -1.0f;
    const float twist = twist_sign * std::fabs(lateral);
    auto twist_trunk = [&](float degrees, float delay) {
        turn(kJointSpine2, up * twist_sign, degrees * std::fabs(twist), delay);
        turn(kJointSpine1, up * twist_sign, degrees * 0.75f * std::fabs(twist), delay + 0.012f);
        turn(kJointSpine, up * twist_sign, degrees * 0.45f * std::fabs(twist), delay + 0.022f);
    };
    // The arms' inertia: when the trunk is knocked one way, they trail behind and then swing after it.
    auto arms_trail = [&](float degrees, float out_degrees, float elbow_degrees, float delay) {
        for (int side = 0; side < 2; ++side) {
            const int ua = kJointUpperArmL + side, fa = kJointForearmL + side, ha = kJointHandL + side;
            const JPH::Vec3 outward = side == 0 ? left : -left;
            turn(ua, swing(tip_of(ua), -dh), degrees, delay);
            turn(ua, swing(tip_of(ua), outward), out_degrees, delay + 0.015f);
            turn(fa, swing(tip_of(fa), fwd), elbow_degrees, delay + 0.045f);
            if (bone(ha) >= 0) turn(ha, swing(tip_of(ha), -dh), degrees * 0.9f, delay + 0.075f);
        }
    };

    if (shudder) {
        // A dead body: the physics already moves it; this is only the tremor that makes a body hit readable.
        if (zone == ReactZone::Head) {
            turn(kJointHead, torque(kJointHead), 7.0f, 0.0f);
            turn(kJointNeck, torque(kJointNeck), 3.5f, 0.008f);
        } else if (zone == ReactZone::Chest || zone == ReactZone::Gut || zone == ReactZone::ShoulderL || zone == ReactZone::ShoulderR) {
            const int first = zone == ReactZone::Gut ? kJointSpine : kJointSpine2;
            turn(first, torque(first), 2.6f, 0.0f);
            turn(kJointSpine1, torque(kJointSpine1), 1.8f, 0.012f);
            turn(kJointHead, -torque(kJointSpine2), 2.2f, 0.035f);
            if (zone == ReactZone::ShoulderL || zone == ReactZone::ShoulderR) {
                const int c = kJointClavL + (zone == ReactZone::ShoulderL ? 0 : 1);
                turn(c, swing(tip_of(c), dir), 4.0f, 0.0f);
            }
        }
    } else if (push) {
        // A shoulder runs into this body: the contact side gives way and turns, the whole trunk is carried along, the
        // head is left behind for a moment and the arms swing out to catch the balance.
        shift(dh, 3.2f, 0.01f);
        shift(-up, 1.8f, 0.03f);
        turn(kJointPelvis, lean(dh), 3.5f, 0.02f);
        turn(kJointSpine, lean(dh), 3.5f, 0.015f);
        turn(kJointSpine1, lean(dh), 4.5f, 0.008f);
        turn(kJointSpine2, lean(dh), 5.0f, 0.0f);
        twist_trunk(12.0f, 0.0f);
        turn(kJointPelvis, up * twist_sign, 5.0f * std::fabs(twist), 0.04f);
        const int near_side = lateral >= 0.0f ? 0 : 1;
        turn(kJointClavL + near_side, swing(tip_of(kJointClavL + near_side), dir), 9.0f, 0.0f);
        turn(kJointNeck, -lean(dh), 5.0f, 0.0f);
        turn(kJointHead, -lean(dh), 8.0f, 0.0f);
        turn(kJointNeck, lean(dh), 5.0f, 0.11f);
        turn(kJointHead, lean(dh), 7.0f, 0.13f);
        arms_trail(15.0f, 20.0f, 24.0f, 0.03f);
        turn(kJointUpperArmL + near_side, swing(tip_of(kJointUpperArmL + near_side), dh), 12.0f, 0.0f);
    } else {
        switch (zone) {
        case ReactZone::Head:
            // The head snaps with the blow, the neck follows, the shoulders only a moment later.
            turn(kJointHead, torque(kJointHead), 24.0f, 0.0f);
            turn(kJointNeck, torque(kJointNeck), 12.0f, 0.012f);
            turn(kJointSpine2, lean(dh), 4.5f, 0.035f);
            turn(kJointSpine1, lean(dh), 3.0f, 0.050f);
            turn(kJointSpine, lean(dh), 1.8f, 0.062f);
            shift(dh, 1.5f, 0.04f);
            shift(-up, 1.1f, 0.06f);
            arms_trail(5.0f, 4.0f, 9.0f, 0.06f);
            break;
        case ReactZone::Chest:
            // Knocked back at the ribs: the chest goes first, the head and arms are left behind and then follow.
            shift(dh, 2.8f, 0.012f);
            shift(-up, 1.5f, 0.025f);
            turn(kJointPelvis, lean(dh), 3.2f, 0.025f);
            turn(kJointSpine, lean(dh), 3.0f, 0.018f);
            turn(kJointSpine1, lean(dh), 4.0f, 0.008f);
            turn(kJointSpine2, lean(dh), 4.6f, 0.0f);
            twist_trunk(8.0f, 0.0f);
            turn(kJointNeck, -lean(dh), 4.0f, 0.0f);
            turn(kJointHead, -lean(dh), 7.0f, 0.0f);
            turn(kJointNeck, lean(dh), 4.0f, 0.085f);
            turn(kJointHead, lean(dh), 7.0f, 0.105f);
            arms_trail(8.0f, 5.0f, 12.0f, 0.025f);
            break;
        case ReactZone::Gut:
            // A blow to the belly: the hips give way and the body folds over the wound.
            shift(dh, 3.6f, 0.0f);
            shift(-up, 2.6f, 0.035f);
            turn(kJointPelvis, lean(-dh), 4.5f, 0.012f);
            turn(kJointSpine, lean(-dh), 6.5f, 0.0f);
            turn(kJointSpine1, lean(-dh), 6.5f, 0.015f);
            turn(kJointSpine2, lean(-dh), 4.5f, 0.030f);
            twist_trunk(5.0f, 0.0f);
            turn(kJointNeck, lean(-dh), 5.0f, 0.070f);
            turn(kJointHead, lean(-dh), 8.0f, 0.085f);
            for (int side = 0; side < 2; ++side) {
                const int ua = kJointUpperArmL + side, fa = kJointForearmL + side;
                turn(ua, swing(tip_of(ua), fwd), 15.0f, 0.045f);
                turn(fa, swing(tip_of(fa), fwd + (side == 0 ? -left : left) * 0.6f), 28.0f, 0.065f);
            }
            break;
        case ReactZone::ShoulderL:
        case ReactZone::ShoulderR: {
            // The shoulder is thrown back and takes the trunk round with it; the arm flies loose.
            const int side = zone == ReactZone::ShoulderL ? 0 : 1;
            const int other = 1 - side;
            const int clav = kJointClavL + side, ua = kJointUpperArmL + side, fa = kJointForearmL + side, ha = kJointHandL + side;
            shift(dh, 2.2f, 0.020f);
            shift(-up, 1.1f, 0.035f);
            turn(kJointSpine2, up * twist_sign, 10.0f, 0.012f);
            turn(kJointSpine1, up * twist_sign, 7.0f, 0.024f);
            turn(kJointSpine, up * twist_sign, 4.0f, 0.036f);
            turn(kJointPelvis, up * twist_sign, 2.5f, 0.048f);
            turn(kJointSpine2, lean(dh), 3.2f, 0.008f);
            turn(clav, swing(tip_of(clav), dir), 12.0f, 0.0f);
            turn(ua, swing(tip_of(ua), dir), 30.0f, 0.008f);
            turn(fa, swing(tip_of(fa), dir), 17.0f, 0.040f);
            turn(fa, swing(tip_of(fa), fwd), 12.0f, 0.075f);
            if (bone(ha) >= 0) turn(ha, swing(tip_of(ha), dir), 16.0f, 0.065f);
            turn(kJointUpperArmL + other, swing(tip_of(kJointUpperArmL + other), -dh), 10.0f, 0.055f);
            turn(kJointForearmL + other, swing(tip_of(kJointForearmL + other), fwd), 12.0f, 0.075f);
            turn(kJointHead, -up * twist_sign, 7.0f, 0.018f); // the eyes stay where they were for a moment
            turn(kJointHead, -lean(dh), 4.0f, 0.010f);
            turn(kJointHead, lean(dh), 4.0f, 0.105f);
            break;
        }
        case ReactZone::ArmL:
        case ReactZone::ArmR: {
            // A light, loose limb: it is flung the way of the blow, the more the further out it is hit.
            const int side = zone == ReactZone::ArmL ? 0 : 1;
            const int ua = kJointUpperArmL + side, fa = kJointForearmL + side, ha = kJointHandL + side;
            const float to_hand = bone(ha) >= 0 ? (struck - pos(bone(ha))).Length() : 99.0f;
            const float to_elbow = segment_distance(struck, pos(bone(fa)), bone(ha) >= 0 ? pos(bone(ha)) : pos(bone(fa)));
            const bool on_hand = to_hand < 5.5f;
            const bool on_fore = !on_hand && to_elbow < segment_distance(struck, pos(bone(ua)), pos(bone(fa)));
            turn(ua, torque(ua), on_hand ? 17.0f : (on_fore ? 24.0f : 32.0f), on_hand ? 0.040f : (on_fore ? 0.020f : 0.0f));
            turn(fa, torque(fa), on_hand ? 32.0f : (on_fore ? 36.0f : 20.0f), on_hand ? 0.016f : (on_fore ? 0.0f : 0.030f));
            if (bone(ha) >= 0) turn(ha, torque(ha), on_hand ? 40.0f : 22.0f, on_hand ? 0.0f : 0.045f);
            turn(kJointClavL + side, swing(tip_of(kJointClavL + side), dir), on_hand ? 4.0f : 8.0f, 0.040f);
            turn(kJointSpine2, up * twist_sign, on_hand ? 2.5f : 5.0f, 0.050f);
            turn(kJointSpine1, up * twist_sign, on_hand ? 1.5f : 3.0f, 0.062f);
            turn(kJointSpine2, lean(dh), 1.5f, 0.050f);
            turn(kJointHead, lean(dh), 2.5f, 0.080f);
            break;
        }
        case ReactZone::LegL:
        case ReactZone::LegR: {
            // The struck leg gives: the knee buckles, the weight drops onto it and the trunk works to stay upright.
            const int side = zone == ReactZone::LegL ? 0 : 1;
            const JPH::Vec3 to_side = side == 0 ? left : -left;
            const int thigh = kJointThighL + side, calf = kJointCalfL + side;
            turn(thigh, torque(thigh), 9.0f, 0.0f);
            turn(calf, torque(calf), 12.0f, 0.012f);
            shift(-up, 3.6f, 0.020f);
            shift(to_side, 1.4f, 0.030f);
            shift(dh, 1.0f, 0.020f);
            turn(kJointPelvis, swing(up, to_side), 5.0f, 0.030f);
            turn(kJointSpine1, swing(up, -to_side), 3.5f, 0.070f);
            turn(kJointSpine2, swing(up, -to_side), 3.5f, 0.085f);
            turn(kJointSpine, lean(fwd), 4.0f, 0.050f);
            turn(kJointSpine2, lean(fwd), 3.0f, 0.075f);
            turn(kJointHead, lean(fwd), 4.0f, 0.100f);
            for (int a = 0; a < 2; ++a) {
                const int ua = kJointUpperArmL + a, fa = kJointForearmL + a;
                turn(ua, swing(tip_of(ua), a == 0 ? left : -left), 15.0f, 0.075f);
                turn(fa, swing(tip_of(fa), fwd), 14.0f, 0.100f);
            }
            break;
        }
        }
    }
    if (phys) {
        // The blow itself, in the character's frame (relative to the pelvis, x forward): the active ragdoll is a
        // perturbation of the pose, so it is laid over whatever the game animates next whichever way the body faces.
        const JPH::Vec3 pelvis_at = pos(pelvis);
        const JPH::Vec3 local_at = to_local * (struck - pelvis_at);
        const JPH::Vec3 local_dir = to_local * dir;
        const JPH::Vec3 local_dh = to_local * dh;
        const float severity = std::clamp(0.45f + 0.30f * s, 0.3f, 1.0f);
        rig_->strike(local_at, local_dir, phys_tuning_.impulse * s, phys_tuning_.window, zone, severity);
        // Reflexes the muscles add (driven through the motors, so they are as soft as the rest).
        const JPH::Vec3 fold = JPH::Vec3::sAxisZ().Cross(unit_or(flat(-local_dh), JPH::Vec3::sAxisX())); // tips the top towards the shooter
        const int low = bone(kJointSpine) >= 0 ? kJointSpine : (bone(kJointSpine1) >= 0 ? kJointSpine1 : kJointSpine2);
        const int high = bone(kJointSpine2) >= 0 ? kJointSpine2 : (bone(kJointSpine1) >= 0 ? kJointSpine1 : kJointSpine);
        const float r = std::min(s, 1.8f);
        if (zone == ReactZone::Gut) { // the body doubles over the wound
            rig_->reflex(low, fold, 14.0f * r, 0.015f, 0.28f);
            if (high != low) rig_->reflex(high, fold, 9.0f * r, 0.04f, 0.26f);
            rig_->reflex(kJointHead, fold, 10.0f * r, 0.08f, 0.20f);
        } else if (zone == ReactZone::LegL || zone == ReactZone::LegR) { // bends forward over the buckling leg
            rig_->reflex(low, JPH::Vec3::sAxisY(), 6.0f * r, 0.05f, 0.22f);
            rig_->reflex(kJointHead, JPH::Vec3::sAxisY(), 6.0f * r, 0.10f, 0.16f);
        } else if (zone == ReactZone::Head) { // the neck pulls the head in after the snap
            rig_->reflex(kJointNeck, fold, 5.0f * r, 0.12f, 0.12f);
        }
    }
    if (kicks_.size() > 512) kicks_.erase(kicks_.begin(), kicks_.end() - 512);
    quiet_ = 0.0f;
    active_ = true;
}

void HitReaction::advance(float dt) {
    if (!active_ || !(dt > 0.0f)) return;
    if (rig_) rig_->advance(std::min(dt, 0.1f));
    constexpr float kStep = 1.0f / 240.0f; // the same motion at any frame rate
    accumulator_ += std::min(dt, 0.1f);
    while (accumulator_ >= kStep) {
        accumulator_ -= kStep;
        quiet_ += kStep;
        for (Kick& k : kicks_) {
            const float mid = k.age + 0.5f * kStep - k.delay;
            k.age += kStep;
            if (mid < 0.0f || mid > k.window) continue;
            // A raised cosine: the push builds up and lets go without a corner.
            const float share = (1.0f - std::cos(2.0f * kPi * mid / k.window)) / k.window * kStep;
            if (k.joint < 0) move_v_ += k.dv * share;
            else joint_[k.joint].v += k.dv * share;
        }
        for (Spring& s : joint_) {
            s.v += (s.x * (-s.frequency * s.frequency) - s.v * (2.0f * s.damping * s.frequency)) * kStep;
            s.x += s.v * kStep;
        }
        move_v_ += (move_ * (-move_frequency_ * move_frequency_) - move_v_ * (2.0f * move_damping_ * move_frequency_)) * kStep;
        move_ += move_v_ * kStep;
    }
    kicks_.erase(std::remove_if(kicks_.begin(), kicks_.end(), [](const Kick& k) { return k.age > k.delay + k.window; }), kicks_.end());
    // The active ragdoll ends when every part is back and every muscle has its tone again (or after far too long).
    if (rig_ && (rig_->resting() || rig_->seconds() > 8.0f)) rig_.reset();
    if (!kicks_.empty() || rig_) return;
    bool resting = move_.Length() < 0.03f && move_v_.Length() < 0.3f;
    for (const Spring& s : joint_) resting = resting && s.x.Length() < 0.10f * kDegToRad && s.v.Length() < 1.5f * kDegToRad;
    // (3.5 s: every spring here has long died down; this also ends a reaction whose numbers went wrong.)
    if (resting || quiet_ > 3.5f) clear();
}

void HitReaction::apply(const ReactRig& rig, std::vector<BoneTRS>& w, bool plant_feet) const {
    if (!active_ || static_cast<int>(w.size()) < rig.bone_count) return;
    const JPH::Quat facing = facing_of(rig, w);
    auto pos = [&](int b) -> JPH::Vec3 { return w[static_cast<std::size_t>(b)].pos; };

    // Where the animation has the feet and knees, before anything moves.
    JPH::Vec3 foot_pos[2], knee_pos[2], hip_pos[2];
    JPH::Quat foot_rot[2];
    for (int s = 0; s < 2; ++s) {
        foot_pos[s] = pos(rig.foot[s]);
        foot_rot[s] = w[static_cast<std::size_t>(rig.foot[s])].rot;
        knee_pos[s] = pos(rig.joint[kJointCalfL + s]);
        hip_pos[s] = pos(rig.joint[kJointThighL + s]);
    }

    JPH::Quat applied[kReactJoints + 2];
    for (auto& q : applied) q = JPH::Quat::sIdentity();

    const JPH::Vec3 move = facing * soft_limit(move_, kMoveLimit);
    if (std::isfinite(move.LengthSq())) {
        for (int b : rig.body) w[static_cast<std::size_t>(b)].pos += move;
    }
    const HitRig* phys = (rig_ && rig_->built()) ? rig_.get() : nullptr;
    for (int j = 0; j < kReactJoints; ++j) { // trunk first: every pivot is where the turns before it left it
        const int b = rig.joint[j];
        if (b < 0 || rig.moved[j].empty()) continue;
        JPH::Quat q = JPH::Quat::sIdentity();
        bool any = false;
        const JPH::Vec3 x = soft_limit(joint_[j].x, kFeel[j].limit * kDegToRad);
        if (x.LengthSq() > 1e-12f && std::isfinite(x.LengthSq())) {
            q = from_rotation_vector(facing * x);
            any = true;
        }
        if (phys && phys->simulated(j)) {
            // The active ragdoll's turn of this joint against the one it hangs on (character frame -> world now).
            const JPH::Quat d = phys->turn(j);
            if (std::fabs(d.GetW()) < 0.9999999f) {
                q = (q * (facing * d * facing.Conjugated())).Normalized();
                any = true;
            }
        }
        if (!any) continue;
        applied[j] = q;
        turn_bones(w, rig.moved[j], pos(b), q);
    }

    if (plant_feet) {
        for (int s = 0; s < 2; ++s) {
            const int thigh = rig.joint[kJointThighL + s], calf = rig.joint[kJointCalfL + s], foot = rig.foot[s];
            const JPH::Vec3 hip = pos(thigh), knee = pos(calf), ankle = pos(foot);
            if ((ankle - foot_pos[s]).LengthSq() < 0.004f * 0.004f && (hip - hip_pos[s]).LengthSq() < 0.004f * 0.004f) continue;
            const float a = (knee - hip).Length(), b = (ankle - knee).Length();
            if (!(a > 1.0f) || !(b > 1.0f)) continue;
            JPH::Vec3 to = foot_pos[s] - hip;
            const float reach_wanted = to.Length();
            if (!(reach_wanted > 1e-3f)) continue;
            const JPH::Vec3 u = to / reach_wanted;
            // A leg that already stands straight in the animation may stay that straight.
            const float straightest = std::max(0.9995f * (a + b), (foot_pos[s] - hip_pos[s]).Length());
            const float reach = std::clamp(reach_wanted, std::fabs(a - b) + 0.05f, std::min(straightest, a + b));
            // The knee keeps pointing the way the (turned) leg points it; a straight leg uses the animation's knee side,
            // else forward.
            auto side_of = [&](JPH::Vec3Arg v) { return v - u * v.Dot(u); };
            JPH::Vec3 pole = side_of(knee - hip);
            if (pole.Length() < 0.6f) {
                const JPH::Vec3 was = side_of(knee_pos[s] - hip_pos[s]);
                const float k = std::clamp(pole.Length() / 0.6f, 0.0f, 1.0f);
                const JPH::Vec3 backup = was.Length() > 0.6f ? was : side_of(facing * JPH::Vec3::sAxisX());
                pole = pole * k + unit_or(backup, facing * JPH::Vec3::sAxisX()) * (0.6f * (1.0f - k));
            }
            pole = unit_or(pole, side_of(facing * JPH::Vec3::sAxisX()));
            const float cos_hip = std::clamp((a * a + reach * reach - b * b) / (2.0f * a * reach), -1.0f, 1.0f);
            const JPH::Vec3 new_knee = hip + u * (a * cos_hip) + pole * (a * std::sqrt(std::max(0.0f, 1.0f - cos_hip * cos_hip)));
            const JPH::Quat q1 = turn_between(knee - hip, new_knee - hip);
            turn_bones(w, rig.moved[kJointThighL + s], hip, q1);
            const JPH::Vec3 moved_knee = pos(calf), moved_ankle = pos(foot);
            const JPH::Quat q2 = turn_between(moved_ankle - moved_knee, hip + u * reach - moved_knee);
            turn_bones(w, rig.moved[kJointCalfL + s], moved_knee, q2);
            applied[kJointCalfL + s] = (q2 * applied[kJointCalfL + s]).Normalized();
            // The foot itself stays as flat as the animation has it.
            const JPH::Quat q3 = (foot_rot[s] * w[static_cast<std::size_t>(foot)].rot.Conjugated()).Normalized();
            turn_bones(w, rig.foot_bones[s], pos(foot), q3);
            applied[kReactJoints + s] = q3;
        }
    }

    for (const ReactRig::Helper& h : rig.helpers) {
        if (h.follows < 0 || h.follows >= kReactJoints + 2) continue;
        JPH::Quat q = applied[h.follows];
        if (q.GetW() < 0.0f) q = -q;
        turn_bones(w, h.moved, pos(h.bone), quat_fraction(q, h.share));
    }
}

// ---- LiveAnimator ----

bool is_stumble_sequence(const LiveSequenceInfo& s) {
    static const char* const kWords[] = {"knockback", "knockdown", "stagger", "flinch", "getup"};
    for (const std::string* text : {&s.name, &s.activity}) {
        std::string low = *text;
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        for (const char* w : kWords) {
            if (low.find(w) != std::string::npos) return true;
        }
    }
    return false;
}

void LiveAnimator::queue_hit(std::int32_t entity_index, std::uint32_t entity_handle, const ReactHit& hit) {
    Queued& q = queued_[entity_index];
    if (q.handle != entity_handle) q.hits.clear();
    q.handle = entity_handle;
    q.age = 0.0f;
    if (q.hits.size() < 12) q.hits.push_back(hit);
}

void LiveAnimator::drop_queued_hits(std::int32_t entity_index) { queued_.erase(entity_index); }

void LiveAnimator::remove(std::int32_t entity_index) {
    bodies_.erase(entity_index);
    queued_.erase(entity_index);
}

void LiveAnimator::clear() {
    bodies_.clear();
    queued_.clear();
    sequence_kind_.clear();
}

void LiveAnimator::expire(float dt) {
    for (auto it = queued_.begin(); it != queued_.end();) {
        it->second.age += dt;
        if (it->second.age > 0.35f) it = queued_.erase(it); else ++it;
    }
    for (auto it = bodies_.begin(); it != bodies_.end();) {
        it->second.unseen += dt;
        if (it->second.unseen > 4.0f) it = bodies_.erase(it); else ++it;
    }
}

bool LiveAnimator::reacting(std::int32_t entity_index) const {
    const auto it = bodies_.find(entity_index);
    return it != bodies_.end() && it->second.reaction.active();
}

bool LiveAnimator::blending(std::int32_t entity_index) const {
    const auto it = bodies_.find(entity_index);
    return it != bodies_.end() && it->second.fade_start >= 0.0;
}

const HitReaction* LiveAnimator::reaction_of(std::int32_t entity_index) const {
    const auto it = bodies_.find(entity_index);
    return it != bodies_.end() ? &it->second.reaction : nullptr;
}

bool LiveAnimator::stumble_sequence(const void* client_entity, const void* model_key, int sequence) {
    const std::uint64_t key = (static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(model_key)) << 20) ^
                              static_cast<std::uint64_t>(static_cast<std::uint32_t>(sequence) & 0xFFFFFu);
    const auto it = sequence_kind_.find(key);
    if (it != sequence_kind_.end()) return it->second;
    LiveSequenceInfo info;
    if (!hooks_.read_sequence || !hooks_.read_sequence(client_entity, sequence, info)) return false;
    const bool stumble = is_stumble_sequence(info);
    if (sequence_kind_.size() >= 4096) sequence_kind_.clear();
    sequence_kind_[key] = stumble;
    return stumble;
}

// Starts a transition from the pose shown last. What was still moving keeps moving for a moment.
// v0.8.2: the roots of the old pose are kept IN THE WORLD (where they were last drawn, still coasting), not relative to the
// entity: a knockback's extracted root motion moves the entity itself (knockback_small_high_back: 20 in within its first
// two frames), and an entity-relative old pose would ride that jerk instead of hiding it.
void LiveAnimator::start_fade(Body& b, const BoneTRS& entity, float seconds, double now_seconds) {
    const std::size_t n = b.shown.local.size();
    if (n == 0 || !(seconds > 0.01f) || b.anim.size() != n || !b.rig) return;
    b.from = b.shown.local;
    b.from_spin.assign(n, JPH::Vec3::sZero());
    b.from_move.assign(n, JPH::Vec3::sZero());
    const double dt = b.shown.time - b.before.time;
    const bool have_motion = b.before.local.size() == n && b.before.time >= 0.0 && dt > 0.004 && dt < 0.12;
    const float inv = have_motion ? static_cast<float>(1.0 / dt) : 0.0f;
    auto clamp_motion = [](JPH::Vec3& spin, JPH::Vec3& move) {
        const float sl = spin.Length(), ml = move.Length();
        if (!std::isfinite(sl)) spin = JPH::Vec3::sZero(); else if (sl > 8.0f) spin *= 8.0f / sl;
        if (!std::isfinite(ml)) move = JPH::Vec3::sZero(); else if (ml > 90.0f) move *= 90.0f / ml;
    };
    for (std::size_t i = 0; i < n; ++i) {
        const bool root = b.rig->parents[i] < 0;
        if (!root) {
            if (have_motion) {
                JPH::Vec3 spin = to_rotation_vector((b.shown.local[i].rot * b.before.local[i].rot.Conjugated()).Normalized()) * inv;
                JPH::Vec3 move = (b.shown.local[i].pos - b.before.local[i].pos) * inv;
                clamp_motion(spin, move);
                b.from_spin[i] = spin;
                b.from_move[i] = move;
            }
            continue;
        }
        // Where the root was actually drawn last frame in the world: always continuous across both entity-teleports on
        // clip exit and extracted root-motion jumps that arrive on the same frame the sequence switches.
        const BoneTRS was = trs_apply(b.shown.entity, b.shown.local[i]);
        const BoneTRS target = trs_apply(entity, b.anim[i]);
        BoneTRS from = was;
        // Farther than a stumble ever steps: no blend can make that look right, the new place counts at once.
        if (!((from.pos - target.pos).LengthSq() < 30.0f * 30.0f)) from.pos = target.pos;
        b.from[i] = from;
        if (have_motion) {
            const BoneTRS before = trs_apply(b.before.entity, b.before.local[i]);
            JPH::Vec3 spin = to_rotation_vector((was.rot * before.rot.Conjugated()).Normalized()) * inv;
            JPH::Vec3 move = (was.pos - before.pos) * inv;
            clamp_motion(spin, move);
            b.from_spin[i] = spin;
            b.from_move[i] = move;
        }
    }
    b.arcs.assign(n, BlendArc{});
    b.fade_start = b.shown.time >= 0.0 ? b.shown.time : now_seconds;
    b.fade_time = seconds;
    ++transitions_;
}

bool LiveAnimator::update(std::int32_t entity_index, std::uint32_t entity_handle, void* client_entity, const void* model_key,
                          const std::shared_ptr<const ReactRig>& rig, float* bones, int bone_count, double now_seconds,
                          const std::uint32_t* computed_bits) {
    if (!rig || !bones || bone_count < rig->bone_count) return false;
    const int total = rig->bone_count;

    auto found = bodies_.find(entity_index);
    const auto queued = queued_.find(entity_index);
    if (found == bodies_.end()) {
        if (bodies_.size() >= 96) { // the one not drawn for the longest makes room
            auto oldest = bodies_.begin();
            for (auto it = bodies_.begin(); it != bodies_.end(); ++it) {
                if (it->second.unseen > oldest->second.unseen) oldest = it;
            }
            bodies_.erase(oldest);
        }
        found = bodies_.emplace(entity_index, Body{}).first;
    }
    Body& b = found->second;

    LiveAnimState state;
    const bool have_state = hooks_.read_state && hooks_.read_state(client_entity, state);
    const JPH::Vec3 origin = have_state ? JPH::Vec3(state.origin[0], state.origin[1], state.origin[2]) : JPH::Vec3::sZero();
    BoneTRS entity;
    if (have_state) {
        entity.pos = origin;
        entity.rot = JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), state.yaw * kDegToRad);
    }

    const bool other = b.handle != entity_handle || b.model_key != model_key || b.rig.get() != rig.get();
    const bool gap = b.last_time >= 0.0 && (now_seconds - b.last_time > 0.25 || now_seconds < b.last_time);
    const bool jumped = have_state && b.last_time >= 0.0 &&
                        (origin - JPH::Vec3(b.origin[0], b.origin[1], b.origin[2])).LengthSq() > 96.0f * 96.0f;
    if (other || gap || jumped) {
        b = Body{};
        b.handle = entity_handle;
        b.model_key = model_key;
        b.rig = rig;
    }
    b.unseen = 0.0f;
    if (have_state) std::memcpy(b.origin, state.origin, sizeof(b.origin));

    // The game's animation: only the bones built in this pass are fresh; the others keep what was built last. Each is
    // kept relative to the array's own parent (whatever we wrote there earlier in this frame, the new child sits on it).
    const bool first = static_cast<int>(b.anim.size()) != total;
    if (first) b.anim.assign(static_cast<std::size_t>(total), BoneTRS{});
    for (int i = 0; i < total; ++i) {
        if (!first && computed_bits && ((computed_bits[i >> 5] >> (i & 31)) & 1u) == 0) continue;
        const int p = rig->parents[static_cast<std::size_t>(i)];
        const BoneTRS wt = trs_from_mat3x4(bones + i * 12);
        b.anim[static_cast<std::size_t>(i)] = (p >= 0) ? trs_local(trs_from_mat3x4(bones + p * 12), wt) : trs_local(entity, wt);
    }

    // A new animation: into or out of a stumble it is blended, whatever the game's own (snapping) transition does.
    if (have_state && tuning.smooth_stumbles) {
        const bool changed = state.sequence != b.sequence;
        const bool restarted = !changed && b.stumbling && state.cycle < b.cycle - 0.30f; // the same stumble again
        if (changed || restarted) {
            const bool stumble = stumble_sequence(client_entity, model_key, state.sequence);
            const bool had = b.sequence >= 0 && !b.shown.local.empty();
            if (had && (stumble || b.stumbling)) start_fade(b, entity, stumble ? tuning.blend_in : tuning.blend_out, now_seconds);
            b.sequence = state.sequence;
            b.stumbling = stumble;
        }
        b.cycle = state.cycle;
    }

    stage_ = b.anim;
    bool changed_pose = false;
    if (b.fade_start >= 0.0) {
        const float t = static_cast<float>(now_seconds - b.fade_start);
        if (t >= b.fade_time || static_cast<int>(b.from.size()) != total) {
            b.fade_start = -1.0;
        } else {
            constexpr float kCoast = 0.08f; // seconds in which the old motion dies away
            const float coast = kCoast * (1.0f - std::exp(-std::max(t, 0.0f) / kCoast));
            const float weight = smootherstep01(t / b.fade_time);
            for (int i = 0; i < total; ++i) {
                const std::size_t u = static_cast<std::size_t>(i);
                BoneTRS old = b.from[u];
                old.rot = (from_rotation_vector(b.from_spin[u] * coast) * old.rot).Normalized();
                old.pos += b.from_move[u] * coast;
                if (rig->parents[u] < 0) old = trs_local(entity, old); // a root: from the world into this frame's entity
                stage_[u] = trs_blend(old, stage_[u], weight, &b.arcs[u]);
            }
            changed_pose = true;
        }
    }
    if (b.shown.time < 0.0 || now_seconds - b.shown.time > 0.004) {
        std::swap(b.before, b.shown);
        b.shown.time = now_seconds;
    }
    b.shown.local = stage_;
    b.shown.entity = entity;

    const float dt = b.last_time >= 0.0 ? static_cast<float>(now_seconds - b.last_time) : 0.0f;
    b.last_time = now_seconds;
    const bool has_hits = queued != queued_.end() &&
                          (queued->second.handle == entity_handle || queued->second.handle == 0xFFFFFFFFu || entity_handle == 0xFFFFFFFFu);
    b.reaction.advance(dt);

    auto compose = [&]() {
        world_.resize(static_cast<std::size_t>(total));
        for (int i = 0; i < total; ++i) {
            const int p = rig->parents[static_cast<std::size_t>(i)];
            world_[static_cast<std::size_t>(i)] =
                trs_apply(p >= 0 ? world_[static_cast<std::size_t>(p)] : entity, stage_[static_cast<std::size_t>(i)]);
        }
    };
    bool composed = false;
    if (has_hits) {
        compose();
        composed = true;
        b.reaction.set_physics(tuning.physical_hits, tuning.rig);
        for (ReactHit h : queued->second.hits) {
            h.strength *= tuning.strength;
            b.reaction.add(*rig, world_, h);
        }
        queued_.erase(queued);
    }
    // The game's own flinch (client.dll C_BaseAnimatingOverlay pulse layers, +0xB20) starts when the damage reaches the
    // client: OnDataChanged stamps its start with the engine's frame time, so in that very frame its weight is exactly
    // zero. Switching it off on EVERY bone pass of this body (not only while our reaction runs: in a split game our hit
    // can arrive frames after the game's network update) means not one drawn frame ever shows it.
    if (tuning.replace_game_flinch && hooks_.cancel_game_flinch) {
        hooks_.cancel_game_flinch(client_entity);
        ++flinch_cancels_;
    }
    if (b.reaction.active()) {
        if (!composed) { compose(); composed = true; }
        b.reaction.apply(*rig, world_, true);
        changed_pose = true;
    }
    if (!changed_pose) return false;
    if (!composed) compose();
    for (int i = 0; i < total; ++i) trs_to_mat3x4(world_[static_cast<std::size_t>(i)], bones + i * 12);
    return true;
}

} // namespace jr
