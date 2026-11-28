#include "hit_rig.h"

#include <Jolt/Jolt.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemSingleThreaded.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Collision/BroadPhase/BroadPhaseLayer.h>
#include <Jolt/Physics/Collision/ObjectLayer.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Constraints/SwingTwistConstraint.h>
#include <Jolt/Physics/PhysicsSystem.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace jr {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDeg = kPi / 180.0f;
constexpr float kStep = 1.0f / 120.0f; // the same motion at any frame rate

// One layer that meets nothing: the parts only interact through their joints.
class OneBroadPhase final : public JPH::BroadPhaseLayerInterface {
public:
    JPH::uint GetNumBroadPhaseLayers() const override { return 1; }
    JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer) const override { return JPH::BroadPhaseLayer(0); }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(JPH::BroadPhaseLayer) const override { return "hit"; }
#endif
};
class NothingVsBroadPhase final : public JPH::ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer, JPH::BroadPhaseLayer) const override { return false; }
};
class NothingVsNothing final : public JPH::ObjectLayerPairFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer, JPH::ObjectLayer) const override { return false; }
};

const OneBroadPhase& broad_phase() { static const OneBroadPhase v; return v; }
const NothingVsBroadPhase& object_vs_broad_phase() { static const NothingVsBroadPhase v; return v; }
const NothingVsNothing& object_vs_object() { static const NothingVsNothing v; return v; }
JPH::TempAllocator* temp_allocator() { static JPH::TempAllocatorImpl v(1024 * 1024); return &v; }
JPH::JobSystem* job_system() { static JPH::JobSystemSingleThreaded v(JPH::cMaxPhysicsJobs); return &v; }

// What each part is: mass (kg of a 75 kg body), thickness (inches), muscle frequency at full tone (Hz) and damping ratio
// (about 1: critically damped, so a part swings back without bouncing), how far the joint may turn (degrees: swing, twist).
// max_dv: the most one blow (strength 1) may speed the struck part up, m/s. Light parts reach it long before the impulse
// is spent: a hand is flung, not shot off; the trunk takes the whole impulse as a heavy jolt.
struct PartFeel {
    float mass, radius, frequency, damping, swing, twist, max_dv;
};
constexpr PartFeel kParts[kReactJoints] = {
    {0.0f, 4.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f},      // pelvis: the kinematic anchor
    {8.0f, 5.0f, 2.25f, 0.96f, 22.0f, 20.0f, 2.2f},  // spine
    {8.0f, 5.2f, 2.25f, 0.96f, 22.0f, 20.0f, 2.2f},  // spine1
    {10.0f, 5.8f, 2.25f, 0.96f, 25.0f, 22.0f, 2.3f}, // spine2 (chest)
    {1.1f, 2.0f, 2.65f, 1.00f, 36.0f, 32.0f, 2.0f},  // neck
    {4.6f, 3.6f, 2.85f, 1.00f, 42.0f, 36.0f, 2.5f},  // head
    {1.4f, 1.6f, 2.40f, 0.98f, 20.0f, 12.0f, 1.8f},  // clavicles
    {1.4f, 1.6f, 2.40f, 0.98f, 20.0f, 12.0f, 1.8f},
    {2.1f, 1.9f, 1.90f, 0.92f, 70.0f, 36.0f, 2.7f},  // upper arms
    {2.1f, 1.9f, 1.90f, 0.92f, 70.0f, 36.0f, 2.7f},
    {1.25f, 1.6f, 2.15f, 0.92f, 70.0f, 40.0f, 2.45f},// forearms
    {1.25f, 1.6f, 2.15f, 0.92f, 70.0f, 40.0f, 2.45f},
    {0.45f, 1.3f, 2.35f, 0.90f, 55.0f, 32.0f, 2.30f},// hands
    {0.45f, 1.3f, 2.35f, 0.90f, 55.0f, 32.0f, 2.30f},
    {}, {}, {}, {},                                  // the legs are the spring layer's
};

bool is_trunk(int j) { return j == kJointSpine || j == kJointSpine1 || j == kJointSpine2; }

float smoother(float x) {
    x = std::clamp(x, 0.0f, 1.0f);
    return x * x * x * (x * (x * 6.0f - 15.0f) + 10.0f);
}

JPH::Vec3 unit_or(JPH::Vec3Arg v, JPH::Vec3Arg fallback) {
    const float n = v.Length();
    return (std::isfinite(n) && n > 1e-6f) ? v / n : JPH::Vec3(fallback);
}

float quat_angle(JPH::QuatArg q_in) {
    const JPH::Quat q = q_in.GetW() < 0.0f ? -q_in : q_in;
    return 2.0f * std::atan2(JPH::Vec3(q.GetX(), q.GetY(), q.GetZ()).Length(), q.GetW());
}

float segment_distance(JPH::Vec3Arg p, JPH::Vec3Arg a, JPH::Vec3Arg b, JPH::Vec3* nearest) {
    const JPH::Vec3 ab = b - a;
    const float l2 = ab.LengthSq();
    const float t = l2 > 1e-9f ? std::clamp((p - a).Dot(ab) / l2, 0.0f, 1.0f) : 0.0f;
    const JPH::Vec3 q = a + ab * t;
    if (nearest) *nearest = q;
    return (p - q).Length();
}

} // namespace

struct HitRig::Impl {
    struct Part {
        bool on = false;
        int parent = -1;               // ReactJoint it hangs on (kJointPelvis: the anchor)
        JPH::BodyID body;
        JPH::Vec3 a = JPH::Vec3::sZero(), b = JPH::Vec3::sZero(); // joint and tip, meters, in the build frame
        float radius = 0.0f;           // meters
        JPH::SwingTwistConstraint* joint = nullptr;
        float frequency = 0.0f, damping = 1.0f;
        float mass = 0.0f;             // kg
        float carried = 0.0f;          // kg m^2: the part and everything hanging on it, about this joint
        float max_dv = 2.0f;           // m/s: the most one blow may speed the struck part up (at strength 1)
        float loss_peak = 0.0f, loss_age = 1e9f, loss_hold = 0.0f, loss = 0.0f; // muscle tone lost
        int depth = 0;                 // joints from the anchor
    };
    struct Blow {
        JPH::BodyID body;
        JPH::Vec3 impulse = JPH::Vec3::sZero(); // N*s
        JPH::Vec3 at = JPH::Vec3::sZero();      // meters
        float window = 0.03f, age = 0.0f;
    };
    struct Reflex {
        int joint = -1;
        JPH::Vec3 axis = JPH::Vec3::sAxisY(); // build frame
        float radians = 0.0f, delay = 0.0f, hold = 0.0f, age = 0.0f;
        static constexpr float kIn = 0.14f, kOut = 0.40f;
        float amount() const {
            const float t = age - delay;
            if (t <= 0.0f) return 0.0f;
            if (t < kIn) return radians * smoother(t / kIn);
            if (t < kIn + hold) return radians;
            return radians * (1.0f - smoother((t - kIn - hold) / kOut));
        }
        bool done() const { return age - delay > kIn + hold + kOut; }
    };

    std::unique_ptr<JPH::PhysicsSystem> system;
    JPH::BodyID anchor;
    Part parts[kReactJoints];
    std::vector<Blow> blows;
    std::vector<Reflex> reflexes;
    HitRigTuning tuning;
    float accumulator = 0.0f;

    ~Impl() {
        if (!system) return;
        for (Part& p : parts) {
            if (p.joint) system->RemoveConstraint(p.joint);
        }
        JPH::BodyInterface& bi = system->GetBodyInterface();
        for (Part& p : parts) {
            if (!p.body.IsInvalid()) { bi.RemoveBody(p.body); bi.DestroyBody(p.body); }
        }
        if (!anchor.IsInvalid()) { bi.RemoveBody(anchor); bi.DestroyBody(anchor); }
    }

    // How much tone joint j has lost now (0..1) and the muscles' frequency that leaves.
    void update_tone(float dt) {
        for (int j = 1; j < kReactJoints; ++j) {
            Part& p = parts[j];
            if (!p.on) continue;
            p.loss_age += dt;
            const float hold = p.loss_hold;
            float l = 0.0f;
            if (p.loss_age <= hold) l = p.loss_peak;
            else l = p.loss_peak * (1.0f - smoother((p.loss_age - hold) / std::max(tuning.recover, 0.05f)));
            p.loss = std::clamp(l, 0.0f, 0.97f);
            // Jolt's "frequency" springs see only the two bodies of the joint; a spine joint carries the whole upper body, so
            // it would ring ten times slower than asked. The muscle's stiffness is set from what the joint really carries
            // (godot-active-ragdoll's effective inertia): k = I w^2, c = 2 zeta I w.
            const float w = 2.0f * kPi * std::max(0.25f, p.frequency * tuning.tone * (1.0f - p.loss));
            const float k = p.carried * w * w, c = 2.0f * p.damping * p.carried * w;
            for (JPH::MotorSettings* ms : {&p.joint->GetSwingMotorSettings(), &p.joint->GetTwistMotorSettings()}) {
                ms->mSpringSettings.mMode = JPH::ESpringMode::StiffnessAndDamping;
                ms->mSpringSettings.mStiffness = k;
                ms->mSpringSettings.mDamping = c;
            }
        }
    }
};

HitRig::HitRig() = default;
HitRig::~HitRig() = default;

bool HitRig::build(const ReactRig& rig, const std::vector<BoneTRS>& w, const HitRigTuning& tuning) {
    impl_.reset();
    built_ = false;
    age_ = 0.0f;
    if (!JPH::Factory::sInstance || static_cast<int>(w.size()) < rig.bone_count) return false;
    auto J = [&](int j) { return rig.joint[j]; };
    if (J(kJointPelvis) < 0 || J(kJointHead) < 0) return false;

    // The frame everything is built in: the pelvis, turned the way the character faces.
    frame_rot_ = react_facing(rig, w);
    const JPH::Vec3 origin = w[static_cast<std::size_t>(J(kJointPelvis))].pos;
    const JPH::Quat to_local = frame_rot_.Conjugated();
    auto local = [&](int bone) { return (to_local * (w[static_cast<std::size_t>(bone)].pos - origin)) * kSourceToJolt; };
    for (int b = 0; b < rig.bone_count; ++b) {
        if (!std::isfinite(w[static_cast<std::size_t>(b)].pos.LengthSq())) return false;
    }

    auto impl = std::make_unique<Impl>();
    impl->tuning = tuning;
    impl->tuning.loosen = std::clamp(tuning.loosen, 0.0f, 0.95f);
    impl->tuning.spine_brace = std::clamp(tuning.spine_brace, 0.0f, 1.0f);

    // The physics tree. VTMB hangs the clavicles on the neck, but turning the neck must not swing the arms (see
    // build_react_rig): here they hang on the top of the spine.
    int spine_chain[3] = {-1, -1, -1};
    int n_spine = 0;
    for (int j : {static_cast<int>(kJointSpine), static_cast<int>(kJointSpine1), static_cast<int>(kJointSpine2)}) {
        if (J(j) >= 0 && !rig.moved[j].empty()) spine_chain[n_spine++] = j;
    }
    if (n_spine == 0) return false;
    const int top = spine_chain[n_spine - 1];
    int parent[kReactJoints];
    for (int& p : parent) p = -1;
    for (int k = 0; k < n_spine; ++k) parent[spine_chain[k]] = k == 0 ? kJointPelvis : spine_chain[k - 1];
    const bool neck = J(kJointNeck) >= 0 && !rig.moved[kJointNeck].empty();
    if (neck) parent[kJointNeck] = top;
    parent[kJointHead] = neck ? kJointNeck : top;
    for (int s = 0; s < 2; ++s) {
        const int clav = kJointClavL + s, ua = kJointUpperArmL + s, fa = kJointForearmL + s, hand = kJointHandL + s;
        const bool has_clav = J(clav) >= 0 && !rig.moved[clav].empty();
        if (has_clav) parent[clav] = top;
        parent[ua] = has_clav ? clav : top;
        parent[fa] = ua;
        if (J(hand) >= 0 && !rig.moved[hand].empty()) parent[hand] = fa;
    }

    // Where each part ends.
    auto tip_of = [&](int j) -> JPH::Vec3 {
        const int side = (j >= kJointClavL) ? ((j - kJointClavL) % 2) : 0;
        switch (j) {
        case kJointSpine: case kJointSpine1: case kJointSpine2: {
            for (int k = 0; k < n_spine; ++k) {
                if (spine_chain[k] == j && k + 1 < n_spine) return local(J(spine_chain[k + 1]));
            }
            if (neck) return local(J(kJointNeck));
            return local(J(j)) + (local(J(kJointHead)) - local(J(j))) * 0.75f;
        }
        case kJointNeck: return local(J(kJointHead));
        case kJointHead: {
            const JPH::Vec3 base = neck ? local(J(kJointNeck)) : local(J(top));
            return local(J(kJointHead)) + unit_or(local(J(kJointHead)) - base, JPH::Vec3::sAxisZ()) * (6.5f * kSourceToJolt);
        }
        case kJointClavL: case kJointClavR: return local(J(kJointUpperArmL + side));
        case kJointUpperArmL: case kJointUpperArmR: return local(J(kJointForearmL + side));
        case kJointForearmL: case kJointForearmR: {
            const int h = J(kJointHandL + side);
            const JPH::Vec3 fa = local(J(j));
            return h >= 0 ? local(h) : fa + (fa - local(J(kJointUpperArmL + side))) * 0.9f;
        }
        case kJointHandL: case kJointHandR:
            return local(J(j)) + unit_or(local(J(j)) - local(J(kJointForearmL + side)), -JPH::Vec3::sAxisZ()) * (3.5f * kSourceToJolt);
        default: return local(J(j));
        }
    };

    // The trunk's mass is shared by the spine bones the model has.
    float trunk_share[kReactJoints] = {};
    {
        const float weights[3] = {0.30f, 0.30f, 0.40f};
        float sum = 0.0f;
        for (int k = 0; k < n_spine; ++k) sum += weights[spine_chain[k] - kJointSpine];
        for (int k = 0; k < n_spine; ++k) trunk_share[spine_chain[k]] = 26.0f * weights[spine_chain[k] - kJointSpine] / sum;
    }

    JPH::PhysicsSystem* sys = new JPH::PhysicsSystem();
    impl->system.reset(sys);
    sys->Init(32, 0, 16, 16, broad_phase(), object_vs_broad_phase(), object_vs_object());
    sys->SetGravity(JPH::Vec3::sZero()); // a standing body holds itself up: only what the blow adds is simulated
    JPH::PhysicsSettings ps = sys->GetPhysicsSettings();
    ps.mNumVelocitySteps = 12;
    ps.mNumPositionSteps = 4;
    ps.mAllowSleeping = false;
    sys->SetPhysicsSettings(ps);
    JPH::BodyInterface& bi = sys->GetBodyInterface();

    {
        JPH::BodyCreationSettings s(new JPH::SphereShape(0.05f), JPH::RVec3::sZero(), JPH::Quat::sIdentity(),
                                    JPH::EMotionType::Kinematic, 0);
        impl->anchor = bi.CreateAndAddBody(s, JPH::EActivation::Activate);
        if (impl->anchor.IsInvalid()) return false;
    }

    for (int j = 1; j < kReactJoints; ++j) {
        if (parent[j] < 0 || J(j) < 0) continue;
        Impl::Part& p = impl->parts[j];
        p.parent = parent[j];
        p.a = local(J(j));
        p.b = tip_of(j);
        JPH::Vec3 along = p.b - p.a;
        float len = along.Length();
        if (!std::isfinite(len)) return false;
        if (len < 0.02f) { // a bone with no length: a ball
            along = JPH::Vec3(0.0f, 0.0f, 0.02f);
            len = 0.02f;
            p.b = p.a + along;
        }
        const PartFeel& feel = kParts[j];
        float mass = is_trunk(j) ? trunk_share[j] : feel.mass;
        if (j == kJointHead && !neck) mass += kParts[kJointNeck].mass;
        p.radius = std::min(feel.radius * kSourceToJolt, 0.45f * len + 0.01f);
        const float half = std::max(0.5f * len - p.radius, 0.004f);
        const JPH::Quat align = JPH::Quat::sFromTo(JPH::Vec3::sAxisY(), along / len);
        JPH::Ref<JPH::Shape> capsule = new JPH::CapsuleShape(half, p.radius);
        JPH::Ref<JPH::Shape> shape = new JPH::RotatedTranslatedShape(along * 0.5f, align, capsule);
        JPH::BodyCreationSettings s(shape, JPH::RVec3(p.a), JPH::Quat::sIdentity(), JPH::EMotionType::Dynamic, 0);
        s.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
        s.mMassPropertiesOverride.mMass = mass;
        s.mLinearDamping = 0.40f;
        s.mAngularDamping = 0.85f;         // motors provide critical damping; keep body drag moderate so bullets read crisply
        s.mMaxLinearVelocity = 4.2f;
        s.mMaxAngularVelocity = 14.0f;
        s.mGravityFactor = 0.0f;
        s.mAllowSleeping = false;
        p.body = bi.CreateAndAddBody(s, JPH::EActivation::Activate);
        if (p.body.IsInvalid()) return false;
        p.on = true;
        p.frequency = feel.frequency;
        p.damping = feel.damping;
        p.mass = mass;
        p.max_dv = feel.max_dv;
        p.depth = (p.parent == kJointPelvis) ? 1 : impl->parts[p.parent].depth + 1;
    }

    // What every joint carries: the part and all parts below it, about the joint (each part a rod along its bone).
    for (int j = 1; j < kReactJoints; ++j) {
        Impl::Part& p = impl->parts[j];
        if (!p.on) continue;
        float inertia = 0.0f;
        for (int k = j; k < kReactJoints; ++k) {
            const Impl::Part& q = impl->parts[k];
            if (!q.on) continue;
            int x = k;
            while (x > 0 && x != j) x = impl->parts[x].parent;
            if (x != j) continue;
            const JPH::Vec3 mid = (q.a + q.b) * 0.5f;
            const float len = (q.b - q.a).Length();
            inertia += q.mass * ((mid - p.a).LengthSq() + len * len / 12.0f + 0.25f * q.radius * q.radius);
        }
        p.carried = std::max(inertia, 1e-4f);
    }

    // The joints: frames equal on both sides as built, so the motors' target "identity" is the pose of this moment.
    for (int j = 1; j < kReactJoints; ++j) {
        Impl::Part& p = impl->parts[j];
        if (!p.on) continue;
        const JPH::BodyID up = p.parent == kJointPelvis ? impl->anchor : impl->parts[p.parent].body;
        if (up.IsInvalid()) return false;
        const PartFeel& feel = kParts[j];
        const JPH::Vec3 twist = unit_or(p.b - p.a, JPH::Vec3::sAxisZ());
        JPH::Vec3 plane = twist.Cross(JPH::Vec3::sAxisZ());
        if (plane.LengthSq() < 1e-4f) plane = twist.Cross(JPH::Vec3::sAxisX());
        plane = plane.Normalized();
        JPH::SwingTwistConstraintSettings c;
        c.mSpace = JPH::EConstraintSpace::WorldSpace;
        c.mPosition1 = c.mPosition2 = JPH::RVec3(p.a);
        c.mTwistAxis1 = c.mTwistAxis2 = twist;
        c.mPlaneAxis1 = c.mPlaneAxis2 = plane;
        c.mNormalHalfConeAngle = c.mPlaneHalfConeAngle = feel.swing * kDeg;
        c.mTwistMinAngle = -feel.twist * kDeg;
        c.mTwistMaxAngle = feel.twist * kDeg;
        c.mSwingMotorSettings = JPH::MotorSettings(feel.frequency, feel.damping);
        c.mTwistMotorSettings = JPH::MotorSettings(feel.frequency, feel.damping);
        JPH::Constraint* made = bi.CreateConstraint(&c, up, p.body);
        if (!made) return false;
        p.joint = static_cast<JPH::SwingTwistConstraint*>(made);
        sys->AddConstraint(made);
        p.joint->SetSwingMotorState(JPH::EMotorState::Position);
        p.joint->SetTwistMotorState(JPH::EMotorState::Position);
        p.joint->SetTargetOrientationCS(JPH::Quat::sIdentity());
    }
    impl->update_tone(0.0f);
    impl_ = std::move(impl);
    built_ = true;
    return true;
}

bool HitRig::simulated(int joint) const {
    return built_ && joint > 0 && joint < kReactJoints && impl_->parts[joint].on;
}

void HitRig::strike(const JPH::Vec3& point, const JPH::Vec3& dir, float impulse, float window, ReactZone zone, float severity) {
    if (!built_ || !(impulse > 0.0f) || !std::isfinite(impulse)) return;
    Impl& m = *impl_;
    const JPH::Vec3 at = point * kSourceToJolt;
    JPH::Vec3 d = unit_or(dir, -JPH::Vec3::sAxisX());
    d = unit_or(JPH::Vec3(d.GetX(), d.GetY(), d.GetZ() * 0.4f), d); // a body is pushed along the ground, hardly lifted

    // The part the blow reaches: the nearest one, as the zone says for blows below the trunk.
    int struck = -1;
    float best = 1e30f;
    JPH::Vec3 surface = at;
    const bool leg = zone == ReactZone::LegL || zone == ReactZone::LegR;
    for (int j = 1; j < kReactJoints && !leg; ++j) {
        const Impl::Part& p = m.parts[j];
        if (!p.on) continue;
        JPH::Vec3 q;
        const float dist = segment_distance(at, p.a, p.b, &q) - p.radius;
        if (dist < best) { best = dist; struck = j; surface = q; }
    }
    if (struck < 0 || best > 0.30f) {
        // Nowhere near a part of this pose (or a leg): the lowest spine part takes it at its middle.
        for (int j : {static_cast<int>(kJointSpine), static_cast<int>(kJointSpine1), static_cast<int>(kJointSpine2)}) {
            if (m.parts[j].on) { struck = j; break; }
        }
        if (struck < 0) return;
        const Impl::Part& p = m.parts[struck];
        surface = (p.a + p.b) * 0.5f;
        if (leg) impulse *= 0.35f;
    } else {
        // On the part's skin, so the lever is the body's own and not wherever the game put the hit point.
        const Impl::Part& p = m.parts[struck];
        const JPH::Vec3 out = at - surface;
        surface = surface + unit_or(out, -d) * std::min(out.Length(), p.radius);
    }
    // A light part is flung, not shot off: cap what goes directly into the struck part, and carry a realistic share of the
    // remaining momentum into the upper trunk at the attachment/hit lever (so head and shoulder shots rock the torso too).
    if (zone == ReactZone::Gut && is_trunk(struck)) impulse *= 0.55f; // gut shot punches hips back & folds torso forward
    float part_impulse = impulse;
    float carry_impulse = 0.0f;
    int carry_part = -1;
    JPH::Vec3 carry_at = surface;
    {
        const Impl::Part& p = m.parts[struck];
        const float strength = std::clamp(impulse / std::max(m.tuning.impulse, 0.1f), 0.2f, 3.0f);
        if (!is_trunk(struck)) {
            const float cap = p.mass * p.max_dv * std::sqrt(strength);
            if (impulse > cap) {
                part_impulse = cap;
                const float rem = impulse - cap;
                int top_trunk = -1;
                for (int j : {static_cast<int>(kJointSpine2), static_cast<int>(kJointSpine1), static_cast<int>(kJointSpine)}) {
                    if (m.parts[j].on) { top_trunk = j; break; }
                }
                if (top_trunk >= 0) {
                    if (struck == kJointHead || struck == kJointNeck) {
                        carry_part = top_trunk;
                        carry_impulse = rem * 0.45f;
                        carry_at = m.parts[top_trunk].b; // top of chest/neck socket
                    } else if (struck == kJointClavL || struck == kJointClavR ||
                               struck == kJointUpperArmL || struck == kJointUpperArmR) {
                        carry_part = top_trunk;
                        carry_impulse = rem * 0.65f;
                        carry_at = p.a; // shoulder socket lever twists the chest naturally
                    } else if (struck == kJointForearmL || struck == kJointForearmR) {
                        const int ua = (struck == kJointForearmL) ? kJointUpperArmL : kJointUpperArmR;
                        if (m.parts[ua].on) {
                            carry_part = ua;
                            carry_impulse = rem * 0.15f;
                            carry_at = m.parts[ua].b;
                        }
                    }
                }
            }
        }
        // Automatic fire: first hit lands at full punch; repeated hits on an already-moving / already-bent part saturate
        // progressively so bursts shake the NPC convincingly without folding them backward.
        const JPH::BodyInterface& bi = m.system->GetBodyInterface();
        const float moving = bi.GetLinearVelocity(p.body).Length();
        const float leaned = quat_angle(bi.GetRotation(p.body));
        const float damp = (1.0f + moving / 0.50f) * (1.0f + leaned / 0.13f);
        part_impulse /= damp;
        carry_impulse /= damp;
    }
    const float clamped_window = std::clamp(window, kStep, 0.25f);
    {
        Impl::Blow b;
        b.body = m.parts[struck].body;
        b.impulse = d * part_impulse;
        b.at = surface;
        b.window = clamped_window;
        m.blows.push_back(b);
    }
    if (carry_part >= 0 && carry_impulse > 0.1f) {
        Impl::Blow cb;
        cb.body = m.parts[carry_part].body;
        cb.impulse = d * carry_impulse;
        cb.at = carry_at;
        cb.window = clamped_window * 1.25f;
        m.blows.push_back(cb);
    }
    if (m.blows.size() > 64) m.blows.erase(m.blows.begin(), m.blows.end() - 64);

    // Muscle tone: the struck part loses the most, its neighbours less the further they are (up and down the chain).
    severity = std::clamp(severity, 0.0f, 1.0f);
    auto hops = [&](int a, int b2) {
        // joints between a and b2 in the tree
        int da = 0, db = 0;
        int x = a, y = b2;
        while (x != y && x > 0 && y > 0) {
            if (m.parts[x].depth >= m.parts[y].depth) { x = m.parts[x].parent; ++da; }
            else { y = m.parts[y].parent; ++db; }
        }
        if (x != y) { // one of them reached the anchor
            while (x > 0) { x = m.parts[x].parent; ++da; }
            while (y > 0) { y = m.parts[y].parent; ++db; }
        }
        return da + db;
    };
    static const float kSpread[] = {1.0f, 0.62f, 0.36f, 0.18f};
    for (int j = 1; j < kReactJoints; ++j) {
        Impl::Part& p = m.parts[j];
        if (!p.on) continue;
        const int h = hops(struck, j);
        if (h > 3) continue;
        float lose = m.tuning.loosen * severity * kSpread[h];
        if (is_trunk(j)) lose = std::min(lose, 1.0f - m.tuning.spine_brace);
        // The neck holds the head up through a body blow; only a blow to the head itself (or the neck) loosens it fully.
        if ((j == kJointHead || j == kJointNeck) && struck != kJointHead && struck != kJointNeck) lose *= 0.45f;
        if (!(lose > 0.0f)) continue;
        const float now = p.loss;
        p.loss_peak = std::max(now, lose);
        p.loss_age = 0.0f;
        p.loss_hold = m.tuning.hold * (h == 0 ? 1.4f : 1.0f);
    }
}

void HitRig::reflex(int joint, const JPH::Vec3& axis, float degrees, float delay, float hold) {
    if (!simulated(joint) || !std::isfinite(degrees) || std::fabs(degrees) < 0.01f) return;
    Impl::Reflex r;
    r.joint = joint;
    r.axis = unit_or(axis, JPH::Vec3::sAxisY());
    r.radians = degrees * kDeg;
    r.delay = std::max(delay, 0.0f);
    r.hold = std::max(hold, 0.0f);
    impl_->reflexes.push_back(r);
    if (impl_->reflexes.size() > 32) impl_->reflexes.erase(impl_->reflexes.begin());
}

void HitRig::advance(float dt) {
    if (!built_ || !(dt > 0.0f)) return;
    Impl& m = *impl_;
    m.accumulator += std::min(dt, 0.1f);
    JPH::BodyInterface& bi = m.system->GetBodyInterface();
    while (m.accumulator >= kStep) {
        m.accumulator -= kStep;
        age_ += kStep;
        // The blows: a raised cosine of force, so the motion starts without a corner.
        for (Impl::Blow& b : m.blows) {
            const float mid = b.age + 0.5f * kStep;
            b.age += kStep;
            if (mid > b.window) continue;
            const float share = (1.0f - std::cos(2.0f * kPi * mid / b.window)) / b.window * kStep;
            bi.AddImpulse(b.body, b.impulse * share, JPH::RVec3(b.at));
        }
        m.blows.erase(std::remove_if(m.blows.begin(), m.blows.end(), [](const Impl::Blow& b) { return b.age > b.window; }), m.blows.end());
        // The reflexes move the motors' targets.
        JPH::Vec3 bend[kReactJoints];
        for (JPH::Vec3& v : bend) v = JPH::Vec3::sZero();
        for (Impl::Reflex& r : m.reflexes) {
            r.age += kStep;
            bend[r.joint] += r.axis * r.amount();
        }
        m.reflexes.erase(std::remove_if(m.reflexes.begin(), m.reflexes.end(), [](const Impl::Reflex& r) { return r.done(); }),
                         m.reflexes.end());
        for (int j = 1; j < kReactJoints; ++j) {
            Impl::Part& p = m.parts[j];
            if (!p.on) continue;
            const float a = bend[j].Length();
            p.joint->SetTargetOrientationBS(a > 1e-6f ? JPH::Quat::sRotation(bend[j] / a, a) : JPH::Quat::sIdentity());
        }
        m.update_tone(kStep);
        m.system->Update(kStep, 1, temp_allocator(), job_system());
    }
}

JPH::Quat HitRig::turn(int joint) const {
    if (!simulated(joint)) return JPH::Quat::sIdentity();
    const Impl& m = *impl_;
    const JPH::BodyInterface& bi = m.system->GetBodyInterface();
    const JPH::Quat mine = bi.GetRotation(m.parts[joint].body);
    const int up = m.parts[joint].parent;
    const JPH::Quat above = up > 0 && m.parts[up].on ? bi.GetRotation(m.parts[up].body) : JPH::Quat::sIdentity();
    const JPH::Quat q = (mine * above.Conjugated()).Normalized();
    return std::isfinite(q.GetW()) ? q : JPH::Quat::sIdentity();
}

float HitRig::largest_degrees() const {
    if (!built_) return 0.0f;
    float worst = 0.0f;
    const JPH::BodyInterface& bi = impl_->system->GetBodyInterface();
    for (const Impl::Part& p : impl_->parts) {
        if (p.on) worst = std::max(worst, quat_angle(bi.GetRotation(p.body)) / kDeg);
    }
    return worst;
}

float HitRig::tone_of(int joint) const {
    return simulated(joint) ? 1.0f - impl_->parts[joint].loss : 1.0f;
}

bool HitRig::resting() const {
    if (!built_) return true;
    const Impl& m = *impl_;
    if (!m.blows.empty() || !m.reflexes.empty()) return false;
    const JPH::BodyInterface& bi = m.system->GetBodyInterface();
    for (const Impl::Part& p : m.parts) {
        if (!p.on) continue;
        if (p.loss > 0.002f) return false;
        if (quat_angle(bi.GetRotation(p.body)) > 0.12f * kDeg) return false;
        if (bi.GetAngularVelocity(p.body).Length() > 1.5f * kDeg) return false;
    }
    return true;
}

} // namespace jr
