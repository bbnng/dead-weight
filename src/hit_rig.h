#pragma once

// v0.8.2: the physics of a living body's hit reaction (Jolt Physics active ragdoll).
//
// A small, private Jolt world per struck character: the pelvis is a kinematic anchor (the legs stay the game's, with the
// spring layer of live_anim.h shifting the hips over planted feet); the spine, neck, head, shoulders, arms and hands are
// dynamic capsules with a body's real mass distribution, joined by swing-twist constraints whose position motors hold
// the pose the body had when the blow came (as PoweredRigTest's DriveToPoseUsingMotors holds an animation).
//
// A blow is a real impulse (N*s) at the point it struck, spread over a few hundredths of a second so even its onset has no
// corner. The struck part and its neighbours lose most of their muscle tone at once, hold it lost for a moment and then
// regain it smoothly (the tone curve of godot-active-ragdoll and Unity.Humanoid.ActiveRagdoll); the motion therefore runs
// through the shoulder, spine, neck and arms with real inertia and comes back heavy and critically damped, with no
// spring bounce. There is no gravity and no collision in this world: a standing body holds itself up anyway (the
// animation does that), so only what the blow adds is simulated.
//
// The result is read as one turn per joint relative to its physics parent, in the character's facing frame at the time
// of the first blow, and laid over whatever the game animates now (HitReaction::apply). Units: Source inches outside,
// Jolt meters inside, Z up.

#include "live_anim.h"

#include <memory>

namespace jr {


class HitRig {
public:
    HitRig();
    ~HitRig();
    HitRig(const HitRig&) = delete;
    HitRig& operator=(const HitRig&) = delete;

    // Builds the body from the pose `world` (rig.bone_count bone transforms). False if Jolt is not set up or the pose is
    // unusable; the caller then falls back to the spring reaction.
    bool build(const ReactRig& rig, const std::vector<BoneTRS>& world, const HitRigTuning& tuning);
    bool built() const { return built_; }

    // A blow: `impulse` N*s travelling along `dir` (world) at `point` (world, Source units), spread over `window` seconds.
    // `zone` decides which parts lose their tone; `severity` 0..1 how much of it.
    void strike(const JPH::Vec3& point, const JPH::Vec3& dir, float impulse, float window, ReactZone zone, float severity);
    // A reflex: the motors themselves bend `joint` by `degrees` about `axis` (world) for a moment (a gut shot doubles the
    // body over, a head shot pulls the head in). The muscles then let go of it as smoothly as they took it.
    void reflex(int joint, const JPH::Vec3& axis, float degrees, float delay, float hold);
    void advance(float dt);

    // The turn of `joint` relative to the joint it hangs on in the physics (identity: none), in the frame the body was
    // built in (the character's facing then: x forward, y left, z up).
    JPH::Quat turn(int joint) const;
    JPH::Quat frame() const { return frame_rot_; }
    bool simulated(int joint) const;
    // Every part is back where it was held and every muscle has its tone again.
    bool resting() const;
    float seconds() const { return age_; }
    // Tests: the largest turn of any part from where it was held (degrees), and the tone a joint has now (0..1).
    float largest_degrees() const;
    float tone_of(int joint) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool built_ = false;
    JPH::Quat frame_rot_ = JPH::Quat::sIdentity();
    float age_ = 0.0f;
};

} // namespace jr
