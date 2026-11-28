#pragma once

#include <Jolt/Jolt.h>
#include <Jolt/Math/Mat44.h>
#include <Jolt/Math/Quat.h>
#include <Jolt/Math/Vec3.h>
#include <cmath>
#include <cstring>

namespace jr {

// VTMB Source units (inches, Z-up, right-handed) <-> Jolt meters (Z-up, right-handed).
// Keeping Z-up in Jolt (gravity = (0, 0, -9.81)) avoids any axis swizzle or handedness flip.
constexpr float kSourceToJolt = 0.0254f;
constexpr float kJoltToSource = 1.0f / kSourceToJolt;

inline JPH::Vec3 source_pos_to_jolt(const float p[3]) {
    return JPH::Vec3(p[0] * kSourceToJolt, p[1] * kSourceToJolt, p[2] * kSourceToJolt);
}

inline void jolt_pos_to_source(JPH::RVec3Arg p, float out[3]) {
    out[0] = static_cast<float>(p.GetX()) * kJoltToSource;
    out[1] = static_cast<float>(p.GetY()) * kJoltToSource;
    out[2] = static_cast<float>(p.GetZ()) * kJoltToSource;
}

// Convert Source Euler angles (pitch, yaw, roll in degrees) to Jolt unit quaternion.
// Matches Source Engine AngleMatrix: R = Rz(yaw) * Ry(pitch) * Rx(roll).
inline JPH::Quat source_angles_to_jolt_quat(const float angles[3]) {
    constexpr float kDeg2Rad = 3.14159265358979323846f / 180.0f;
    const float sp = std::sin(angles[0] * kDeg2Rad), cp = std::cos(angles[0] * kDeg2Rad);
    const float sy = std::sin(angles[1] * kDeg2Rad), cy = std::cos(angles[1] * kDeg2Rad);
    const float sr = std::sin(angles[2] * kDeg2Rad), cr = std::cos(angles[2] * kDeg2Rad);
    const JPH::Vec3 cx(cp * cy, cp * sy, -sp);
    const JPH::Vec3 cy_v(sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, sr * cp);
    const JPH::Vec3 cz(cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp);
    JPH::Mat44 m(
        JPH::Vec4(cx, 0.0f),
        JPH::Vec4(cy_v, 0.0f),
        JPH::Vec4(cz, 0.0f),
        JPH::Vec4(0.0f, 0.0f, 0.0f, 1.0f));
    return m.GetQuaternion().Normalized();
}

// Convert Source row-major matrix3x4_t (12 floats) into Jolt position (meters) and unit quaternion.
// Orthonormalizes the 3x3 basis so uniform/non-uniform model scale does not corrupt rotation.
inline void source_mat3x4_to_jolt(const float m[12], JPH::RVec3& out_pos, JPH::Quat& out_rot) {
    out_pos = JPH::RVec3(m[3] * kSourceToJolt, m[7] * kSourceToJolt, m[11] * kSourceToJolt);

    JPH::Vec3 cx(m[0], m[4], m[8]);
    JPH::Vec3 cy(m[1], m[5], m[9]);
    JPH::Vec3 cz(m[2], m[6], m[10]);

    const float lx = cx.Length();
    cx = (lx > 1e-6f) ? (cx / lx) : JPH::Vec3::sAxisX();
    cy = cy - cx * cy.Dot(cx);
    const float ly = cy.Length();
    cy = (ly > 1e-6f) ? (cy / ly) : JPH::Vec3::sAxisY();
    cz = cx.Cross(cy);
    const float lz = cz.Length();
    cz = (lz > 1e-6f) ? (cz / lz) : JPH::Vec3::sAxisZ();

    JPH::Mat44 rot_mat(
        JPH::Vec4(cx, 0.0f),
        JPH::Vec4(cy, 0.0f),
        JPH::Vec4(cz, 0.0f),
        JPH::Vec4(0.0f, 0.0f, 0.0f, 1.0f));
    out_rot = rot_mat.GetQuaternion().Normalized();
}

// Convert Jolt world transform (meters) back to Source row-major matrix3x4_t (inches).
inline void jolt_to_source_mat3x4(JPH::RVec3Arg pos, JPH::QuatArg rot, float out[12]) {
    const JPH::Mat44 r = JPH::Mat44::sRotation(rot);
    const JPH::Vec3 c0 = r.GetAxisX();
    const JPH::Vec3 c1 = r.GetAxisY();
    const JPH::Vec3 c2 = r.GetAxisZ();
    out[0] = c0.GetX(); out[1] = c1.GetX(); out[2]  = c2.GetX(); out[3]  = static_cast<float>(pos.GetX()) * kJoltToSource;
    out[4] = c0.GetY(); out[5] = c1.GetY(); out[6]  = c2.GetY(); out[7]  = static_cast<float>(pos.GetY()) * kJoltToSource;
    out[8] = c0.GetZ(); out[9] = c1.GetZ(); out[10] = c2.GetZ(); out[11] = static_cast<float>(pos.GetZ()) * kJoltToSource;
}

// Multiply two Source row-major 3x4 matrices: out = a * b (aliasing safe).
inline void mat3x4_concat(const float a[12], const float b[12], float out[12]) {
    float t[12];
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 4; ++col) {
            float v = a[row * 4 + 0] * b[0 * 4 + col]
                    + a[row * 4 + 1] * b[1 * 4 + col]
                    + a[row * 4 + 2] * b[2 * 4 + col];
            if (col == 3) v += a[row * 4 + 3];
            t[row * 4 + col] = v;
        }
    }
    std::memcpy(out, t, sizeof(t));
}

// General 3x4 affine inverse (handles scaled skeletons cleanly).
inline bool mat3x4_invert(const float m[12], float out[12]) {
    const double a = m[0], b = m[1], c = m[2];
    const double d = m[4], e = m[5], f = m[6];
    const double g = m[8], h = m[9], i = m[10];
    const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if (!std::isfinite(det) || std::fabs(det) < 1e-12) return false;
    const double inv[9] = {
        (e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det,
        (f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det,
        (d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det
    };
    float t[12];
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) t[row * 4 + col] = static_cast<float>(inv[row * 3 + col]);
        t[row * 4 + 3] = static_cast<float>(-(inv[row * 3 + 0] * m[3] + inv[row * 3 + 1] * m[7] + inv[row * 3 + 2] * m[11]));
    }
    std::memcpy(out, t, sizeof(t));
    return true;
}

// Compute clamped linear and angular velocity (Jolt meters/s and rad/s) between two poses.
inline void compute_pose_velocity(
    JPH::RVec3Arg prev_pos, JPH::QuatArg prev_rot,
    JPH::RVec3Arg curr_pos, JPH::QuatArg curr_rot,
    float dt,
    JPH::Vec3& out_lin_vel, JPH::Vec3& out_ang_vel)
{
    if (dt < 1e-4f || dt > 0.25f) {
        out_lin_vel = JPH::Vec3::sZero();
        out_ang_vel = JPH::Vec3::sZero();
        return;
    }
    JPH::Vec3 lin = JPH::Vec3(curr_pos - prev_pos) / dt;
    const float lin_len = lin.Length();
    constexpr float kMaxLinSpeed = 12.0f; // m/s
    if (!std::isfinite(lin_len)) lin = JPH::Vec3::sZero();
    else if (lin_len > kMaxLinSpeed) lin *= (kMaxLinSpeed / lin_len);
    out_lin_vel = lin;

    JPH::Quat dq = curr_rot * prev_rot.Conjugated();
    if (dq.GetW() < 0.0f) dq = -dq;
    JPH::Vec3 axis;
    float angle = 0.0f;
    dq.GetAxisAngle(axis, angle);
    JPH::Vec3 ang = axis * (angle / dt);
    const float ang_len = ang.Length();
    constexpr float kMaxAngSpeed = 15.0f; // rad/s
    if (!std::isfinite(ang_len)) ang = JPH::Vec3::sZero();
    else if (ang_len > kMaxAngSpeed) ang *= (kMaxAngSpeed / ang_len);
    out_ang_vel = ang;
}

// ---- Bone transforms as position / rotation / scale ----
// Positions stay in Source units (inches) so a matrix -> BoneTRS -> matrix round trip is exact. Scale is kept per axis
// (BLSE model scale and bone modifiers) and never feeds into child positions: those are stored as plain offsets.
struct BoneTRS {
    JPH::Vec3 pos = JPH::Vec3::sZero();
    JPH::Quat rot = JPH::Quat::sIdentity();
    JPH::Vec3 scale = JPH::Vec3::sReplicate(1.0f);
};

inline BoneTRS trs_from_mat3x4(const float m[12]) {
    BoneTRS t;
    JPH::RVec3 unused;
    source_mat3x4_to_jolt(m, unused, t.rot);
    t.pos = JPH::Vec3(m[3], m[7], m[11]);
    t.scale = JPH::Vec3(
        std::sqrt(m[0] * m[0] + m[4] * m[4] + m[8] * m[8]),
        std::sqrt(m[1] * m[1] + m[5] * m[5] + m[9] * m[9]),
        std::sqrt(m[2] * m[2] + m[6] * m[6] + m[10] * m[10]));
    return t;
}

inline void trs_to_mat3x4(const BoneTRS& t, float out[12]) {
    const JPH::Mat44 r = JPH::Mat44::sRotation(t.rot);
    const JPH::Vec3 c0 = r.GetAxisX() * t.scale.GetX();
    const JPH::Vec3 c1 = r.GetAxisY() * t.scale.GetY();
    const JPH::Vec3 c2 = r.GetAxisZ() * t.scale.GetZ();
    out[0] = c0.GetX(); out[1] = c1.GetX(); out[2]  = c2.GetX(); out[3]  = t.pos.GetX();
    out[4] = c0.GetY(); out[5] = c1.GetY(); out[6]  = c2.GetY(); out[7]  = t.pos.GetY();
    out[8] = c0.GetZ(); out[9] = c1.GetZ(); out[10] = c2.GetZ(); out[11] = t.pos.GetZ();
}

// child relative to parent (scale stays the child's own world scale).
inline BoneTRS trs_local(const BoneTRS& parent, const BoneTRS& child) {
    BoneTRS l;
    const JPH::Quat inv = parent.rot.Conjugated();
    l.pos = inv * (child.pos - parent.pos);
    l.rot = (inv * child.rot).Normalized();
    l.scale = child.scale;
    return l;
}

inline BoneTRS trs_apply(const BoneTRS& parent, const BoneTRS& local) {
    BoneTRS w;
    w.pos = parent.pos + parent.rot * local.pos;
    w.rot = (parent.rot * local.rot).Normalized();
    w.scale = local.scale;
    return w;
}

// Parent world from a known child world and the child's local transform.
inline BoneTRS trs_parent_of(const BoneTRS& child_world, const BoneTRS& child_local, const JPH::Vec3& parent_scale) {
    BoneTRS p;
    p.rot = (child_world.rot * child_local.rot.Conjugated()).Normalized();
    p.pos = child_world.pos - p.rot * child_local.pos;
    p.scale = parent_scale;
    return p;
}

// Turn by a fraction of d along the arc d itself describes (no flip: w < 0 means the arc is longer than 180 degrees).
inline JPH::Quat quat_fraction(JPH::QuatArg d, float f) {
    const JPH::Vec3 v(d.GetX(), d.GetY(), d.GetZ());
    const float s = v.Length();
    if (s < 1e-6f) return JPH::Quat::sIdentity();
    const float half = std::atan2(s, d.GetW()); // 0..pi
    return JPH::Quat::sRotation(v / s, 2.0f * half * f);
}

// Blend: w = 0 gives a, w = 1 gives b. The first call takes the shortest arc; `arc` then remembers which way round it went.
// Both ends move while a blend runs (animation and physics), and at about 180 degrees apart the shortest way changes sides
// from one frame to the next: without the memory the bone would jump to the other side.
struct BlendArc {
    JPH::Quat delta = JPH::Quat::sIdentity();
    bool valid = false;
};

inline BoneTRS trs_blend(const BoneTRS& a, const BoneTRS& b, float w, BlendArc* arc = nullptr) {
    JPH::Quat d = (a.rot.Conjugated() * b.rot).Normalized();
    const bool flip = (arc && arc->valid) ? d.Dot(arc->delta) < 0.0f : d.GetW() < 0.0f;
    if (flip) d = -d;
    if (arc) {
        arc->delta = d;
        arc->valid = true;
    }
    if (w <= 0.0f) return a;
    if (w >= 1.0f) return b;
    BoneTRS o;
    o.pos = a.pos + (b.pos - a.pos) * w;
    o.rot = (a.rot * quat_fraction(d, w)).Normalized();
    o.scale = a.scale + (b.scale - a.scale) * w;
    return o;
}

inline float smootherstep01(float t) {
    if (t <= 0.0f) return 0.0f;
    if (t >= 1.0f) return 1.0f;
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); // zero velocity and acceleration at both ends
}

} // namespace jr
