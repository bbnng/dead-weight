#include "../src/bsp_world.h"
#include "../src/client_props.h"
#include "../src/config_util.h"
#include "../src/corpse_cleanup.h"
#include "../src/game_files.h"
#include "../src/hit_rig.h"
#include "../src/math_util.h"
#include "../src/npc_bump.h"
#include "../src/physics_world.h"
#include "../src/static_props.h"
#include "../src/studio_ragdoll.h"

#include <Jolt/Core/Memory.h>
#include <Jolt/Physics/Collision/GroupFilterTable.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

void check(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failed;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}
#define CHECK(x) check((x), #x, __LINE__)

void test_math_roundtrip() {
    // 90-degree yaw rotation + translation (100, -50, 72) in Source units.
    float src[12] = {
        0.0f, -1.0f, 0.0f, 100.0f,
        1.0f,  0.0f, 0.0f, -50.0f,
        0.0f,  0.0f, 1.0f,  72.0f
    };
    JPH::RVec3 pos;
    JPH::Quat rot;
    jr::source_mat3x4_to_jolt(src, pos, rot);

    float dst[12] = {};
    jr::jolt_to_source_mat3x4(pos, rot, dst);
    for (int i = 0; i < 12; ++i) {
        CHECK(std::fabs(src[i] - dst[i]) < 1e-3f);
    }

    // Invert + concat yields identity.
    float inv[12] = {}, id[12] = {};
    CHECK(jr::mat3x4_invert(src, inv));
    jr::mat3x4_concat(src, inv, id);
    CHECK(std::fabs(id[0] - 1.0f) < 1e-4f && std::fabs(id[5] - 1.0f) < 1e-4f && std::fabs(id[10] - 1.0f) < 1e-4f);
    CHECK(std::fabs(id[3]) < 1e-3f && std::fabs(id[7]) < 1e-3f && std::fabs(id[11]) < 1e-3f);
}

void test_brush_clipping() {
    // Axis-aligned floor slab: x in [-200, 200], y in [-200, 200], z in [-16, 0] (Source units).
    const jr::BrushPlane slab[6] = {
        { 1,  0,  0, 200.0f},
        {-1,  0,  0, 200.0f},
        { 0,  1,  0, 200.0f},
        { 0, -1,  0, 200.0f},
        { 0,  0,  1,   0.0f},
        { 0,  0, -1,  16.0f},
    };
    JPH::TriangleList tris;
    jr::clip_brush_to_triangles(slab, 6, tris);
    // 6 faces * 2 triangles = 12 triangles.
    CHECK(tris.size() == 12);
    // Verify top face vertices sit at z == 0 and bottom face at z == -16 * 0.0254.
    bool saw_top = false, saw_bottom = false;
    for (const auto& t : tris) {
        for (int k = 0; k < 3; ++k) {
            if (std::fabs(t.mV[k].z) < 1e-4f) saw_top = true;
            if (std::fabs(t.mV[k].z - (-16.0f * jr::kSourceToJolt)) < 1e-4f) saw_bottom = true;
        }
    }
    CHECK(saw_top && saw_bottom);
}

void test_ragdoll_build_and_drop() {
    jr::PhysicsWorld world;
    std::string err;
    CHECK(world.init(err));

    // Build a floor slab at z = 0 using clip_brush_to_triangles.
    const jr::BrushPlane floor_slab[6] = {
        { 1,  0,  0, 500.0f}, {-1,  0,  0, 500.0f},
        { 0,  1,  0, 500.0f}, { 0, -1,  0, 500.0f},
        { 0,  0,  1,   0.0f}, { 0,  0, -1,  32.0f},
    };
    JPH::TriangleList tris;
    jr::clip_brush_to_triangles(floor_slab, 6, tris);
    CHECK(world.load_world_from_triangles(tris));
    CHECK(world.world_triangle_count() == 12);

    // Build a synthetic humanoid StudioModelDesc matching VTMB Bip01 naming.
    jr::StudioModelDesc desc;
    desc.name = "models/test/humanoid.mdl";
    desc.bones = {
        {"Bip01",            -1},
        {"Bip01 Pelvis",      0},
        {"Bip01 Spine",       1},
        {"Bip01 Spine2",      2},
        {"Bip01 Head",        3},
        {"Bip01 L UpperArm",  3},
        {"Bip01 L Forearm",   5},
        {"Bip01 L Hand",      6}, // non-simulated child bone
        {"Bip01 R UpperArm",  3},
        {"Bip01 R Forearm",   8},
        {"Bip01 L Thigh",     1},
        {"Bip01 L Calf",     10},
        {"Bip01 R Thigh",     1},
        {"Bip01 R Calf",     12},
    };
    // Provide hitboxes for pelvis, spine2, head.
    desc.hitboxes = {
        {1, 3, {-5, -6, -4}, {5, 6, 4}},
        {3, 2, {-6, -7, -5}, {6, 7, 5}},
        {4, 1, {-4, -4, -4}, {4, 4, 5}},
    };

    // Initial standing pose (Source inches, z from 36 to 68).
    const int nb = static_cast<int>(desc.bones.size());
    std::vector<float> bones(static_cast<std::size_t>(nb) * 12, 0.0f);
    const float z_pos[14] = {0, 38, 44, 54, 66, 56, 46, 38, 56, 46, 34, 18, 34, 18};
    const float y_pos[14] = {0,  0,  0,  0,  0,  8,  8,  8, -8, -8,  5,  5, -5, -5};
    for (int i = 0; i < nb; ++i) {
        float* m = bones.data() + i * 12;
        m[0] = m[5] = m[10] = 1.0f;
        m[3] = 0.0f; m[7] = y_pos[i]; m[11] = z_pos[i];
    }

    jr::RagdollTemplate tmpl;
    CHECK(jr::build_ragdoll_template_from_desc(desc, bones.data(), tmpl));
    CHECK(tmpl.parts.size() == 12); // all except Bip01 and Bip01 L Hand
    CHECK(tmpl.bone_to_part[7] == -1 && tmpl.bone_anchor_part[7] == tmpl.bone_to_part[6]);

    // Drop a test box from z = 60 inches and simulate 2 seconds -> must settle near floor (z > -2, z < 15).
    const float start[3] = {0.0f, 0.0f, 60.0f};
    const float fwd[3] = {1.0f, 0.0f, 0.0f};
    CHECK(world.spawn_test_box(start, fwd, 0.0f));
    for (int f = 0; f < 120; ++f) world.step(1.0f / 60.0f, 1.0f);

    // Check debug lines are produced and box is resting above z = 0 (not fallen to -infinity).
    std::vector<jr::DebugLine> lines;
    const float cam[3] = {0, 0, 64};
    world.collect_debug_lines(cam, 1, lines);
    CHECK(lines.size() == 12); // 12 edges of the box
    float avg_z = 0.0f;
    for (const auto& l : lines) avg_z += 0.5f * (l.z0 + l.z1);
    avg_z /= static_cast<float>(lines.size());
    CHECK(avg_z > 0.0f && avg_z < 20.0f);

    // Spawn a real ragdoll with a heavy Potence/shotgun impulse and verify anti-culling bounds track it!
    world.clear_dynamic();
    jr::PhysicsTuning tuning = world.tuning();
    tuning.bounds_padding = 24.0f;
    tuning.max_initial_speed = 12.0f;
    world.apply_tuning(tuning);

    void* fake_ent = reinterpret_cast<void*>(0x12345678u);
    jr::KillEvent kev;
    kev.entity_index = 42;
    kev.damage = 120.0f;
    kev.force[0] = 5000.0f; kev.force[1] = 0.0f; kev.force[2] = 0.0f;
    kev.hit_pos[0] = 0.0f; kev.hit_pos[1] = 0.0f; kev.hit_pos[2] = 54.0f;
    kev.impulse_mult = 2.5f;
    kev.hit_kind = static_cast<std::uint8_t>(jr::HitKind::Potence);
    CHECK(world.spawn_ragdoll_for_test(42, fake_ent, desc, bones.data(), kev, 1.0));

    float wmin0[3] = {}, wmax0[3] = {};
    CHECK(world.get_ragdoll_world_bounds(fake_ent, wmin0, wmax0));
    CHECK(wmax0[2] > 60.0f && wmin0[2] < 20.0f);

    // Simulate 1.5 seconds: ragdoll should launch in +X and settle on the floor slab (not tunnel through).
    for (int f = 0; f < 90; ++f) world.step(1.0f / 60.0f, 1.0f);

    float wmin1[3] = {}, wmax1[3] = {};
    CHECK(world.get_ragdoll_world_bounds(fake_ent, wmin1, wmax1));
    CHECK(wmax1[0] > wmax0[0] + 10.0f); // moved forward in +X
    CHECK(wmin1[2] > -40.0f && wmax1[2] < 80.0f); // stayed on floor slab

    // Verify rotation-invariant local bounds around the original death origin (0,0,0) enclose the moved ragdoll.
    const float death_origin[3] = {0.0f, 0.0f, 0.0f};
    float lmin[3] = {}, lmax[3] = {};
    CHECK(world.get_ragdoll_local_bounds(fake_ent, death_origin, lmin, lmax));
    CHECK(lmax[0] >= wmax1[0] && lmin[0] <= -wmax1[0]);

    // Verify live tuning reload doesn't break active ragdolls (shared_ptr template ownership).
    tuning.ragdoll.joint_friction = 1.5f;
    world.apply_tuning(tuning);
    for (int f = 0; f < 10; ++f) world.step(1.0f / 60.0f, 1.0f);
    CHECK(world.active_ragdoll_count() == 1);

    // Verify kinematic door/prop sync: place a kinematic door wall right in front of a moving test box and confirm it blocks it.
    world.clear_dynamic();
    jr::KinematicPropDesc door;
    door.entity_index = 100;
    door.origin[0] = 40.0f; door.origin[1] = 0.0f; door.origin[2] = 32.0f;
    door.mins[0] = -4.0f; door.mins[1] = -32.0f; door.mins[2] = -32.0f;
    door.maxs[0] =  4.0f; door.maxs[1] =  32.0f; door.maxs[2] =  32.0f;
    door.is_door = true;
    world.sync_kinematic_props({door}, 1.0f / 60.0f);
    CHECK(world.kinematic_prop_count() == 1);

    const float box_start[3] = {0.0f, 0.0f, 20.0f};
    const float box_fwd[3] = {1.0f, 0.0f, 0.0f};
    CHECK(world.spawn_test_box(box_start, box_fwd, 250.0f));
    for (int f = 0; f < 60; ++f) world.step(1.0f / 60.0f, 1.0f);
    std::vector<jr::DebugLine> door_lines;
    world.collect_debug_lines(cam, 1, door_lines);
    CHECK(door_lines.size() == 24); // 12 edges for test box + 12 edges for kinematic door
    // Test box (first 12 lines) must be stopped before x = 40 (the door wall).
    float box_max_x = -1e9f;
    for (std::size_t i = 0; i < 12; ++i) {
        if (door_lines[i].x0 > box_max_x) box_max_x = door_lines[i].x0;
        if (door_lines[i].x1 > box_max_x) box_max_x = door_lines[i].x1;
    }
    CHECK(box_max_x < 40.0f);

    // Phase 2 test: Knockback -> Recovering -> smooth release, and Knockback -> Dead seamless promotion!
    world.clear_dynamic();
    void* fake_npc2 = reinterpret_cast<void*>(0x22334455u);
    jr::KillEvent flinch_ev;
    flinch_ev.entity_index = 55;
    flinch_ev.damage = 18.0f;
    flinch_ev.force[0] = 2000.0f;
    flinch_ev.hit_pos[2] = 56.0f;
    CHECK(world.spawn_ragdoll_for_test(55, fake_npc2, desc, bones.data(), flinch_ev, 10.0, jr::RagdollMode::Knockback));
    CHECK(world.entity_ragdoll_mode(55) == jr::RagdollMode::Knockback);
    std::vector<float> live_bones = bones;
    for (int f = 0; f < 10; ++f) {
        live_bones = bones;
        world.on_client_bones(55, 55, fake_npc2, nullptr, live_bones.data(), nb, 10.0 + f * (1.0 / 60.0));
        world.step(1.0f / 60.0f, 1.0f);
    }
    world.end_knockback(55);
    // Still Knockback until min_time elapses:
    world.on_client_bones(55, 55, fake_npc2, nullptr, live_bones.data(), nb, 10.4);
    CHECK(world.entity_ragdoll_mode(55) == jr::RagdollMode::Knockback);
    // Past min_time -> enters Recovering:
    world.on_client_bones(55, 55, fake_npc2, nullptr, live_bones.data(), nb, 11.2);
    CHECK(world.entity_ragdoll_mode(55) == jr::RagdollMode::Recovering);
    // Advance past recovery blend time -> ragdoll must cleanly release itself!
    world.on_client_bones(55, 55, fake_npc2, nullptr, live_bones.data(), nb, 12.2);
    CHECK(world.active_ragdoll_count() == 0);

    // Verify Knockback -> Dead seamless promotion preserves the active ragdoll.
    CHECK(world.spawn_ragdoll_for_test(56, fake_npc2, desc, bones.data(), flinch_ev, 13.0, jr::RagdollMode::Knockback));
    CHECK(world.entity_ragdoll_mode(56) == jr::RagdollMode::Knockback);
    jr::KillEvent kill_ev = flinch_ev;
    kill_ev.entity_index = 56;
    world.queue_ragdoll(kill_ev);
    CHECK(world.entity_ragdoll_mode(56) == jr::RagdollMode::Dead);
    CHECK(world.active_ragdoll_count() == 1);

    world.shutdown();
}

// v0.7.1: when set, new Rigs carry the model's rest pose (standing straight: every local rotation identity), like the game's
// studio bones (+0x20 / +0x2C) do. Without it the trunk joints keep v0.7.0's frames (centred on the spawn pose).
bool g_rig_rest = false;

// ---- Knockback -> settle -> get-up (v0.5.0) ----
// A synthetic Bip01 humanoid posed by forward kinematics, and a stand-in for the game's animations: a knockback flight, a
// landing sequence that contains the get-up (as knockback_flying_land: impact, lying, rising, standing) and a run.
struct Rig {
    jr::StudioModelDesc desc;
    std::vector<JPH::Vec3> offset; // local position in the parent
    int nb = 0;

    Rig() {
        desc.name = "models/test/knockback_rig.mdl";
        desc.bones = {
            {"Bip01", -1}, {"Bip01 Pelvis", 0}, {"Bip01 Spine", 1}, {"Bip01 Spine2", 2}, {"Bip01 Head", 3},
            {"Bip01 L UpperArm", 3}, {"Bip01 L Forearm", 5}, {"Bip01 L Hand", 6},
            {"Bip01 R UpperArm", 3}, {"Bip01 R Forearm", 8}, {"Bip01 R Hand", 9},
            {"Bip01 L Thigh", 1}, {"Bip01 L Calf", 11}, {"Bip01 L Foot", 12},
            {"Bip01 R Thigh", 1}, {"Bip01 R Calf", 14}, {"Bip01 R Foot", 15},
        };
        desc.hitboxes = {
            {1, 3, {-5, -6, -4}, {5, 6, 4}}, {2, 2, {-4, -5, -3}, {4, 5, 3}}, {3, 2, {-5, -7, -5}, {5, 7, 5}},
            {4, 1, {-4, -4, -4}, {4, 4, 5}},
            {5, 4, {-2, -2, -11}, {2, 2, 0}}, {6, 4, {-2, -2, -12}, {2, 2, 0}},
            {8, 5, {-2, -2, -11}, {2, 2, 0}}, {9, 5, {-2, -2, -12}, {2, 2, 0}},
            {11, 6, {-3, -3, -16}, {3, 3, 0}}, {12, 6, {-2.5f, -2.5f, -18}, {2.5f, 2.5f, 0}},
            {14, 7, {-3, -3, -16}, {3, 3, 0}}, {15, 7, {-2.5f, -2.5f, -18}, {2.5f, 2.5f, 0}},
        };
        offset = {
            {0, 0, 38}, {0, 0, 0}, {0, 0, 5}, {0, 0, 9}, {0, 0, 12},
            {0, 8, 3}, {0, 2, -10}, {0, 0, -9}, {0, -8, 3}, {0, -2, -10}, {0, 0, -9},
            {0, 4, -3}, {0, 0, -16}, {0, 0, -16}, {0, -4, -3}, {0, 0, -16}, {0, 0, -16},
        };
        nb = static_cast<int>(desc.bones.size());
        if (g_rig_rest) {
            for (int b = 0; b < nb; ++b) {
                jr::StudioBoneInfo& bi = desc.bones[static_cast<std::size_t>(b)];
                bi.has_rest = true;
                bi.rest_pos[0] = offset[static_cast<std::size_t>(b)].GetX();
                bi.rest_pos[1] = offset[static_cast<std::size_t>(b)].GetY();
                bi.rest_pos[2] = offset[static_cast<std::size_t>(b)].GetZ();
            }
        }
    }

    // bip: world transform of Bip01; rot[b]: local rotations.
    void fk(const JPH::Vec3& bip_pos, const JPH::Quat& bip_rot, const std::vector<JPH::Quat>& rot, float scale, std::vector<float>& bones) const {
        bones.assign(static_cast<std::size_t>(nb) * 12, 0.0f);
        std::vector<jr::BoneTRS> w(static_cast<std::size_t>(nb));
        for (int b = 0; b < nb; ++b) {
            const std::size_t i = static_cast<std::size_t>(b);
            const int p = desc.bones[i].parent;
            if (p < 0) {
                w[i].pos = bip_pos;
                w[i].rot = bip_rot;
            } else {
                jr::BoneTRS l;
                l.pos = offset[i] * scale;
                l.rot = rot[i];
                w[i] = jr::trs_apply(w[static_cast<std::size_t>(p)], l);
            }
            w[i].scale = JPH::Vec3::sReplicate(scale);
            jr::trs_to_mat3x4(w[i], bones.data() + b * 12);
        }
    }

    std::vector<JPH::Quat> rest() const { return std::vector<JPH::Quat>(static_cast<std::size_t>(nb), JPH::Quat::sIdentity()); }

    void run(double t, const JPH::Vec3& at, std::vector<float>& bones, float scale = 1.0f) const {
        std::vector<JPH::Quat> r = rest();
        const float s = 0.6f * static_cast<float>(std::sin(t * 9.0));
        r[11] = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), s);
        r[14] = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), -s);
        r[12] = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), 0.4f + 0.3f * s);
        r[15] = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), 0.4f - 0.3f * s);
        r[5] = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), -s);
        r[8] = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), s);
        fk(JPH::Vec3(at.GetX(), at.GetY(), at.GetZ() + 38.0f * scale), JPH::Quat::sIdentity(), r, scale, bones);
    }

    // pitch: 0 standing .. 90 degrees on the back; z: pelvis height; fold: knees and hips.
    void body(const JPH::Vec3& at, float pitch, float z, float fold, std::vector<float>& bones, float yaw = 0.0f) const {
        std::vector<JPH::Quat> r = rest();
        for (int hip : {11, 14}) r[static_cast<std::size_t>(hip)] = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), -fold);
        for (int knee : {12, 15}) r[static_cast<std::size_t>(knee)] = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), 1.6f * fold);
        fk(JPH::Vec3(at.GetX(), at.GetY(), at.GetZ() + z),
           (JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), yaw) * JPH::Quat::sRotation(JPH::Vec3::sAxisY(), -pitch)).Normalized(), r, 1.0f, bones);
    }

    static float ramp(float x, float a, float b) { return std::clamp((x - a) / (b - a), 0.0f, 1.0f); }

    // The landing sequence at cycle c: impact by 13%, lies until 60%, stands at 82% (as the game's: pelvis at 4 units until
    // about 60%, upright at about 80%).
    void land(float c, const JPH::Vec3& at, std::vector<float>& bones, float yaw = 0.0f) const {
        const float down = ramp(c, 0.0f, 0.13f);
        const float up = jr::smootherstep01(ramp(c, 0.60f, 0.82f));
        const float lie = down * (1.0f - up);
        body(at, 1.5708f * (0.6f + 0.4f * down) * (1.0f - up), 38.0f - 32.0f * lie - 12.0f * (1.0f - down),
             0.9f * up * (1.0f - up) * 4.0f * 0.5f, bones, yaw);
    }

    JPH::Vec3 pos(const std::vector<float>& bones, int b) const {
        const float* m = bones.data() + b * 12;
        return JPH::Vec3(m[3], m[7], m[11]);
    }
    float lowest(const std::vector<float>& bones) const {
        float z = 1e30f;
        for (int b = 1; b < nb; ++b) if (b < 5 || b > 10) z = std::min(z, pos(bones, b).GetZ()); // trunk, head, legs
        return z;
    }
    float limb_error(const std::vector<float>& bones, float scale = 1.0f) const { // worst bone length error, in inches
        float e = 0.0f;
        for (int b = 2; b < nb; ++b) {
            const std::size_t i = static_cast<std::size_t>(b);
            const float len = (pos(bones, b) - pos(bones, desc.bones[i].parent)).Length();
            e = std::max(e, std::fabs(len - offset[i].Length() * scale));
        }
        return e;
    }
    float jump(const std::vector<float>& a, const std::vector<float>& b) const { // largest bone movement
        float d = 0.0f;
        for (int i = 1; i < nb; ++i) d = std::max(d, (pos(a, i) - pos(b, i)).Length());
        return d;
    }
    float kick(const std::vector<float>& a, const std::vector<float>& b, const std::vector<float>& c) const { // |a - 2b + c|
        float d = 0.0f;
        for (int i = 1; i < nb; ++i) d = std::max(d, (pos(a, i) - pos(b, i) * 2.0f + pos(c, i)).Length());
        return d;
    }
    float pose_diff(const std::vector<float>& a, const std::vector<float>& b) const {
        float d = 0.0f;
        for (std::size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
        return d;
    }
    JPH::Quat rot(const std::vector<float>& bones, int b) const { return jr::trs_from_mat3x4(bones.data() + b * 12).rot; }
};

void load_floor(jr::PhysicsWorld& world) {
    std::string err;
    CHECK(world.init(err));
    const jr::BrushPlane slab[6] = {
        { 1,  0,  0, 3000.0f}, {-1,  0,  0, 3000.0f}, { 0,  1,  0, 3000.0f}, { 0, -1,  0, 3000.0f},
        { 0,  0,  1,    0.0f}, { 0,  0, -1,   32.0f},
    };
    JPH::TriangleList tris;
    jr::clip_brush_to_triangles(slab, 6, tris);
    CHECK(world.load_world_from_triangles(tris));
}

jr::KillEvent punch(int idx) {
    jr::KillEvent ev;
    ev.entity_index = idx;
    ev.damage = 25.0f;
    ev.force[0] = 3000.0f;
    ev.hit_pos[2] = 56.0f;
    return ev;
}

struct KnockRun {
    float max_step = 0.0f;       // largest bone movement per 1/60 s while recovering
    float max_kick = 0.0f;       // largest change of a bone's movement from one frame to the next (a pop), per 1/60 s
    float release_step = 0.0f;   // distance between the last blended frame and the animation it hands over to
    float max_limb_error = 0.0f;
    float min_low = 1e30f, max_low = -1e30f; // lowest bone while recovering
    float hump = 0.0f;           // pelvis above both the ragdoll's and the animation's pelvis (a handstand, floating)
    float land_gap = 0.0f;       // ragdoll pelvis to animated pelvis when the recovery starts (horizontal)
    float turned = 0.0f;         // how far the pelvis turned while recovering, radians
    float direct = 0.0f;         // the shortest turn between the first and last pelvis orientation
    double recover_start = -1.0, recover_end = -1.0; // seconds after the landing sequence started
    bool released = false;
    bool saw_knockback = false;
};

// One full knockback of a running NPC: run -> flight -> landing sequence (contains the get-up) -> run on.
KnockRun simulate_flight(float fps, float land_duration, float land_yaw, bool send_down) {
    Rig rig;
    jr::PhysicsWorld world;
    load_floor(world);
    void* ent = reinterpret_cast<void*>(0x33445566u);
    const int idx = 70;
    KnockRun out;
    const double dt = 1.0 / fps;
    double now = 5.0;
    std::vector<float> anim, shown, prev, before;
    JPH::Vec3 at(0, 0, 0);

    for (int f = 0; f < 10; ++f, now += dt) { // running at 200 units/s
        at += JPH::Vec3(200.0f * static_cast<float>(dt), 0, 0);
        rig.run(now, at, anim);
        shown = anim;
        world.on_client_bones(idx, 70, ent, nullptr, shown.data(), rig.nb, now);
        world.step(static_cast<float>(dt), 1.0f);
        CHECK(rig.pose_diff(anim, shown) == 0.0f); // nothing to do: the animation is untouched
    }
    rig.run(now, at, anim);
    CHECK(world.spawn_ragdoll_for_test(idx, ent, rig.desc, anim.data(), punch(idx), now, jr::RagdollMode::Knockback, jr::KnockbackKind::Flight));

    // The server's flight: thrown back at 300 units/s, 220 up, gravity 800 (vampire.dll 0x2a0290, sv_gravity).
    double flight = 0.0;
    const double air_time = 2.0 * 220.0 / 800.0;
    prev = anim;
    while (flight < air_time) {
        now += dt; flight += dt;
        const float t = static_cast<float>(std::min(flight, air_time));
        const JPH::Vec3 p = at + JPH::Vec3(-300.0f * t, 0, 220.0f * t - 400.0f * t * t);
        rig.body(p, 1.5708f * 0.6f * std::min(1.0f, t * 4.0f), 26.0f + 12.0f * (1.0f - std::min(1.0f, t * 4.0f)), 0.2f, anim, land_yaw * std::min(1.0f, t * 2.0f));
        shown = anim;
        world.on_client_bones(idx, 70, ent, nullptr, shown.data(), rig.nb, now);
        out.saw_knockback = out.saw_knockback || world.entity_ragdoll_mode(idx) == jr::RagdollMode::Knockback;
        world.step(static_cast<float>(dt), 1.0f);
        before = prev;
        prev = shown;
    }
    at += JPH::Vec3(-300.0f * static_cast<float>(air_time), 0, 0);

    // Landing sequence, then running again; the ragdoll must be gone before the NPC runs.
    const double land_start = now;
    if (send_down) {
        jr::KnockbackDown guess;
        guess.entity_index = idx; guess.entity_handle = 70; guess.duration = 2.8f; guess.elapsed = 0.0f;
        world.knockback_down(guess, now);
    }
    bool measured = false, ended = false;
    bool was_recovering = false;
    float rag_pelvis_z = 0.0f;
    JPH::Quat first_rot = JPH::Quat::sIdentity(), last_rot = JPH::Quat::sIdentity();
    while (now - land_start < land_duration + 2.0) {
        now += dt;
        const double t = now - land_start;
        const float c = static_cast<float>(t / land_duration);
        if (c < 1.0f) {
            rig.land(c, at, anim, land_yaw);
        } else {
            at += JPH::Vec3(200.0f * static_cast<float>(dt), 0, 0);
            rig.run(now, at, anim);
            if (!ended) { world.end_knockback(idx); ended = true; }
        }
        if (send_down && !measured && t > 0.12) {
            measured = true;
            jr::KnockbackDown real;
            real.entity_index = idx; real.entity_handle = 70;
            real.duration = land_duration; real.elapsed = static_cast<float>(t);
            world.knockback_down(real, now);
        }
        shown = anim;
        world.on_client_bones(idx, 70, ent, nullptr, shown.data(), rig.nb, now);
        const bool active = world.active_ragdoll_count() == 1;
        const bool recovering = active && world.entity_ragdoll_mode(idx) == jr::RagdollMode::Recovering;
        if (recovering || (was_recovering && !active)) {
            // On top of the animation's own movement this frame nothing may jump.
            out.max_step = std::max(out.max_step, rig.jump(prev, shown) / static_cast<float>(60.0 * dt));
            out.max_kick = std::max(out.max_kick, rig.kick(before, prev, shown) / static_cast<float>(60.0 * dt));
            out.max_limb_error = std::max(out.max_limb_error, rig.limb_error(shown));
            const JPH::Quat q = rig.rot(shown, 1);
            if (!was_recovering) {
                out.recover_start = t;
                const JPH::Vec3 gap = rig.pos(prev, 1) - rig.pos(anim, 1);
                out.land_gap = std::sqrt(gap.GetX() * gap.GetX() + gap.GetY() * gap.GetY());
                first_rot = q;
                rag_pelvis_z = rig.pos(prev, 1).GetZ();
            } else {
                out.turned += 2.0f * std::acos(std::min(1.0f, std::fabs(q.Dot(last_rot))));
            }
            last_rot = q;
        }
        if (recovering) {
            out.hump = std::max(out.hump, rig.pos(shown, 1).GetZ() - std::max(rag_pelvis_z, rig.pos(anim, 1).GetZ()));
            out.min_low = std::min(out.min_low, rig.lowest(shown));
            out.max_low = std::max(out.max_low, rig.lowest(shown));
        }
        if (was_recovering && !active) {
            out.released = true;
            out.recover_end = t;
            out.release_step = rig.pose_diff(shown, anim);
        }
        was_recovering = recovering;
        world.step(static_cast<float>(dt), 1.0f);
        before = prev;
        prev = shown;
        if (out.released && now - land_start > out.recover_end + 0.2) break;
    }
    out.direct = 2.0f * std::acos(std::min(1.0f, std::fabs(first_rot.Dot(last_rot))));
    CHECK(world.active_ragdoll_count() == 0);
    world.shutdown();
    return out;
}

void report(const char* name, const KnockRun& r) {
    std::printf("%-34s recover %.2f-%.2fs gap %.1f step %.2f kick %.2f in, release %.4f, limb err %.4f, lowest %.1f..%.1f, hump %.1f, turn %.0f/%.0f deg\n",
                name, r.recover_start, r.recover_end, r.land_gap, r.max_step, r.max_kick, r.release_step, r.max_limb_error,
                r.min_low, r.max_low, r.hump, r.turned * 57.3f, r.direct * 57.3f);
}

void test_knockback_getup() {
    struct Case { const char* name; float fps, duration, yaw; } cases[] = {
        {"flying_land 3.0 s, 60 fps",            60.0f, 3.0f, 0.0f},
        {"flying_land 3.0 s, 144 fps",          144.0f, 3.0f, 0.0f},
        {"flying_land 3.0 s, 30 fps",            30.0f, 3.0f, 0.0f},
        {"flyingGut_land 2.0 s, 60 fps",         60.0f, 2.0f, 0.0f},
        {"wall_land 2.1 s, turned 150 deg",      60.0f, 2.1f, 2.6f},
        {"flying_land 2.53 s, turned -170 deg",  60.0f, 2.53f, -2.96f},
    };
    for (const auto& c : cases) {
        const KnockRun r = simulate_flight(c.fps, c.duration, c.yaw, true);
        report(c.name, r);
        CHECK(r.saw_knockback);
        CHECK(r.released);
        CHECK(r.recover_start > 0.30 * c.duration);          // the body really lies there first
        CHECK(r.recover_end <= 0.92 * c.duration + 0.05);    // all of it inside the game's get-up animation
        CHECK(r.land_gap < 24.0f);                           // it landed where the NPC is
        CHECK(r.max_step < 7.0f);                            // hands and feet never move faster than 420 in/s
        CHECK(r.max_kick < 1.5f);                            // no pop: no bone changes its speed abruptly
        CHECK(r.release_step < 0.02f);                       // hand-over: the last frame IS the animation
        CHECK(r.max_limb_error < 0.75f);                     // limbs keep their length (joint play only)
        CHECK(r.min_low > -3.0f && r.max_low < 8.0f);        // on the ground all the time: no floating, no sinking
        CHECK(r.hump < 7.0f);                                // and it never goes over a handstand
        CHECK(r.turned < 6.3f);                              // roll, turn and rise together: less than one full turn
    }
    // The game never reports the landing (no IPC, odd model): the safety net still ends it cleanly with the end event.
    const KnockRun lost = simulate_flight(60.0f, 2.0f, 0.0f, false);
    report("no landing report, end event only", lost);
    CHECK(lost.released);
    CHECK(lost.release_step < 0.02f);
    CHECK(lost.max_limb_error < 0.75f);
    CHECK(lost.min_low > -3.0f && lost.max_low < 8.0f);      // rises from the ground, does not float up folded
    CHECK(lost.hump < 7.0f);
    CHECK(lost.max_kick < 2.5f);
    CHECK(lost.max_step < 12.0f);                             // the NPC runs (3.3 in per 1/60 s) while it rises
}

// The client builds bones in several passes per frame (client.dll SetupBones): a later pass sees our own output.
void test_incremental_bone_passes() {
    Rig rig;
    const int idx = 71;
    void* ent = reinterpret_cast<void*>(0x44556677u);
    auto prepare = [&](jr::PhysicsWorld& world) {
        load_floor(world);
        std::vector<float> a;
        rig.body(JPH::Vec3::sZero(), 0.9f, 30.0f, 0.3f, a);
        CHECK(world.spawn_ragdoll_for_test(idx, ent, rig.desc, a.data(), punch(idx), 1.0, jr::RagdollMode::Knockback, jr::KnockbackKind::Knockdown));
        jr::KnockbackDown d;
        d.entity_index = idx; d.entity_handle = 70; d.duration = 2.0f; d.elapsed = 0.0f;
        world.knockback_down(d, 1.0);
        for (int f = 1; f <= 66; ++f) {
            rig.land(f / 120.0f, JPH::Vec3::sZero(), a);
            world.on_client_bones(idx, 70, ent, nullptr, a.data(), rig.nb, 1.0 + f / 60.0);
            world.step(1.0f / 60.0f, 1.0f);
        }
        CHECK(world.entity_ragdoll_mode(idx) == jr::RagdollMode::Recovering);
    };
    std::vector<float> anim;
    rig.land(67.0f / 120.0f, JPH::Vec3::sZero(), anim);
    const double now = 1.0 + 67.0 / 60.0;

    jr::PhysicsWorld one; // a single full pass: the reference
    prepare(one);
    std::vector<float> ref = anim;
    const std::uint32_t all = 0xFFFFFFFFu;
    one.on_client_bones(idx, 70, ent, nullptr, ref.data(), rig.nb, now, &all);
    CHECK(rig.pose_diff(ref, anim) > 1.0f); // really a blend
    const std::vector<float> first = ref;
    // Two more passes that build nothing new must not blend our own output again.
    const std::uint32_t none = 0;
    one.on_client_bones(idx, 70, ent, nullptr, ref.data(), rig.nb, now, &none);
    one.on_client_bones(idx, 70, ent, nullptr, ref.data(), rig.nb, now, &none);
    CHECK(rig.pose_diff(ref, first) < 1e-3f);

    jr::PhysicsWorld two; // hands and feet (7, 10, 13, 16) only in a second pass, on parents we already overwrote
    prepare(two);
    const std::uint32_t ends = (1u << 7) | (1u << 10) | (1u << 13) | (1u << 16);
    const std::uint32_t rest = ~ends;
    std::vector<float> inc = anim;
    two.on_client_bones(idx, 70, ent, nullptr, inc.data(), rig.nb, now, &rest);
    for (int b : {7, 10, 13, 16}) {
        const int p = rig.desc.bones[static_cast<std::size_t>(b)].parent;
        const jr::BoneTRS local = jr::trs_local(jr::trs_from_mat3x4(anim.data() + p * 12), jr::trs_from_mat3x4(anim.data() + b * 12));
        jr::trs_to_mat3x4(jr::trs_apply(jr::trs_from_mat3x4(inc.data() + p * 12), local), inc.data() + b * 12);
    }
    two.on_client_bones(idx, 70, ent, nullptr, inc.data(), rig.nb, now, &ends);
    CHECK(rig.pose_diff(inc, first) < 1e-2f);
    one.shutdown();
    two.shutdown();
}

void test_blend_math() {
    // Antipodal quaternions are the same rotation: the blend must not move.
    jr::BoneTRS a, b;
    a.rot = JPH::Quat::sRotation(JPH::Vec3(1, 2, 3).Normalized(), 0.7f);
    b.rot = -a.rot;
    for (float w : {0.1f, 0.5f, 0.9f}) {
        CHECK(std::fabs(jr::trs_blend(a, b, w).rot.Dot(a.rot)) > 0.99999f);
    }
    // 200 degrees one way is 160 the other: the shortest arc is taken.
    a.rot = JPH::Quat::sIdentity();
    b.rot = JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), 3.49f);
    const JPH::Quat half = jr::trs_blend(a, b, 0.5f).rot;
    CHECK(2.0f * std::acos(std::min(1.0f, std::fabs(half.GetW()))) < 1.45f);
    // Two ends that drift apart through 180 degrees while the blend runs: the bone keeps its way round, no flip.
    jr::BlendArc arc;
    JPH::Quat last = JPH::Quat::sIdentity();
    for (int i = 0; i <= 40; ++i) {
        b.rot = JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), 2.80f + 0.02f * i); // 160 .. 206 degrees
        const JPH::Quat q = jr::trs_blend(a, b, 0.5f, &arc).rot;
        if (i > 0) CHECK(2.0f * std::acos(std::min(1.0f, std::fabs(q.Dot(last)))) < 0.03f);
        last = q;
    }
    // Matrix round trip keeps scale and position exactly.
    Rig rig;
    std::vector<float> m;
    rig.run(0.3, JPH::Vec3(10, 20, 30), m, 1.15f);
    for (int i = 0; i < rig.nb; ++i) {
        float t[12];
        jr::trs_to_mat3x4(jr::trs_from_mat3x4(m.data() + i * 12), t);
        for (int k = 0; k < 12; ++k) CHECK(std::fabs(t[k] - m[static_cast<std::size_t>(i * 12 + k)]) < 1e-3f);
    }
}

void test_recovery_interruptions() {
    Rig rig;
    void* ent = reinterpret_cast<void*>(0x55667788u);
    const int idx = 72;
    std::vector<float> anim, shown, prev;
    double now = 1.0;
    float last_jump = 0.0f; // how far the fastest bone moved in the frame before the interruption
    auto to_recovering = [&](jr::PhysicsWorld& world) {
        load_floor(world);
        now = 1.0;
        rig.run(0.0, JPH::Vec3::sZero(), anim);
        CHECK(world.spawn_ragdoll_for_test(idx, ent, rig.desc, anim.data(), punch(idx), now, jr::RagdollMode::Knockback, jr::KnockbackKind::Knockdown));
        jr::KnockbackDown d;
        d.entity_index = idx; d.entity_handle = 70; d.duration = 2.0f; d.elapsed = 0.0f;
        world.knockback_down(d, now);
        for (int f = 1; f <= 68; ++f) {
            now += 1.0 / 60.0;
            rig.land(f / 120.0f, JPH::Vec3::sZero(), anim);
            shown = anim;
            world.on_client_bones(idx, 70, ent, nullptr, shown.data(), rig.nb, now);
            if (f > 1) last_jump = rig.jump(prev, shown);
            prev = shown;
            world.step(1.0f / 60.0f, 1.0f);
        }
        CHECK(world.entity_ragdoll_mode(idx) == jr::RagdollMode::Recovering);
    };
    auto frame = [&](jr::PhysicsWorld& world, float c) {
        now += 1.0 / 60.0;
        rig.land(c, JPH::Vec3::sZero(), anim);
        shown = anim;
        world.on_client_bones(idx, 70, ent, nullptr, shown.data(), rig.nb, now);
        const float j = rig.jump(prev, shown);
        prev = shown;
        world.step(1.0f / 60.0f, 1.0f);
        return j;
    };
    { // A hit while getting up leaves the get-up running (the reaction is only laid over it).
        jr::PhysicsWorld world;
        to_recovering(world);
        world.trigger_hit_flinch(punch(idx));
        CHECK(world.entity_ragdoll_mode(idx) == jr::RagdollMode::Recovering);
        CHECK(frame(world, 69 / 120.0f) < last_jump + 1.0f); // no snap: nothing speeds up
        world.shutdown();
    }
    { // Killed while getting up: the corpse starts from the shown pose.
        jr::PhysicsWorld world;
        to_recovering(world);
        jr::KillEvent k = punch(idx);
        k.force[0] = 0.0f;
        world.queue_ragdoll(k);
        CHECK(world.entity_ragdoll_mode(idx) == jr::RagdollMode::Dead);
        CHECK(frame(world, 69 / 120.0f) < last_jump + 1.0f); // no snap: nothing speeds up
        for (int f = 0; f < 60; ++f) CHECK(frame(world, 0.6f) < 8.0f);
        CHECK(world.active_ragdoll_count() == 1);
        CHECK(world.entity_ragdoll_mode(idx) == jr::RagdollMode::Dead);
        CHECK(rig.limb_error(shown) < 0.75f);
        world.shutdown();
    }
    { // Knocked down again while getting up.
        jr::PhysicsWorld world;
        to_recovering(world);
        jr::KillEvent k = punch(idx);
        k.force[0] = 0.0f;
        world.start_knockback(k, jr::KnockbackKind::Flight);
        CHECK(world.entity_ragdoll_mode(idx) == jr::RagdollMode::Knockback);
        CHECK(frame(world, 69 / 120.0f) < last_jump + 1.0f); // no snap: nothing speeds up
        CHECK(world.active_ragdoll_count() == 1);
        world.shutdown();
    }
    { // Not drawn any more: the ragdoll is dropped, and a later callback shows the animation as it is.
        jr::PhysicsWorld world;
        to_recovering(world);
        for (int f = 0; f < 40; ++f) world.step(1.0f / 60.0f, 1.0f);
        CHECK(world.active_ragdoll_count() == 0);
        now += 1.0;
        rig.run(now, JPH::Vec3(500, 0, 0), anim);
        shown = anim;
        world.on_client_bones(idx, 70, ent, nullptr, shown.data(), rig.nb, now);
        CHECK(rig.pose_diff(shown, anim) == 0.0f);
        world.shutdown();
    }
    { // A pending knockback of an NPC nobody sees must not start late.
        jr::PhysicsWorld world;
        load_floor(world);
        world.start_knockback(punch(idx));
        for (int f = 0; f < 60; ++f) world.step(1.0f / 60.0f, 1.0f);
        rig.run(now, JPH::Vec3::sZero(), anim);
        shown = anim;
        world.on_client_bones(idx, 70, ent, nullptr, shown.data(), rig.nb, now);
        CHECK(world.active_ragdoll_count() == 0);
        world.shutdown();
    }
}

void test_scaled_and_flinch() { // (the living-character reactions: test_v081)
    Rig rig;
    void* ent = reinterpret_cast<void*>(0x66778899u);
    const int idx = 73;
    { // A scaled model keeps its size as a corpse.
        jr::PhysicsWorld world;
        load_floor(world);
        std::vector<float> a;
        rig.run(0.0, JPH::Vec3::sZero(), a, 1.2f);
        CHECK(world.spawn_ragdoll_for_test(idx, ent, rig.desc, a.data(), punch(idx), 1.0));
        for (int f = 1; f <= 90; ++f) {
            rig.run(0.0, JPH::Vec3::sZero(), a, 1.2f);
            world.on_client_bones(idx, 70, ent, nullptr, a.data(), rig.nb, 1.0 + f / 60.0);
            world.step(1.0f / 60.0f, 1.0f);
        }
        CHECK(world.entity_ragdoll_mode(idx) == jr::RagdollMode::Dead);
        CHECK(std::fabs(jr::trs_from_mat3x4(a.data() + 7 * 12).scale.GetX() - 1.2f) < 1e-3f);
        CHECK(std::fabs(jr::trs_from_mat3x4(a.data() + 4 * 12).scale.GetZ() - 1.2f) < 1e-3f);
        CHECK(rig.limb_error(a, 1.2f) < 0.9f);
        world.shutdown();
    }
}

// ---- v0.6.0: interactive corpses and impact sounds ----

// A dead body lying on its back on the floor, left until Jolt puts it to sleep.
bool settle_corpse(jr::PhysicsWorld& world, const Rig& rig, int idx, const JPH::Vec3& at) {
    std::vector<float> a;
    rig.body(at, 1.5708f, 10.0f, 0.0f, a);
    jr::KillEvent ev;
    ev.entity_index = idx;
    if (!world.spawn_ragdoll_for_test(idx, reinterpret_cast<void*>(static_cast<std::uintptr_t>(0x1000u + idx)), rig.desc, a.data(), ev, 1.0)) return false;
    jr::RagdollProbe p;
    for (int f = 0; f < 600; ++f) {
        world.step(1.0f / 60.0f, 1.0f);
        if (f > 30 && world.probe_ragdoll(idx, p) && !p.awake) return true;
    }
    return false;
}

float dist2d(const float a[3], const float b[3]) {
    return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]));
}

struct NudgeRun {
    bool woke = false;
    float max_speed = 0.0f;  // fastest part while the player passes, m/s
    float min_z = 1e30f;     // lowest point of the body, inches
    float max_z = -1e30f;    // highest center
    float moved = 0.0f;      // horizontal distance the center moved, inches
    bool finite = true;
};

// The player walks along +x through a sleeping corpse at `speed` inches per second.
NudgeRun walk_through(jr::PhysicsWorld& world, int idx, float speed, float y = 0.0f) {
    NudgeRun out;
    jr::RagdollProbe p0, p;
    world.probe_ragdoll(idx, p0);
    jr::PlayerProxy pl;
    pl.valid = true;
    pl.height = 72.0f;
    const float x0 = p0.center[0] - 90.0f;
    const float x1 = p0.center[0] + 120.0f;
    const int frames = static_cast<int>((x1 - x0) / speed * 60.0f) + 1;
    for (int f = 0; f <= frames + 180; ++f) {
        pl.origin[0] = std::min(x1, x0 + speed * static_cast<float>(f) / 60.0f);
        pl.origin[1] = y;
        pl.origin[2] = 0.0f;
        world.set_player(pl);
        world.step(1.0f / 60.0f, 1.0f);
        if (!world.probe_ragdoll(idx, p)) { out.finite = false; break; }
        out.woke = out.woke || p.awake;
        out.max_speed = std::max(out.max_speed, p.max_speed);
        out.min_z = std::min(out.min_z, p.min_z);
        out.max_z = std::max(out.max_z, p.center[2]);
        out.finite = out.finite && std::isfinite(p.center[0]) && std::isfinite(p.center[2]) && std::isfinite(p.max_speed);
    }
    out.moved = dist2d(p.center, p0.center);
    return out;
}

void test_player_nudge() {
    Rig rig;
    { // Walking into a corpse wakes it and shoves it aside: smoothly, never through the floor, never far.
        jr::PhysicsWorld world;
        load_floor(world);
        CHECK(settle_corpse(world, rig, 80, JPH::Vec3::sZero()));
        jr::RagdollProbe p;
        CHECK(world.probe_ragdoll(80, p) && !p.awake);
        CHECK(world.player_can_push(80));
        const NudgeRun r = walk_through(world, 80, 120.0f);
        std::printf("nudge walk 120 in/s: woke %d, max part speed %.2f m/s, lowest %.1f in, moved %.1f in\n",
                    r.woke ? 1 : 0, r.max_speed, r.min_z, r.moved);
        CHECK(r.finite);
        CHECK(r.woke);
        CHECK(world.player_body_present());
        CHECK(r.moved > 2.0f);          // it really was pushed
        CHECK(r.moved < 75.0f);         // ... and not bulldozed across the room (one short shove, then waded through)
        CHECK(r.max_speed < 6.0f);      // a walking push, not a kick into orbit
        CHECK(r.min_z > -2.0f);         // never pressed through the floor
        CHECK(r.max_z < 30.0f);         // never thrown up
        // It goes back to sleep once the player has left.
        jr::PlayerProxy far;
        far.valid = true;
        far.origin[0] = 2000.0f;
        world.set_player(far);
        bool slept = false;
        for (int f = 0; f < 600 && !slept; ++f) {
            world.step(1.0f / 60.0f, 1.0f);
            slept = world.probe_ragdoll(80, p) && !p.awake;
        }
        CHECK(slept);
        // Clearing ragdolls and invalidating the player proxy removes the player body cleanly.
        world.clear_dynamic();
        jr::PlayerProxy invalid;
        world.set_player(invalid);
        world.step(1.0f / 60.0f, 1.0f);
        CHECK(!world.player_body_present());
        world.shutdown();
    }
    { // Celerity: a player at 600 in/s (15 m/s) still only pushes at the capped speed.
        jr::PhysicsWorld world;
        load_floor(world);
        CHECK(settle_corpse(world, rig, 81, JPH::Vec3::sZero()));
        const NudgeRun r = walk_through(world, 81, 600.0f);
        std::printf("nudge sprint 600 in/s: woke %d, max part speed %.2f m/s, lowest %.1f in, moved %.1f in\n",
                    r.woke ? 1 : 0, r.max_speed, r.min_z, r.moved);
        CHECK(r.finite);
        CHECK(r.max_speed < 6.0f);
        CHECK(r.min_z > -2.0f);
        CHECK(r.max_z < 30.0f);
        world.shutdown();
    }
    { // Switched off: the player's body is never created and the corpse sleeps on.
        jr::PhysicsWorld world;
        load_floor(world);
        jr::PhysicsTuning t = world.tuning();
        t.corpse.player_nudge = false;
        world.apply_tuning(t);
        CHECK(settle_corpse(world, rig, 82, JPH::Vec3::sZero()));
        CHECK(!world.player_can_push(82));
        const NudgeRun r = walk_through(world, 82, 120.0f);
        CHECK(!r.woke);
        CHECK(r.moved < 0.5f);
        CHECK(!world.player_body_present());
        world.shutdown();
    }
    { // Only corpses: a live NPC that flinches or flies is the game's (lying knockdowns only when asked for).
        jr::PhysicsWorld world;
        load_floor(world);
        std::vector<float> a;
        rig.run(0.0, JPH::Vec3(200, 0, 0), a);
        CHECK(world.spawn_ragdoll_for_test(84, nullptr, rig.desc, a.data(), punch(84), 1.0, jr::RagdollMode::Knockback));
        rig.run(0.0, JPH::Vec3(400, 0, 0), a);
        CHECK(world.spawn_ragdoll_for_test(85, nullptr, rig.desc, a.data(), punch(85), 1.0, jr::RagdollMode::Dead));
        CHECK(!world.player_can_push(84));
        CHECK(world.player_can_push(85));
        jr::KnockbackDown d;
        d.entity_index = 84; d.duration = 2.0f;
        world.knockback_down(d, 1.0);
        CHECK(!world.player_can_push(84));         // lying, but knockdowns are off by default
        jr::PhysicsTuning t = world.tuning();
        t.corpse.nudge_knockdowns = true;
        world.apply_tuning(t);
        CHECK(world.player_can_push(84));          // now it may be shoved while it lies
        world.shutdown();
    }
}

void test_corpse_shots() {
    Rig rig;
    { // A bullet hits the limb it is aimed at and pushes at the hit point.
        jr::PhysicsWorld world;
        load_floor(world);
        CHECK(settle_corpse(world, rig, 90, JPH::Vec3::sZero()));
        jr::RagdollProbe p0;
        CHECK(world.probe_ragdoll(90, p0));
        // The part farthest from the center: an end of the body (head, hand or foot).
        int far_part = 0;
        float best = -1.0f;
        float pos[3];
        for (int pi = 0; pi < p0.parts; ++pi) {
            CHECK(world.ragdoll_part_position(90, pi, pos));
            const float d = dist2d(pos, p0.center);
            if (d > best) { best = d; far_part = pi; }
        }
        float target[3];
        world.ragdoll_part_position(90, far_part, target);
        const float origin[3] = {target[0] - 60.0f, target[1] - 10.0f, target[2] + 50.0f};
        const float dir[3] = {target[0] - origin[0], target[1] - origin[1], target[2] - origin[2]};
        jr::CorpseHit hit;
        CHECK(world.hit_corpse_ray(origin, dir, 4096.0f, 25.0f, &hit));
        CHECK(hit.entity_index == 90);
        CHECK(hit.part == far_part);
        float hp[3];
        world.ragdoll_part_position(90, hit.part, hp);
        const float off = std::sqrt((hit.pos[0] - hp[0]) * (hit.pos[0] - hp[0]) + (hit.pos[1] - hp[1]) * (hit.pos[1] - hp[1]) +
                                    (hit.pos[2] - hp[2]) * (hit.pos[2] - hp[2]));
        CHECK(off < 12.0f);                    // the hit point lies on that limb
        // The struck limb moves more than the rest of the body in the next moments.
        std::vector<std::array<float, 3>> before(static_cast<std::size_t>(p0.parts));
        for (int pi = 0; pi < p0.parts; ++pi) world.ragdoll_part_position(90, pi, before[static_cast<std::size_t>(pi)].data());
        for (int f = 0; f < 6; ++f) world.step(1.0f / 60.0f, 1.0f);
        float moved_hit = 0.0f, moved_min = 1e30f;
        for (int pi = 0; pi < p0.parts; ++pi) {
            float now[3];
            world.ragdoll_part_position(90, pi, now);
            const float* b = before[static_cast<std::size_t>(pi)].data();
            const float m = std::sqrt((now[0] - b[0]) * (now[0] - b[0]) + (now[1] - b[1]) * (now[1] - b[1]) + (now[2] - b[2]) * (now[2] - b[2]));
            if (pi == hit.part) moved_hit = m; else moved_min = std::min(moved_min, m);
        }
        jr::RagdollProbe p1;
        CHECK(world.probe_ragdoll(90, p1));
        std::printf("corpse shot: part %d hit %.1f in from its center, moved %.2f in (least other part %.2f), max speed %.2f m/s\n",
                    hit.part, off, moved_hit, moved_min, p1.max_speed);
        CHECK(p1.awake);
        CHECK(moved_hit > 0.3f);
        CHECK(moved_hit > moved_min);
        CHECK(p1.max_speed <= world.tuning().corpse.max_speed + 0.5f);
        // A shot over the body hits nothing.
        jr::PhysicsWorld quiet;
        load_floor(quiet);
        CHECK(settle_corpse(quiet, rig, 91, JPH::Vec3::sZero()));
        const float high[3] = {-200.0f, 0.0f, 80.0f};
        const float along[3] = {1.0f, 0.0f, 0.0f};
        CHECK(!quiet.hit_corpse_ray(high, along, 4096.0f, 25.0f));
        jr::RagdollProbe pq;
        CHECK(quiet.probe_ragdoll(91, pq) && !pq.awake);
        // A door between the gun and the body shields it.
        jr::KinematicPropDesc wall;
        wall.entity_index = 300;
        wall.origin[0] = -60.0f; wall.origin[2] = 32.0f;
        wall.mins[0] = -2.0f; wall.mins[1] = -64.0f; wall.mins[2] = -32.0f;
        wall.maxs[0] = 2.0f; wall.maxs[1] = 64.0f; wall.maxs[2] = 32.0f;
        quiet.sync_kinematic_props({wall}, 1.0f / 60.0f);
        const float low[3] = {-200.0f, 0.0f, pq.center[2]};
        CHECK(!quiet.hit_corpse_ray(low, along, 4096.0f, 25.0f));
        quiet.clear_kinematic_props();
        CHECK(quiet.hit_corpse_ray(low, along, 4096.0f, 25.0f)); // and without it the same shot does hit
        quiet.shutdown();
        world.shutdown();
    }
    { // Shotgun pellets, melee reach, the switch.
        jr::PhysicsWorld world;
        load_floor(world);
        CHECK(settle_corpse(world, rig, 92, JPH::Vec3::sZero()));
        jr::RagdollProbe p;
        world.probe_ragdoll(92, p);
        jr::CorpseAttack shot;
        shot.origin[0] = p.center[0] - 70.0f; shot.origin[1] = p.center[1]; shot.origin[2] = p.center[2] + 40.0f;
        shot.dir[0] = 70.0f; shot.dir[1] = 0.0f; shot.dir[2] = -40.0f;
        shot.kind = jr::HitKind::Shotgun;
        std::vector<jr::CorpseHit> hits;
        const int pellets = world.corpse_attack(shot, &hits);
        std::printf("shotgun at 80 in: %d of 8 pellets hit\n", pellets);
        CHECK(pellets >= 3 && pellets <= 8);
        CHECK(static_cast<int>(hits.size()) == pellets);
        for (int f = 0; f < 30; ++f) world.step(1.0f / 60.0f, 1.0f);
        jr::RagdollProbe after;
        world.probe_ragdoll(92, after);
        CHECK(after.center[0] > p.center[0]); // pushed away from the shooter

        jr::CorpseAttack swing;
        swing.kind = jr::HitKind::Potence;
        swing.mult = 1.9f;
        swing.origin[0] = after.center[0] - 300.0f; swing.origin[1] = after.center[1]; swing.origin[2] = 64.0f; // the camera, far behind
        swing.melee_origin[0] = after.center[0] - 40.0f; swing.melee_origin[1] = after.center[1]; swing.melee_origin[2] = 40.0f;
        swing.has_melee_origin = true;
        swing.dir[0] = 40.0f; swing.dir[1] = 0.0f; swing.dir[2] = after.center[2] - 40.0f;
        CHECK(world.corpse_attack(swing) == 1);   // within reach of the eyes: one strike
        swing.melee_origin[0] = after.center[0] - 200.0f;
        swing.dir[2] = after.center[2] - 40.0f;
        CHECK(world.corpse_attack(swing) == 0);   // out of reach
        jr::PhysicsTuning t = world.tuning();
        t.corpse.shoot_corpses = false;
        world.apply_tuning(t);
        CHECK(world.corpse_attack(shot) == 0);
        // Only corpses: a ray into a flinching NPC never pushes it.
        std::vector<float> a;
        rig.run(0.0, JPH::Vec3(0, 300, 0), a);
        t.corpse.shoot_corpses = true;
        world.apply_tuning(t);
        CHECK(world.spawn_ragdoll_for_test(93, nullptr, rig.desc, a.data(), punch(93), 1.0, jr::RagdollMode::Knockback));
        const float o2[3] = {-100.0f, 300.0f, 50.0f};
        const float d2[3] = {1.0f, 0.0f, 0.0f};
        CHECK(!world.hit_corpse_ray(o2, d2, 4096.0f, 25.0f));
        world.shutdown();
    }
}

void test_corpse_blast() {
    Rig rig;
    jr::PhysicsWorld world;
    load_floor(world);
    CHECK(settle_corpse(world, rig, 100, JPH::Vec3::sZero()));
    CHECK(settle_corpse(world, rig, 101, JPH::Vec3(500, 0, 0)));
    jr::RagdollProbe n0, f0;
    world.probe_ragdoll(100, n0);
    world.probe_ragdoll(101, f0);
    CHECK(!n0.awake && !f0.awake);
    const float center[3] = {n0.center[0] + 70.0f, n0.center[1], 0.0f};
    {
        jr::PhysicsTuning off = world.tuning();
        off.corpse.shoot_corpses = false;
        world.apply_tuning(off);
        CHECK(world.blast_corpses(center, 1.0f) == 0);
        off.corpse.shoot_corpses = true;
        world.apply_tuning(off);
    }
    CHECK(world.blast_corpses(center, 1.0f) == 1);
    float peak = 0.0f;
    jr::RagdollProbe n1, f1;
    for (int f = 0; f < 90; ++f) {
        world.step(1.0f / 60.0f, 1.0f);
        world.probe_ragdoll(100, n1);
        peak = std::max(peak, n1.max_speed);
    }
    world.probe_ragdoll(101, f1);
    std::printf("blast: near corpse moved %.1f in (peak %.2f m/s), far corpse awake %d\n", n0.center[0] - n1.center[0], peak, f1.awake ? 1 : 0);
    CHECK(n1.center[0] < n0.center[0] - 4.0f);  // thrown away from the explosion
    CHECK(peak <= world.tuning().corpse.max_speed + 0.5f);
    CHECK(n1.min_z > -2.0f);
    CHECK(!f1.awake);                            // out of range: untouched
    CHECK(dist2d(f1.center, f0.center) < 0.5f);
    // A wall between the explosion and the body shields it.
    jr::PhysicsWorld walled;
    std::string err;
    CHECK(walled.init(err));
    const jr::BrushPlane slab[6] = {
        { 1, 0, 0, 3000.0f}, {-1, 0, 0, 3000.0f}, {0, 1, 0, 3000.0f}, {0, -1, 0, 3000.0f}, {0, 0, 1, 0.0f}, {0, 0, -1, 32.0f},
    };
    const jr::BrushPlane wall[6] = { // x 36..44, 0..120 high
        { 1, 0, 0, 44.0f}, {-1, 0, 0, -36.0f}, {0, 1, 0, 300.0f}, {0, -1, 0, 300.0f}, {0, 0, 1, 120.0f}, {0, 0, -1, 0.0f},
    };
    JPH::TriangleList tris;
    jr::clip_brush_to_triangles(slab, 6, tris);
    jr::clip_brush_to_triangles(wall, 6, tris);
    CHECK(walled.load_world_from_triangles(tris));
    CHECK(settle_corpse(walled, rig, 102, JPH::Vec3::sZero()));
    jr::RagdollProbe w0;
    walled.probe_ragdoll(102, w0);
    const float behind[3] = {80.0f, w0.center[1], 0.0f};
    CHECK(walled.blast_corpses(behind, 1.0f) == 0);
    walled.shutdown();
    world.shutdown();
}

struct SoundLog {
    std::vector<jr::ImpactSound> all;
    int max_per_frame = 0;
};

void run_and_collect(jr::PhysicsWorld& world, int frames, SoundLog& log) {
    std::vector<jr::ImpactSound> s;
    for (int f = 0; f < frames; ++f) {
        world.step(1.0f / 60.0f, 1.0f);
        world.take_impact_sounds(s);
        log.max_per_frame = std::max(log.max_per_frame, static_cast<int>(s.size()));
        log.all.insert(log.all.end(), s.begin(), s.end());
    }
}

void test_impact_sounds() {
    Rig rig;
    std::vector<float> a;
    { // Two bodies dropped from 40 inches: thuds, gated by speed and both cooldowns; silence once they rest.
        jr::PhysicsWorld world;
        load_floor(world);
        const jr::ImpactSoundTuning it = world.tuning().impact;
        rig.body(JPH::Vec3(0, 0, 40), 0.3f, 38.0f, 0.2f, a);
        jr::KillEvent ev;
        CHECK(world.spawn_ragdoll_for_test(110, nullptr, rig.desc, a.data(), ev, 1.0));
        rig.body(JPH::Vec3(0, 120, 60), 0.0f, 38.0f, 0.0f, a);
        CHECK(world.spawn_ragdoll_for_test(111, nullptr, rig.desc, a.data(), ev, 1.0));
        SoundLog log;
        run_and_collect(world, 240, log);
        int hard = 0;
        bool gaps_ok = true, values_ok = true;
        for (std::size_t i = 0; i < log.all.size(); ++i) {
            const jr::ImpactSound& s = log.all[i];
            hard += s.hard ? 1 : 0;
            values_ok = values_ok && s.speed >= it.min_speed && s.volume > 0.0f && s.volume <= it.volume + 1e-4f &&
                        s.pitch >= 92 && s.pitch <= 108 && (s.entity_index == 110 || s.entity_index == 111) &&
                        std::isfinite(s.pos[0]) && s.pos[2] > -8.0f && s.pos[2] < 120.0f && s.hard == (s.speed >= it.hard_speed);
            for (std::size_t j = 0; j < i; ++j) {
                const double gap = s.time - log.all[j].time;
                if (gap < it.global_cooldown - 1e-6) gaps_ok = false;
                if (log.all[j].entity_index == s.entity_index && gap < it.cooldown - 1e-6) gaps_ok = false;
            }
        }
        std::printf("impact sounds on a 40 in drop: %u sounds (%d hard), at most %d per frame\n",
                    static_cast<unsigned>(log.all.size()), hard, log.max_per_frame);
        CHECK(log.all.size() >= 2);                   // both bodies are heard
        CHECK(log.all.size() <= 24);                  // tumbling limbs do not spam
        CHECK(log.max_per_frame <= it.max_per_frame);
        CHECK(gaps_ok);
        CHECK(values_ok);
        bool both = false;
        for (const auto& s : log.all) both = both || s.entity_index == 111;
        CHECK(both);
        SoundLog rest;
        run_and_collect(world, 240, rest);
        CHECK(rest.all.empty());                      // lying still: silence
        world.shutdown();
    }
    { // Too slow: with min_speed above the impact speed nothing is heard; switched off, nothing either.
        for (int pass = 0; pass < 2; ++pass) {
            jr::PhysicsWorld world;
            load_floor(world);
            jr::PhysicsTuning t = world.tuning();
            if (pass == 0) t.impact.min_speed = 15.0f; else t.impact.enabled = false;
            world.apply_tuning(t);
            rig.body(JPH::Vec3(0, 0, 40), 0.3f, 38.0f, 0.2f, a);
            jr::KillEvent ev;
            CHECK(world.spawn_ragdoll_for_test(112, nullptr, rig.desc, a.data(), ev, 1.0));
            SoundLog log;
            run_and_collect(world, 240, log);
            CHECK(log.all.empty());
            world.shutdown();
        }
    }
    { // A slow settle: a body laid down 1 inch above the floor makes no sound.
        jr::PhysicsWorld world;
        load_floor(world);
        rig.body(JPH::Vec3::sZero(), 1.5708f, 7.0f, 0.0f, a);
        jr::KillEvent ev;
        CHECK(world.spawn_ragdoll_for_test(113, nullptr, rig.desc, a.data(), ev, 1.0));
        SoundLog log;
        run_and_collect(world, 240, log);
        std::printf("impact sounds when laid down gently: %u\n", static_cast<unsigned>(log.all.size()));
        for (const auto& s : log.all) std::printf("  gentle: t %.3f speed %.2f z %.1f\n", s.time, s.speed, s.pos[2]);
        CHECK(log.all.empty());
        world.shutdown();
    }
}

void test_corpse_config() {
    jr::PhysicsWorld world;
    std::string err;
    CHECK(world.init(err));
    jr::PhysicsTuning t;
    t.corpse.player_nudge_max_speed = 100.0f;
    t.corpse.player_radius = std::nanf("");
    t.corpse.bullet_impulse = -5.0f;
    t.corpse.blast_radius = 1.0f;
    t.corpse.max_speed = 1000.0f;
    t.impact.min_speed = 5.0f;
    t.impact.hard_speed = 1.0f;   // below min_speed
    t.impact.volume = 3.0f;
    t.impact.cooldown = -1.0f;
    t.impact.max_per_frame = 99;
    world.apply_tuning(t);
    const jr::PhysicsTuning& c = world.tuning();
    CHECK(c.corpse.player_nudge_max_speed == 8.0f);
    CHECK(c.corpse.player_radius == jr::CorpseTuning{}.player_radius);
    CHECK(c.corpse.bullet_impulse == 0.0f);
    CHECK(c.corpse.blast_radius == 32.0f);
    CHECK(c.corpse.max_speed == 30.0f);
    CHECK(c.impact.hard_speed >= c.impact.min_speed);
    CHECK(c.impact.volume == 1.0f);
    CHECK(c.impact.cooldown == 0.0f);
    CHECK(c.impact.max_per_frame == 8);
    world.shutdown();

    std::vector<std::string> files;
    jr::parse_sound_list(" sound\\surfaces\\flesh\\impact1.wav , ,surfaces/flesh/impact2.wav;../evil.wav", files);
    CHECK(files.size() == 2);
    CHECK(files.size() == 2 && files[0] == "surfaces/flesh/impact1.wav" && files[1] == "surfaces/flesh/impact2.wav");
    jr::parse_sound_list("", files);
    CHECK(files.empty());
    CHECK(jr::classify_corpse_weapon("item_w_ithaca_m_37") == 1);
    CHECK(jr::classify_corpse_weapon("item_w_glock_17c") == 0);
    CHECK(jr::classify_corpse_weapon("item_w_flamethrower") == 2);
}

} // namespace

bool file_exists(const char* path) {
    std::FILE* f = nullptr;
    if (fopen_s(&f, path, "rb") != 0 || !f) return false;
    std::fclose(f);
    return true;
}

std::string g_game_dir;
std::string g_hub_bsp;

void test_real_bsp_if_present() {
    if (g_game_dir.empty()) {
        std::printf("real bsp test: skipped (pass --game <vtmb-dir> or set VTMB_GAME_DIR)\n");
        return;
    }
    const std::string path = g_game_dir + "\\Unofficial_Patch\\maps\\sm_hub_1.bsp";
    if (file_exists(path.c_str())) {
        JPH::TriangleList tris;
        std::string summary;
        CHECK(jr::extract_world_triangles_from_bsp_file(path.c_str(), tris, summary));
        std::printf("real bsp test: %s\n", summary.c_str());
        CHECK(tris.size() > 10000);
    }
    const std::string disp_path = g_game_dir + "\\Unofficial_Patch\\maps\\hw_cemetery_1.bsp";
    if (file_exists(disp_path.c_str())) {
        JPH::TriangleList tris_nodisp, tris_disp;
        std::string sum_nodisp, sum_disp;
        CHECK(jr::extract_world_triangles_from_bsp_file(disp_path.c_str(), tris_nodisp, sum_nodisp, false));
        CHECK(jr::extract_world_triangles_from_bsp_file(disp_path.c_str(), tris_disp, sum_disp, true));
        std::printf("real disp bsp test: %s\n", sum_disp.c_str());
        CHECK(tris_disp.size() > tris_nodisp.size() + 5000); // 284 displacements add ~9088 terrain triangles
    }
}

// ======================================================================================================================
// v0.7.0
// ======================================================================================================================
namespace v070 {

const char* kGame = "";
const char* kHub = "";

struct PassStats {
    float max_speed = 0.0f;
    float min_z = 1e30f;
    float max_z = -1e30f;
    bool finite = true;
};

// The player (feet at z 0, `height` tall) walks from a to b in a straight line at `speed` in/s; the corpse is probed.
PassStats walk_line(jr::PhysicsWorld& world, int idx, float ax, float ay, float bx, float by, float speed, float height) {
    PassStats s;
    jr::PlayerProxy pl;
    pl.valid = true;
    pl.height = height;
    const float len = std::sqrt((bx - ax) * (bx - ax) + (by - ay) * (by - ay));
    const int frames = std::max(1, static_cast<int>(len / speed * 60.0f));
    jr::RagdollProbe p;
    for (int f = 0; f <= frames; ++f) {
        const float t = static_cast<float>(f) / static_cast<float>(frames);
        pl.origin[0] = ax + (bx - ax) * t;
        pl.origin[1] = ay + (by - ay) * t;
        pl.origin[2] = 0.0f;
        world.set_player(pl);
        world.step(1.0f / 60.0f, 1.0f);
        if (!world.probe_ragdoll(idx, p)) { s.finite = false; break; }
        s.max_speed = std::max(s.max_speed, p.max_speed);
        s.min_z = std::min(s.min_z, p.min_z);
        s.max_z = std::max(s.max_z, p.center[2]);
        s.finite = s.finite && std::isfinite(p.center[0]) && std::isfinite(p.max_speed);
    }
    return s;
}

// Bug 1: walking and crouching over a body moves its limbs every time, never through the floor, never bulldozed far.
void test_player_nudge_every_time() {
    Rig rig;
    { // Crouched (36 in), slow (40 in/s), back and forth across the trunk five times without ever stepping far away.
        jr::PhysicsWorld world;
        load_floor(world);
        CHECK(settle_corpse(world, rig, 120, JPH::Vec3::sZero()));
        jr::RagdollProbe p0;
        world.probe_ragdoll(120, p0);
        int moved_passes = 0;
        float lowest = 1e30f, highest = -1e30f;
        bool finite = true;
        for (int pass = 0; pass < 5; ++pass) { // each pass starts 60 in clear of where the body lies now
            jr::RagdollProbe pn;
            world.probe_ragdoll(120, pn);
            const float x = pn.center[0] + (pass % 2 ? 6.0f : -6.0f);
            const float y0 = (pass % 2) ? 60.0f : -60.0f;
            const PassStats s = walk_line(world, 120, x, pn.center[1] + y0, x, pn.center[1] - y0, 40.0f, 36.0f);
            std::printf("crouch pass %d: max part speed %.2f m/s, lowest %.1f in\n", pass, s.max_speed, s.min_z);
            if (s.max_speed > 0.2f) ++moved_passes;
            lowest = std::min(lowest, s.min_z);
            highest = std::max(highest, s.max_z);
            finite = finite && s.finite;
        }
        CHECK(finite);
        CHECK(moved_passes == 5);  // v0.6.0: only the first ~0.35 s of the first pass moved anything
        CHECK(lowest > -2.0f);     // never pressed through the floor
        CHECK(highest < 30.0f);    // never thrown up
        world.shutdown();
    }
    { // Standing on the body: shuffling in place for 6 s keeps nudging the limbs (no lockout while overlapping).
        jr::PhysicsWorld world;
        load_floor(world);
        CHECK(settle_corpse(world, rig, 121, JPH::Vec3::sZero()));
        jr::RagdollProbe p0;
        world.probe_ragdoll(121, p0);
        float late_speed = 0.0f, lowest = 1e30f;
        for (int k = 0; k < 12; ++k) { // 12 half-second shuffles of 14 inches across the legs
            const float y = (k % 2) ? 7.0f : -7.0f;
            const PassStats s = walk_line(world, 121, p0.center[0] + 14.0f, -y, p0.center[0] + 14.0f, y, 28.0f, 72.0f);
            if (k >= 8) late_speed = std::max(late_speed, s.max_speed);
            lowest = std::min(lowest, s.min_z);
        }
        std::printf("standing on a body: limbs still moving after 4 s: %.2f m/s, lowest %.1f in\n", late_speed, lowest);
        CHECK(late_speed > 0.1f);
        CHECK(lowest > -2.0f);
        world.shutdown();
    }
    { // Running straight into the trunk across the room: shoved at most about player_push_distance, then waded through.
        jr::PhysicsWorld world;
        load_floor(world);
        CHECK(settle_corpse(world, rig, 122, JPH::Vec3::sZero()));
        jr::RagdollProbe p0, p1;
        world.probe_ragdoll(122, p0);
        const PassStats s = walk_line(world, 122, p0.center[0], -80.0f, p0.center[0], 420.0f, 120.0f, 72.0f);
        for (int f = 0; f < 60; ++f) world.step(1.0f / 60.0f, 1.0f);
        world.probe_ragdoll(122, p1);
        const float moved = dist2d(p1.center, p0.center);
        std::printf("bulldoze 500 in at 120 in/s: body moved %.1f in (allowance %.0f), max %.2f m/s\n", moved,
                    world.tuning().corpse.player_push_distance, s.max_speed);
        CHECK(s.finite);
        CHECK(moved > 8.0f);                                                  // it was really pushed
        CHECK(moved < world.tuning().corpse.player_push_distance + 30.0f);    // not across the room
        CHECK(s.min_z > -2.0f);
        world.shutdown();
    }
    { // Running (220 in/s) straight over a lying corpse from all 8 compass angles moves it every single time, never through the floor.
        int moved_angles = 0;
        float lowest = 1e30f;
        for (int a = 0; a < 8; ++a) {
            jr::PhysicsWorld world;
            load_floor(world);
            CHECK(settle_corpse(world, rig, 123, JPH::Vec3::sZero()));
            jr::RagdollProbe p0, p1;
            world.probe_ragdoll(123, p0);
            const float th = static_cast<float>(a) * (3.14159265f / 4.0f);
            const float dx = std::cos(th), dy = std::sin(th);
            const PassStats s = walk_line(world, 123, p0.center[0] - dx * 65.0f, p0.center[1] - dy * 65.0f,
                                          p0.center[0] + dx * 65.0f, p0.center[1] + dy * 65.0f, 220.0f, 72.0f);
            for (int f = 0; f < 20; ++f) world.step(1.0f / 60.0f, 1.0f);
            world.probe_ragdoll(123, p1);
            const float moved = dist2d(p1.center, p0.center);
            if (s.max_speed > 0.8f && moved > 2.0f) ++moved_angles;
            lowest = std::min(lowest, s.min_z);
            CHECK(s.finite);
            world.shutdown();
        }
        std::printf("8-angle run (220 in/s) over corpse: %d/8 moved visibly, lowest %.1f in\n", moved_angles, lowest);
        CHECK(moved_angles == 8);
        CHECK(lowest > -2.0f);
    }
}

// Bug 2: shots and swings visibly move the part they strike.
void test_corpse_hits_visible() {
    Rig rig;
    { // A pistol bullet into the trunk (the heaviest parts): the struck part jolts at least min_kick.
        jr::PhysicsWorld world;
        load_floor(world);
        CHECK(settle_corpse(world, rig, 130, JPH::Vec3::sZero()));
        jr::RagdollProbe p0;
        world.probe_ragdoll(130, p0);
        jr::CorpseAttack shot;
        shot.kind = jr::HitKind::Bullet;
        shot.origin[0] = p0.center[0] - 60.0f; shot.origin[1] = p0.center[1]; shot.origin[2] = 64.0f;
        shot.dir[0] = p0.center[0] - shot.origin[0]; shot.dir[1] = 0.0f; shot.dir[2] = p0.center[2] - shot.origin[2];
        std::vector<jr::CorpseHit> hits;
        CHECK(world.corpse_attack(shot, &hits) == 1);
        jr::RagdollProbe p1;
        world.probe_ragdoll(130, p1);
        std::printf("pistol into the trunk: part %d, fastest part right after %.2f m/s (min_kick %.1f)\n",
                    hits.empty() ? -1 : hits[0].part, p1.max_speed, world.tuning().corpse.min_kick);
        CHECK(p1.awake);
        CHECK(p1.max_speed >= 0.9f * world.tuning().corpse.min_kick);
        CHECK(p1.max_speed <= world.tuning().corpse.max_kick * 1.6f + 0.5f);
        // Step 15 frames (0.25 s) and verify real post-step displacement (not swallowed by floor friction).
        float before_part[3] = {}, after_part[3] = {};
        const int struck = hits.empty() ? 0 : hits[0].part;
        world.ragdoll_part_position(130, struck, before_part);
        for (int f = 0; f < 15; ++f) world.step(1.0f / 60.0f, 1.0f);
        world.ragdoll_part_position(130, struck, after_part);
        const float part_disp = std::sqrt((after_part[0] - before_part[0]) * (after_part[0] - before_part[0]) +
                                          (after_part[1] - before_part[1]) * (after_part[1] - before_part[1]) +
                                          (after_part[2] - before_part[2]) * (after_part[2] - before_part[2]));
        jr::RagdollProbe p2;
        world.probe_ragdoll(130, p2);
        std::printf("pistol into the trunk after 0.25 s: struck part moved %.2f in, com moved %.2f in, min_z %.1f in\n",
                    part_disp, dist2d(p2.center, p0.center), p2.min_z);
        CHECK(part_disp < 1.5f); // a bullet does not throw a chest around
        CHECK(p2.min_z > -2.0f);
        world.shutdown();
    }
    { // A shot that grazes a limb lying on the floor (passing beside it into the ground) still catches it.
        jr::PhysicsWorld world;
        load_floor(world);
        CHECK(settle_corpse(world, rig, 131, JPH::Vec3::sZero()));
        jr::RagdollProbe p0;
        world.probe_ragdoll(131, p0);
        float hand[3];
        int far_part = 0;
        float best = -1.0f;
        for (int pi = 0; pi < p0.parts; ++pi) {
            float pos[3];
            world.ragdoll_part_position(131, pi, pos);
            const float d = dist2d(pos, p0.center);
            if (d > best) { best = d; far_part = pi; }
        }
        world.ragdoll_part_position(131, far_part, hand);
        // Exact rays (shot_radius 0, impulse 0 so nothing moves): the first sideways offset from that limb that misses.
        jr::PhysicsTuning t = world.tuning();
        t.corpse.shot_radius = 0.0f;
        world.apply_tuning(t);
        const float down[3] = {0.0f, 0.0f, -1.0f};
        const float out_len = std::max(1e-3f, dist2d(hand, p0.center)); // probe outwards, away from the rest of the body
        const float ux = (hand[0] - p0.center[0]) / out_len, uy = (hand[1] - p0.center[1]) / out_len;
        float miss = -1.0f;
        for (float off = 0.0f; off < 20.0f; off += 0.25f) {
            const float o[3] = {hand[0] + ux * off, hand[1] + uy * off, hand[2] + 60.0f};
            if (!world.hit_corpse_ray(o, down, 4096.0f, 0.0f)) { miss = off; break; }
        }
        CHECK(miss > 0.0f);
        const float o1[3] = {hand[0] + ux * (miss + 1.0f), hand[1] + uy * (miss + 1.0f), hand[2] + 60.0f};
        const float o2[3] = {hand[0] + ux * (miss + 8.0f), hand[1] + uy * (miss + 8.0f), hand[2] + 60.0f};
        CHECK(!world.hit_corpse_ray(o1, down, 4096.0f, 0.0f)); // v0.6.0: such a shot went into the floor
        t.corpse.shot_radius = 3.0f;
        world.apply_tuning(t);
        jr::CorpseHit h;
        CHECK(world.hit_corpse_ray(o1, down, 4096.0f, 0.0f, &h)); // v0.7.0: caught by the fat ray
        CHECK(h.entity_index == 131);
        CHECK(!world.hit_corpse_ray(o2, down, 4096.0f, 0.0f));    // a real miss stays a miss
        std::printf("graze: exact ray misses %.2f in beside the limb, the 3 in shot radius catches %.2f in\n", miss, miss + 1.0f);
        world.shutdown();
    }
    { // A swing at a body lying at the player's feet: looking down at it strikes it, looking ahead does not.
        jr::PhysicsWorld world;
        load_floor(world);
        CHECK(settle_corpse(world, rig, 132, JPH::Vec3::sZero()));
        jr::RagdollProbe p0;
        world.probe_ragdoll(132, p0);
        jr::CorpseAttack swing;
        swing.kind = jr::HitKind::Melee;
        swing.has_melee_origin = true;
        swing.melee_origin[0] = p0.center[0]; swing.melee_origin[1] = p0.center[1] - 26.0f; swing.melee_origin[2] = 64.0f;
        std::memcpy(swing.origin, swing.melee_origin, sizeof(swing.origin));
        const float pitch = std::atan2(64.0f - p0.center[2], 26.0f); // down at the body
        swing.dir[0] = 0.0f; swing.dir[1] = std::cos(pitch); swing.dir[2] = -std::sin(pitch);
        std::vector<jr::CorpseHit> hits;
        CHECK(world.corpse_attack(swing, &hits) == 1);
        jr::RagdollProbe p1;
        world.probe_ragdoll(132, p1);
        std::printf("melee at the feet (looking %.0f deg down): fastest part %.2f m/s\n", pitch * 57.3f, p1.max_speed);
        CHECK(p1.max_speed >= 0.9f * world.tuning().corpse.min_kick);
        swing.dir[0] = 0.0f; swing.dir[1] = 1.0f; swing.dir[2] = 0.0f; // straight ahead, over the body
        CHECK(world.corpse_attack(swing) == 0);
        // A wall between the eyes and the body blocks the swing.
        jr::KinematicPropDesc wall;
        wall.entity_index = 301;
        wall.origin[0] = p0.center[0]; wall.origin[1] = p0.center[1] - 14.0f; wall.origin[2] = 40.0f;
        wall.mins[0] = -60.0f; wall.mins[1] = -1.0f; wall.mins[2] = -40.0f;
        wall.maxs[0] = 60.0f; wall.maxs[1] = 1.0f; wall.maxs[2] = 40.0f;
        world.sync_kinematic_props({wall}, 1.0f / 60.0f);
        swing.dir[0] = 0.0f; swing.dir[1] = std::cos(pitch); swing.dir[2] = -std::sin(pitch);
        CHECK(world.corpse_attack(swing) == 0);
        world.shutdown();
    }
    { // Shotgun pellets on one part push it together: strong, but capped.
        jr::PhysicsWorld world;
        load_floor(world);
        CHECK(settle_corpse(world, rig, 133, JPH::Vec3::sZero()));
        jr::RagdollProbe p0, p1;
        world.probe_ragdoll(133, p0);
        jr::CorpseAttack shot;
        shot.kind = jr::HitKind::Shotgun;
        shot.origin[0] = p0.center[0] - 40.0f; shot.origin[1] = p0.center[1]; shot.origin[2] = 30.0f;
        shot.dir[0] = 40.0f; shot.dir[1] = 0.0f; shot.dir[2] = p0.center[2] - 30.0f;
        const int pellets = world.corpse_attack(shot);
        world.probe_ragdoll(133, p1);
        std::printf("shotgun point blank: %d pellets, fastest part %.2f m/s\n", pellets, p1.max_speed);
        CHECK(pellets >= 4);
        CHECK(p1.max_speed >= world.tuning().corpse.min_kick);
        CHECK(p1.max_speed <= world.tuning().corpse.max_speed + 0.5f);
        world.shutdown();
    }
    // Every VTMB gun the player fires is a bullet or a shotgun; flames and grenades push nothing.
    CHECK(jr::classify_corpse_weapon("item_w_supershotgun") == 1);
    CHECK(jr::classify_corpse_weapon("item_w_ithaca_m_37") == 1);
    for (const char* w : {"item_w_thirtyeight", "item_w_glock_17c", "item_w_colt_anaconda", "item_w_deserteagle", "item_w_mac_10",
                          "item_w_uzi", "item_w_steyr_aug", "item_w_remington_m_700", "item_w_rem_m_700_bach", "item_w_crossbow"}) {
        CHECK(jr::classify_corpse_weapon(w) == 0);
    }
    CHECK(jr::classify_corpse_weapon("item_w_grenade_frag") == 2);
}

bool exists(const std::string& p) {
    std::FILE* f = nullptr;
    if (fopen_s(&f, p.c_str(), "rb") != 0 || !f) return false;
    std::fclose(f);
    return true;
}

// Bug 3: static props (dumpsters, cars, benches) and static brush entities block bodies.
void test_static_props() {
    // Client scan: live NPCs (CAI_BaseNPCTroika) never become kinematic boxes; real props do.
    CHECK(jr::is_excluded_prop_class("CAI_BaseNPCTroika"));
    CHECK(jr::is_excluded_prop_class("CRagdollProp"));
    CHECK(jr::is_excluded_prop_class("CWeaponRanged_Pistol_Glock"));
    CHECK(!jr::is_excluded_prop_class("CDynamicProp"));
    CHECK(!jr::is_excluded_prop_class("CPhysBox"));
    CHECK(!jr::is_excluded_prop_class("CBaseEntity"));
    CHECK(!jr::is_excluded_prop_class("CBreakableSurface"));
    {
        std::vector<jr::StaticBrushBox> boxes(1);
        boxes[0].mins[0] = 100; boxes[0].mins[1] = 200; boxes[0].mins[2] = 0;
        boxes[0].maxs[0] = 164; boxes[0].maxs[1] = 216; boxes[0].maxs[2] = 96;
        const float zero[3] = {0, 0, 0}, mn[3] = {100, 200, 0}, mx[3] = {164, 216, 96}, other[3] = {100, 200, 0}, big[3] = {200, 216, 96};
        CHECK(jr::matches_static_brush("CBaseEntity", zero, zero, mn, mx, boxes));
        CHECK(!jr::matches_static_brush("CBaseEntity", zero, zero, other, big, boxes));
        const float turned[3] = {0, 90, 0};
        CHECK(!jr::matches_static_brush("CBaseEntity", zero, turned, mn, mx, boxes)); // a door that swung: not static
        CHECK(jr::matches_static_brush("CFunc_LOD", zero, turned, other, big, boxes));
    }
    // A synthetic box hull faces outward.
    {
        jr::ModelCollision box;
        const float mn[3] = {-10, -20, 0}, mx[3] = {10, 20, 30};
        jr::make_box_hull(mn, mx, box);
        CHECK(box.hulls.size() == 1 && box.hulls[0].tris.size() == 12);
    }
    if (!kGame[0]) {
        std::printf("static props: game dir not set, real-file checks skipped\n");
        return;
    }
    const std::string up_dumpster = std::string(kGame) + "\\Unofficial_Patch\\models\\scenery\\trash\\yellowdumpster\\yellowdumpster.phy";
    if (!exists(up_dumpster) || !exists(kHub)) {
        std::printf("static props: game files not found, real-file checks skipped\n");
        return;
    }
    jr::DiskGameFiles files(kGame, {"Unofficial_Patch", "Vampire"});
    std::vector<std::uint8_t> buf;
    { // The dumpster's collision (Unofficial Patch .phy): 5 convex pieces, 60 triangles, outward facing.
        CHECK(files.read("models/scenery/trash/yellowdumpster/yellowdumpster.phy", buf));
        jr::ModelCollision mc;
        CHECK(jr::parse_phy(buf.data(), buf.size(), mc));
        std::size_t tris = 0;
        bool outward = true;
        for (const auto& h : mc.hulls) {
            tris += h.tris.size();
            JPH::Vec3 c = JPH::Vec3::sZero();
            for (const auto& p : h.points) c += JPH::Vec3(p);
            c /= static_cast<float>(h.points.size());
            for (const auto& t : h.tris) {
                const JPH::Vec3 a(h.points[t[0]]), b(h.points[t[1]]), d(h.points[t[2]]);
                if ((b - a).Cross(d - a).Dot(a - c) < -1e-3f) outward = false;
            }
        }
        std::printf("yellowdumpster.phy: %u hulls, %u tris, bounds (%.1f %.1f %.1f)-(%.1f %.1f %.1f)\n",
                    static_cast<unsigned>(mc.hulls.size()), static_cast<unsigned>(tris),
                    mc.mins[0], mc.mins[1], mc.mins[2], mc.maxs[0], mc.maxs[1], mc.maxs[2]);
        int plates = 0, walls = 0; // an open bin: a thin floor plate and four walls
        for (const auto& h : mc.hulls) {
            float lo = 1e9f, hi = -1e9f;
            for (const auto& p : h.points) { lo = std::min(lo, p.z); hi = std::max(hi, p.z); }
            if (hi - lo < 1.0f && lo > 5.0f) ++plates;
            if (hi - lo > 50.0f) ++walls;
        }
        CHECK(plates == 1 && walls == 4);
        CHECK(mc.hulls.size() == 5);
        CHECK(tris == 60);
        CHECK(outward);
        CHECK(std::fabs(mc.mins[0] + 25.9f) < 0.5f && std::fabs(mc.maxs[1] - 51.8f) < 0.5f && std::fabs(mc.maxs[2] - 67.1f) < 0.5f);
        // Its .mdl from the game's packs (pack002.vpk): the hull box around the same shape.
        CHECK(files.read("models/scenery/trash/yellowdumpster/yellowdumpster.mdl", buf));
        float mn[3], mx[3];
        CHECK(jr::read_mdl_hull_box(buf.data(), buf.size(), mn, mx));
        CHECK(mn[0] <= mc.mins[0] + 2.0f && mx[0] >= mc.maxs[0] - 2.0f && mn[1] <= mc.mins[1] + 2.0f && mx[2] >= mc.maxs[2] - 2.0f);
        // A .phy that only lives in the packs.
        CHECK(files.read("models/scenery/furniture/bench/bencha.phy", buf));
        jr::ModelCollision bench;
        CHECK(jr::parse_phy(buf.data(), buf.size(), bench));
        CHECK(std::fabs(bench.maxs[2] - 45.8f) < 0.5f && std::fabs(bench.mins[1] + 34.2f) < 0.5f);
        // Garbage never parses.
        std::vector<std::uint8_t> junk(300, 0xAB);
        CHECK(!jr::parse_phy(junk.data(), junk.size(), mc));
        CHECK(!jr::parse_phy(buf.data(), 40, mc));
    }
    // The whole Santa Monica hub: world + displacements + static props + static brush entities.
    JPH::TriangleList world_only, full;
    jr::MapCollisionInfo info_world, info_full;
    std::string sum;
    {
        jr::MapCollisionOptions o;
        o.include_static_props = false;
        o.include_brush_entities = false;
        CHECK(jr::extract_map_collision_from_bsp_file(kHub, o, world_only, info_world, sum));
        o.include_static_props = true;
        o.include_brush_entities = true;
        o.read_file = [&files](const std::string& p, std::vector<std::uint8_t>& out) { return files.read(p, out); };
        CHECK(jr::extract_map_collision_from_bsp_file(kHub, o, full, info_full, sum));
        std::printf("sm_hub_1 full: %s\n", sum.c_str());
        CHECK(info_full.props.solid >= 600);
        CHECK(info_full.props.loaded >= 550);
        CHECK(info_full.props.models >= 50);
        CHECK(info_full.brush_entities >= 1);
        CHECK(info_full.brush_boxes.size() == static_cast<std::size_t>(info_full.brush_entities));
        CHECK(full.size() > world_only.size() + 10000);
    }
    // Find the dumpsters.
    std::vector<jr::StaticPropInstance> props;
    CHECK(jr::read_bsp_static_props(kHub, props));
    std::vector<const jr::StaticPropInstance*> dumpsters;
    for (const auto& p : props) if (p.model.find("yellowdumpster") != std::string::npos) dumpsters.push_back(&p);
    CHECK(dumpsters.size() == 6);
    if (dumpsters.empty()) return;
    const jr::StaticPropInstance& d = *dumpsters[0];
    float m[3][3];
    jr::source_angle_matrix(d.angles, m);
    auto to_local = [&](const float w[3], float l[3]) {
        const float v[3] = {w[0] - d.origin[0], w[1] - d.origin[1], w[2] - d.origin[2]};
        for (int k = 0; k < 3; ++k) l[k] = m[0][k] * v[0] + m[1][k] * v[1] + m[2][k] * v[2];
    };
    auto to_world = [&](float lx, float ly, float lz, float w[3]) {
        w[0] = m[0][0] * lx + m[0][1] * ly + m[0][2] * lz + d.origin[0];
        w[1] = m[1][0] * lx + m[1][1] * ly + m[1][2] * lz + d.origin[1];
        w[2] = m[2][0] * lx + m[2][1] * ly + m[2][2] * lz + d.origin[2];
    };
    // The dumpster's collision is an open bin (as the game's own physics sees it): a 0.3 in floor plate on wheels at 6 in,
    // four walls up to 67 in. Bodies are spawned standing (pitch 0) or lying (pitch 90 deg) at a spot in its frame, with
    // the head towards `head_dir` (local -x: towards the dumpster).
    struct DumpsterRun {
        float com[3] = {};  // final center, dumpster frame
        float lowest = 1e30f; // lowest point after landing (dumpster frame z)
        bool finite = true;
    };
    auto drop_body = [&](const JPH::TriangleList& tris, float lx, float ly, float pelvis_z, float pitch, float yaw_local) {
        DumpsterRun run;
        jr::PhysicsWorld world;
        std::string err;
        CHECK(world.init(err));
        CHECK(world.load_world_from_triangles(tris));
        Rig rig;
        float at[3];
        to_world(lx, ly, 0.0f, at);
        std::vector<float> a;
        const float yaw = std::atan2(m[1][0], m[0][0]) + 3.14159265f + yaw_local; // yaw_local 0: the head falls towards local +x
        rig.body(JPH::Vec3(at[0], at[1], at[2]), pitch, pelvis_z, 0.0f, a, yaw);
        jr::KillEvent ev;
        ev.entity_index = 140;
        CHECK(world.spawn_ragdoll_for_test(140, reinterpret_cast<void*>(static_cast<std::uintptr_t>(0x2000u)), rig.desc, a.data(), ev, 1.0));
        jr::RagdollProbe p;
        for (int f = 0; f < 300; ++f) {
            world.step(1.0f / 60.0f, 1.0f);
            if (!world.probe_ragdoll(140, p)) { run.finite = false; break; }
            run.finite = run.finite && std::isfinite(p.center[0]) && std::isfinite(p.min_z);
            if (f > 90) run.lowest = std::min(run.lowest, p.min_z - d.origin[2]);
        }
        to_local(p.center, run.com);
        world.shutdown();
        return run;
    };
    // (a) Dropped into the bin lying flat from 98 in: it lies on the bin's floor plate, not on the street under it.
    const DumpsterRun in_full = drop_body(full, 0.0f, 0.0f, 98.0f, 1.5708f, 1.5708f);
    const DumpsterRun in_world = drop_body(world_only, 0.0f, 0.0f, 98.0f, 1.5708f, 1.5708f);
    // (b) Standing 18 in beside the long wall (the street side, -x; +x is the building behind it) and toppling against it:
    // it stays outside the bin.
    const DumpsterRun wall_full = drop_body(full, -44.0f, 0.0f, 38.0f, 0.35f, 0.0f);
    const DumpsterRun wall_world = drop_body(world_only, -44.0f, 0.0f, 38.0f, 0.35f, 0.0f);
    std::printf("dumpster at (%.0f %.0f %.0f): dropped in, lowest point %.1f in with static props (floor plate at 5.8), %.1f without; "
                "toppling against the wall, center at local x %.1f with (wall at -25.9 to -21.7), %.1f without\n",
                d.origin[0], d.origin[1], d.origin[2], in_full.lowest, in_world.lowest, wall_full.com[0], wall_world.com[0]);
    CHECK(in_full.finite && in_world.finite && wall_full.finite && wall_world.finite);
    CHECK(in_full.lowest > 3.0f);                                          // on the plate (it may press ~2 in in)
    CHECK(std::fabs(in_full.com[0]) < 22.0f && std::fabs(in_full.com[1]) < 48.0f); // inside the walls
    CHECK(in_world.lowest < 0.0f);                                         // v0.6.0: through to the street
    CHECK(wall_full.com[0] < -25.9f);                                      // stopped by the wall
    CHECK(wall_world.com[0] > -20.0f);                                     // v0.6.0: fell through it
}

// Part B: sprint-bumping NPCs.
void test_npc_bump_logic() {
    jr::NpcBumpConfig c;
    jr::clamp_bump_config(c);
    jr::BumpInput in;
    // The player runs along +x at 350 in/s into an NPC 30 in ahead that faces the player (yaw 180).
    in.player_vel[0] = 350.0f;
    in.npc_pos[0] = 30.0f;
    in.npc_yaw = 180.0f;
    jr::BumpDecision d = jr::decide_bump(c, in);
    CHECK(d.reaction == jr::BumpReaction::Stagger);
    CHECK(d.dir == jr::BumpDir::Back);                 // pushed backwards, seen from the NPC
    CHECK(d.push[0] > 0.99f);
    CHECK(std::fabs(d.closing - 350.0f) < 1.0f);
    CHECK(d.head_on > 0.99f);
    CHECK(d.hit_pos[2] > 40.0f && d.hit_pos[0] < 30.0f); // chest height, on the player's side
    CHECK(d.player_brake[0] < -50.0f);                 // the runner loses speed
    CHECK(d.impulse > 0.0f && d.impulse <= c.flinch_impulse * 1.5f + 1e-3f);
    // Slower: a small stumble.
    in.player_vel[0] = 200.0f;
    d = jr::decide_bump(c, in);
    CHECK(d.reaction == jr::BumpReaction::Stumble);
    // The NPC walking into the runner adds to the closing speed.
    in.npc_vel[0] = -150.0f;
    d = jr::decide_bump(c, in);
    CHECK(d.reaction == jr::BumpReaction::Stagger);
    in.npc_vel[0] = 0.0f;
    // Glancing: the NPC to the side of the run: a shoulder check that pushes it sideways (to the NPC's left / right).
    in.player_vel[0] = 300.0f;
    in.npc_pos[0] = 12.0f; in.npc_pos[1] = 26.0f;
    in.npc_yaw = 180.0f;
    d = jr::decide_bump(c, in);
    CHECK(d.reaction == jr::BumpReaction::Brush);
    CHECK(d.push[1] > 0.7f);
    CHECK(d.dir == jr::BumpDir::Right);                // +y is the right of an NPC facing -x
    // Diagonal AABB contact (32, 32 -> dist 45.25 in) still bumps when sprinting diagonally into an NPC.
    in.player_vel[0] = 260.0f; in.player_vel[1] = 260.0f;
    in.npc_pos[0] = 32.0f; in.npc_pos[1] = 32.0f; in.npc_pos[2] = 0.0f;
    CHECK(jr::decide_bump(c, in).reaction == jr::BumpReaction::Stagger);
    // PlayerApproachMemory recovers pre-collision sprint velocity after TryPlayerMove clips velocity to 0 on contact.
    {
        jr::PlayerApproachMemory mem;
        const float p0[3] = {0.0f, 0.0f, 0.0f}, v0[3] = {350.0f, 0.0f, 0.0f};
        const float p1[3] = {12.0f, 0.0f, 0.0f}, v_clipped[3] = {0.0f, 0.0f, 0.0f};
        const float npc[3] = {45.0f, 0.0f, 0.0f}, nvel[3] = {0.0f, 0.0f, 0.0f};
        mem.record(1.00, p0, v0, true, true);
        mem.record(1.03, p1, v_clipped, true, true);
        CHECK(mem.has_recent_sprint(1.03, c));
        float eff[3] = {};
        bool eff_s = false;
        CHECK(mem.best_approach(1.03, p1, v_clipped, true, true, npc, nvel, c, eff, eff_s));
        CHECK(eff_s && eff[0] > 300.0f);
        jr::BumpInput ci;
        std::memcpy(ci.player_pos, p1, sizeof(p1));
        std::memcpy(ci.player_vel, eff, sizeof(eff));
        std::memcpy(ci.npc_pos, npc, sizeof(npc));
        CHECK(jr::decide_bump(c, ci).reaction == jr::BumpReaction::Stagger);
        // After 0.25 s standing still next to the NPC, the memory expires and never bumps falsely.
        mem.record(1.25, p1, v_clipped, true, false);
        CHECK(!mem.has_recent_sprint(1.25, c));
        CHECK(!mem.best_approach(1.25, p1, v_clipped, true, false, npc, nvel, c, eff, eff_s));
    }
    // No contact: too far, behind, above, too slow.
    in.player_vel[0] = 300.0f; in.player_vel[1] = 0.0f;
    in.npc_pos[0] = 56.0f; in.npc_pos[1] = 0.0f;
    CHECK(jr::decide_bump(c, in).reaction == jr::BumpReaction::None);
    in.npc_pos[0] = -30.0f;
    CHECK(jr::decide_bump(c, in).reaction == jr::BumpReaction::None);
    in.npc_pos[0] = 30.0f; in.npc_pos[2] = 60.0f;
    CHECK(jr::decide_bump(c, in).reaction == jr::BumpReaction::None);
    in.npc_pos[2] = 0.0f; in.player_vel[0] = 80.0f;
    CHECK(jr::decide_bump(c, in).reaction == jr::BumpReaction::None);
    // Knockdowns: off by default; with Potence 3 (setting 1) a fast straight hit knocks the NPC down.
    in.player_vel[0] = 420.0f;
    in.potence = 3;
    CHECK(jr::decide_bump(c, in).reaction == jr::BumpReaction::Stagger);
    c.knockdowns = 1;
    CHECK(jr::decide_bump(c, in).reaction == jr::BumpReaction::Knockdown);
    in.potence = 2;
    CHECK(jr::decide_bump(c, in).reaction == jr::BumpReaction::Stagger);
    in.celerity = 3;
    CHECK(jr::decide_bump(c, in).reaction == jr::BumpReaction::Knockdown);
    c.knockdowns = 0;
    // Directions as BLSE's push_entity names them.
    CHECK(jr::bump_direction(0.0f, 1.0f, 0.0f) == jr::BumpDir::Forward);
    CHECK(jr::bump_direction(0.0f, -1.0f, 0.0f) == jr::BumpDir::Back);
    CHECK(jr::bump_direction(0.0f, 0.0f, 1.0f) == jr::BumpDir::Left);
    CHECK(jr::bump_direction(0.0f, 0.0f, -1.0f) == jr::BumpDir::Right);
    CHECK(jr::bump_direction(90.0f, 0.0f, 1.0f) == jr::BumpDir::Forward);
    // Safety: who may be bumped.
    CHECK(jr::npc_state_bumpable(1, false));   // idle
    CHECK(jr::npc_state_bumpable(3, false));   // alert
    CHECK(jr::npc_state_bumpable(8, false));   // fleeing
    CHECK(!jr::npc_state_bumpable(7, true));   // dead
    CHECK(!jr::npc_state_bumpable(12, true));  // in a conversation
    CHECK(!jr::npc_state_bumpable(4, true));   // scripted scene
    CHECK(!jr::npc_state_bumpable(5, true));   // playing dead
    CHECK(!jr::npc_state_bumpable(6, true));   // prone
    CHECK(!jr::npc_state_bumpable(10, true));  // cowering
    CHECK(!jr::npc_state_bumpable(-1, true));  // not an NPC
    CHECK(!jr::npc_state_bumpable(2, false));  // fighting: only when asked
    CHECK(jr::npc_state_bumpable(2, true));
    CHECK(jr::bump_class_excluded("npc_VRat", c.exclude));
    CHECK(jr::bump_class_excluded("NPC_VCAMERASecurity", c.exclude));
    CHECK(jr::bump_class_excluded("npc_VVampire", c.exclude));
    CHECK(!jr::bump_class_excluded("npc_VPedestrian", c.exclude));
    CHECK(!jr::bump_class_excluded("npc_VHumanCombatant", c.exclude));
    CHECK(!jr::bump_class_excluded("npc_VCop", c.exclude));
    CHECK(jr::bump_class_excluded("npc_VCop", " npc_VFoo ; npc_VCop "));
    CHECK(!jr::bump_class_excluded("npc_VCop", ""));
    CHECK(jr::bump_class_excluded("", ""));      // no classname: never
    CHECK(jr::npc_pose_blocks_bump("sit_chair_idle", ""));
    CHECK(jr::npc_pose_blocks_bump("", "ACT_KNOCKBACK_SMALL_HIGH_BACK"));
    CHECK(jr::npc_pose_blocks_bump("getup_back", ""));
    CHECK(jr::npc_pose_blocks_bump("Lean_Wall_Idle", ""));
    CHECK(!jr::npc_pose_blocks_bump("walk_all", "ACT_WALK"));
    CHECK(!jr::npc_pose_blocks_bump("run_all", "ACT_RUN"));
    CHECK(!jr::npc_pose_blocks_bump("walk_transition", "ACT_IDLE"));
    CHECK(!jr::npc_pose_blocks_bump("idle_clean", "ACT_IDLE_UNDEAD"));
    // Cooldowns: the same NPC waits `cooldown`, any NPC `global_cooldown`.
    jr::BumpCooldowns cd;
    CHECK(cd.ready(100, 10.0, c));
    cd.mark(100, 10.0);
    CHECK(!cd.ready(100, 11.0, c));
    CHECK(!cd.ready(200, 10.1, c));
    CHECK(cd.ready(200, 10.3, c));
    CHECK(cd.ready(100, 10.0 + c.cooldown + 0.01, c));
    // Sprint detection: the Sprint mod (sv_runscale 1.6), Celerity, or clearly above the learned run speed.
    jr::SprintDetector sd;
    CHECK(!sd.update(0.1f, 290.0f, true, 1.0f, 0, c));  // nothing learned yet: the fallback 300 in/s
    CHECK(sd.update(0.1f, 310.0f, true, 1.0f, 0, c));
    sd.reset();
    for (int i = 0; i < 20; ++i) sd.update(0.05f, 220.0f, true, 1.0f, 0, c); // a steady run
    CHECK(std::fabs(sd.run_speed() - 220.0f) < 1.0f);
    CHECK(!sd.update(0.05f, 240.0f, true, 1.0f, 0, c));
    CHECK(sd.update(0.05f, 270.0f, true, 1.0f, 0, c));
    CHECK(sd.update(0.05f, 200.0f, true, 1.6f, 0, c) && sd.sprint_mod());
    CHECK(sd.update(0.05f, 200.0f, true, 1.0f, 2, c));
    for (int i = 0; i < 40; ++i) sd.update(0.05f, 352.0f, true, 1.6f, 0, c); // sprinting with the mod is never learned
    CHECK(std::fabs(sd.run_speed() - 220.0f) < 1.0f);
    for (int i = 0; i < 40; ++i) sd.update(0.05f, 500.0f, false, 1.0f, 0, c); // nor flying through the air
    CHECK(std::fabs(sd.run_speed() - 220.0f) < 1.0f);
    // Settings: out of range or broken values are clamped.
    jr::NpcBumpConfig bad;
    bad.contact_distance = 1000.0f;
    bad.cooldown = std::nanf("");
    bad.glancing = -3.0f;
    bad.knockdowns = 7;
    bad.player_slowdown = 5.0f;
    bad.heavy_speed = 1.0f;
    jr::clamp_bump_config(bad);
    CHECK(bad.contact_distance == 80.0f);
    CHECK(bad.cooldown == jr::NpcBumpConfig{}.cooldown);
    CHECK(bad.glancing == 0.0f);
    CHECK(bad.knockdowns == 2);
    CHECK(bad.player_slowdown == 0.9f);
    CHECK(bad.heavy_speed >= bad.min_closing_speed);
}

void test_v070_config() {
    jr::PhysicsWorld world;
    std::string err;
    CHECK(world.init(err));
    jr::PhysicsTuning t;
    t.corpse.player_push_distance = -5.0f;
    t.corpse.min_kick = 50.0f;
    t.corpse.max_kick = 1.0f;
    t.corpse.shot_radius = std::nanf("");
    t.corpse.melee_cone = 179.0f;
    world.apply_tuning(t);
    const jr::CorpseTuning& c = world.tuning().corpse;
    CHECK(c.player_push_distance == 4.0f);
    CHECK(c.min_kick == 8.0f);
    CHECK(c.max_kick >= c.min_kick);
    CHECK(c.shot_radius == jr::CorpseTuning{}.shot_radius);
    CHECK(c.melee_cone == 80.0f);
    CHECK(jr::CorpseTuning{}.player_lift < 1.0f); // the player's body reaches down to thin limbs lying flat
    world.shutdown();
}

void test_client_ragdoll_adopt_and_slow_walk() {
    // 1. is_client_ragdoll validates m_pOuter == ent, m_nRenderFX == 23 (+0x4C), and m_pRagdoll != 0 (+0x6B0).
    CHECK(!jr::is_client_ragdoll(nullptr));
    CHECK(!jr::is_client_ragdoll(reinterpret_cast<void*>(static_cast<std::uintptr_t>(0x1000u))));
    alignas(16) std::uint8_t fake_ent[0x700] = {};
    void* ent_ptr = fake_ent;
    int dummy_ragdoll = 1;
    std::memcpy(fake_ent + 0x1CCu, &ent_ptr, sizeof(ent_ptr));
    const int fx_ragdoll = 23;
    const int fx_normal = 0;
    void* rag_ptr = &dummy_ragdoll;
    void* null_ptr = nullptr;
    std::memcpy(fake_ent + 0x04Cu, &fx_normal, sizeof(fx_normal));
    std::memcpy(fake_ent + 0x6B0u, &rag_ptr, sizeof(rag_ptr));
    CHECK(!jr::is_client_ragdoll(ent_ptr)); // m_nRenderFX != 23
    std::memcpy(fake_ent + 0x04Cu, &fx_ragdoll, sizeof(fx_ragdoll));
    std::memcpy(fake_ent + 0x6B0u, &null_ptr, sizeof(null_ptr));
    CHECK(!jr::is_client_ragdoll(ent_ptr)); // m_pRagdoll == nullptr
    std::memcpy(fake_ent + 0x6B0u, &rag_ptr, sizeof(rag_ptr));
    CHECK(jr::is_client_ragdoll(ent_ptr));  // valid VTMB client ragdoll
    std::memcpy(fake_ent + 0x1CCu, &null_ptr, sizeof(null_ptr));
    CHECK(!jr::is_client_ragdoll(ent_ptr)); // bad m_pOuter

    // 2. Slow crouching walk (~0.6 m/s) over a settled corpse still nudges limbs consistently.
    jr::PhysicsWorld world;
    load_floor(world);
    Rig rig;
    CHECK(settle_corpse(world, rig, 160, JPH::Vec3::sZero()));
    jr::RagdollProbe before;
    CHECK(world.probe_ragdoll(160, before));
    std::vector<std::array<float, 3>> parts_before(static_cast<std::size_t>(before.parts));
    for (int pi = 0; pi < before.parts; ++pi) world.ragdoll_part_position(160, pi, parts_before[static_cast<std::size_t>(pi)].data());
    jr::PlayerProxy p;
    p.valid = true;
    p.height = 44.0f; // crouched height
    for (int f = 0; f < 90; ++f) {
        // 0.6 m/s ~= 23.6 in/s from -24 in to +11 in across the corpse
        p.origin[0] = before.center[0] - 24.0f + static_cast<float>(f) * (23.6f / 60.0f);
        p.origin[1] = before.center[1];
        p.origin[2] = 0.0f;
        world.set_player(p);
        world.step(1.0f / 60.0f, 1.0f);
    }
    jr::RagdollProbe after;
    CHECK(world.probe_ragdoll(160, after));
    const float moved = std::hypot(after.center[0] - before.center[0], after.center[1] - before.center[1]);
    float limb = 0.0f;
    for (int pi = 0; pi < before.parts; ++pi) {
        float now[3];
        world.ragdoll_part_position(160, pi, now);
        const float* w = parts_before[static_cast<std::size_t>(pi)].data();
        limb = std::max(limb, std::sqrt((now[0] - w[0]) * (now[0] - w[0]) + (now[1] - w[1]) * (now[1] - w[1]) + (now[2] - w[2]) * (now[2] - w[2])));
    }
    std::printf("slow crouch walk nudge: corpse moved %.2f in, the part moved most %.2f in\n", moved, limb);
    CHECK(moved > 0.4f);
    CHECK(limb > 2.5f);
    world.shutdown();
}

} // namespace v070

// ======================================================================================================================
// v0.7.1
// ======================================================================================================================
namespace v071 {

// Rig parts (humanoid classification order): 0 pelvis, 1 spine, 2 spine2, 3 head, 4/5 left arm, 6/7 right arm, 8..11 legs.
JPH::Vec3 part_pos(jr::PhysicsWorld& w, int idx, int part) {
    float p[3] = {};
    w.ragdoll_part_position(idx, part, p);
    return JPH::Vec3(p[0], p[1], p[2]);
}

// How far the trunk is bent (degrees): the lower trunk (pelvis -> chest) against the upper (chest -> head).
float trunk_bend_deg(jr::PhysicsWorld& w, int idx) {
    const JPH::Vec3 a = part_pos(w, idx, 2) - part_pos(w, idx, 0);
    const JPH::Vec3 b = part_pos(w, idx, 3) - part_pos(w, idx, 2);
    const float c = a.Dot(b) / std::max(1e-4f, a.Length() * b.Length());
    return std::acos(std::clamp(c, -1.0f, 1.0f)) * 57.2958f;
}

// A body curled up on its side (back and neck bent forward by spine/spine2/head radians): the bend lies flat on the floor,
// so gravity does not pull it straight. This is how the girl and the guard lay (Bug 1).
void curled_on_side(const Rig& rig, float spine, float spine2, float head, std::vector<float>& bones, float x = 0.0f) {
    std::vector<JPH::Quat> r = rig.rest();
    r[2] = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), spine);
    r[3] = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), spine2);
    r[4] = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), head);
    rig.fk(JPH::Vec3(x, 0.0f, 13.0f), JPH::Quat::sRotation(JPH::Vec3::sAxisX(), 1.5708f), r, 1.0f, bones);
}

struct CurlRun {
    float bend_settled = 0.0f, bend_end = 0.0f, min_z = 1e30f, max_speed = 0.0f;
    bool finite = true;
};

// The user's case: a body curled on its side settles, then the player walks into it and pushes it about.
CurlRun run_curl(bool rest, float trunk_relax) {
    g_rig_rest = rest;
    Rig rig;
    g_rig_rest = false;
    jr::PhysicsWorld world;
    load_floor(world);
    jr::PhysicsTuning t = world.tuning();
    t.ragdoll.trunk_relax = trunk_relax;
    world.apply_tuning(t);
    std::vector<float> a;
    curled_on_side(rig, 0.35f, 0.35f, 0.45f, a);
    jr::KillEvent ev;
    ev.entity_index = 170;
    CurlRun out;
    CHECK(world.spawn_ragdoll_for_test(170, reinterpret_cast<void*>(0x1170u), rig.desc, a.data(), ev, 1.0));
    for (int f = 0; f < 180; ++f) world.step(1.0f / 60.0f, 1.0f);
    out.bend_settled = trunk_bend_deg(world, 170);
    for (int heave = 0; heave < 3; ++heave) {
        for (int part : {0, 1, 2, 3}) { // pelvis, spine, chest, head: each about 1 m/s upwards, off the floor for a moment
            static const float kg[4] = {16.0f, 12.0f, 18.0f, 5.0f};
            const float up[3] = {0.0f, 0.0f, 1.0f * kg[part]};
            CHECK(world.push_part_for_test(170, part, up));
        }
        for (int f = 0; f < 90; ++f) {
            world.step(1.0f / 60.0f, 1.0f);
            jr::RagdollProbe p;
            if (world.probe_ragdoll(170, p)) {
                out.min_z = std::min(out.min_z, p.min_z);
                out.max_speed = std::max(out.max_speed, p.max_speed);
                out.finite = out.finite && std::isfinite(p.center[0]) && std::isfinite(p.center[2]);
            }
        }
    }
    for (int f = 0; f < 180; ++f) world.step(1.0f / 60.0f, 1.0f);
    out.bend_end = trunk_bend_deg(world, 170);
    world.shutdown();
    return out;
}

// Bug 1: a dead body's back and neck straighten once nothing holds them bent.
void test_trunk_relaxes() {
    { // Curled up on its side and pushed about by the player: v0.7.0 (joint frames centred on the death pose, friction only)
      // keeps the curl; v0.7.1 straightens out.
        const CurlRun old_way = run_curl(false, 1.0f);
        const CurlRun relaxed = run_curl(true, 1.0f);
        std::printf("curled on the side, then heaved about: v0.7.0 %.1f -> %.1f deg, v0.7.1 %.1f -> %.1f deg "
                    "(fastest part %.2f m/s, lowest %.1f in)\n", old_way.bend_settled, old_way.bend_end, relaxed.bend_settled,
                    relaxed.bend_end, relaxed.max_speed, relaxed.min_z);
        CHECK(old_way.finite && relaxed.finite);
        CHECK(old_way.bend_settled > 20.0f);               // the pose really is curled
        CHECK(old_way.bend_end > 15.0f);                   // the bug: still curled after being pushed about
        // The fix: clearly straighter (all the way once it is moved free of the floor's grip: the next block).
        CHECK(relaxed.bend_end < 0.75f * old_way.bend_end);
        CHECK(relaxed.max_speed < 6.0f);                   // straightening is calm, not a snap
        CHECK(relaxed.min_z > -2.0f);                      // never through the floor
    }
    { // Curled and asleep with the relax off; turned on and nudged by the player: the push wakes it and it straightens.
        g_rig_rest = true;
        Rig rig;
        g_rig_rest = false;
        jr::PhysicsWorld world;
        load_floor(world);
        jr::PhysicsTuning t = world.tuning();
        t.ragdoll.trunk_relax = 0.0f;
        world.apply_tuning(t);
        std::vector<float> a;
        curled_on_side(rig, 0.35f, 0.35f, 0.45f, a);
        jr::KillEvent ev;
        ev.entity_index = 171;
        CHECK(world.spawn_ragdoll_for_test(171, reinterpret_cast<void*>(0x1171u), rig.desc, a.data(), ev, 1.0));
        jr::RagdollProbe p;
        bool slept = false;
        for (int f = 0; f < 600 && !slept; ++f) {
            world.step(1.0f / 60.0f, 1.0f);
            slept = f > 30 && world.probe_ragdoll(171, p) && !p.awake;
        }
        CHECK(slept);
        const float bent = trunk_bend_deg(world, 171);
        t.ragdoll.trunk_relax = 1.0f;
        world.apply_tuning(t);
        for (int f = 0; f < 60; ++f) world.step(1.0f / 60.0f, 1.0f);
        const float still_bent = trunk_bend_deg(world, 171); // asleep: nothing moves it by itself
        world.probe_ragdoll(171, p);
        const v070::PassStats s = v070::walk_line(world, 171, p.center[0] - 70.0f, p.center[1] + 8.0f, p.center[0] + 70.0f,
                                                  p.center[1] + 8.0f, 120.0f, 72.0f);
        for (int f = 0; f < 180; ++f) world.step(1.0f / 60.0f, 1.0f);
        const float after = trunk_bend_deg(world, 171);
        std::printf("asleep curled %.1f deg (still %.1f after the switch), walked through: %.1f deg, lowest %.1f in\n",
                    bent, still_bent, after, s.min_z);
        CHECK(bent > 20.0f);
        CHECK(std::fabs(still_bent - bent) < 3.0f);
        CHECK(after < 15.0f);
        CHECK(s.finite && s.min_z > -2.0f);
        world.shutdown();
    }
    { // Not stiff: a body dropped across a narrow bar folds over it about as far as without the relax.
        float bend[2] = {}, head_z[2] = {}, pelvis_z[2] = {};
        for (int k = 0; k < 2; ++k) {
            g_rig_rest = true;
            Rig rig;
            g_rig_rest = false;
            jr::PhysicsWorld world;
            std::string err;
            CHECK(world.init(err));
            jr::PhysicsTuning t = world.tuning();
            t.ragdoll.trunk_relax = k == 0 ? 0.0f : 1.0f;
            world.apply_tuning(t);
            const jr::BrushPlane floor_slab[6] = {
                { 1, 0, 0, 3000.0f}, {-1, 0, 0, 3000.0f}, {0, 1, 0, 3000.0f}, {0, -1, 0, 3000.0f}, {0, 0, 1, 0.0f}, {0, 0, -1, 32.0f},
            };
            const jr::BrushPlane ledge[6] = { // a bar 30 in high, 10 in wide
                { 1, 0, 0, 5.0f}, {-1, 0, 0, 5.0f}, {0, 1, 0, 200.0f}, {0, -1, 0, 200.0f}, {0, 0, 1, 30.0f}, {0, 0, -1, 0.0f},
            };
            JPH::TriangleList tris;
            jr::clip_brush_to_triangles(floor_slab, 6, tris);
            jr::clip_brush_to_triangles(ledge, 6, tris);
            CHECK(world.load_world_from_triangles(tris));
            std::vector<float> a;
            rig.body(JPH::Vec3(0.0f, 0.0f, 30.0f), 1.5708f, 7.0f, 0.0f, a); // on its back across the bar (pelvis on it)
            jr::KillEvent ev;
            ev.entity_index = 172;
            CHECK(world.spawn_ragdoll_for_test(172, reinterpret_cast<void*>(0x1172u), rig.desc, a.data(), ev, 1.0));
            for (int f = 0; f < 240; ++f) world.step(1.0f / 60.0f, 1.0f);
            bend[k] = trunk_bend_deg(world, 172);
            head_z[k] = part_pos(world, 172, 3).GetZ();
            pelvis_z[k] = part_pos(world, 172, 0).GetZ();
            world.shutdown();
        }
        std::printf("across a bar: trunk bend %.1f deg without the relax, %.1f with it; head z %.1f / %.1f, pelvis z %.1f / %.1f "
                    "(bar top 30)\n", bend[0], bend[1], head_z[0], head_z[1], pelvis_z[0], pelvis_z[1]);
        CHECK(head_z[1] < 24.0f);                  // the head hangs below the bar
        CHECK(head_z[1] < head_z[0] + 4.0f);       // about as low as a body without the relax
        CHECK(bend[1] > 0.6f * bend[0]);           // and the back gives way about as much
    }
    { // The model's rest pose comes from the studio bones: has_rest marks it; the trunk joints are the relaxing ones.
        g_rig_rest = true;
        Rig rig;
        g_rig_rest = false;
        std::vector<float> a;
        rig.run(0.0, JPH::Vec3::sZero(), a);
        jr::RagdollTemplate tmpl;
        CHECK(jr::build_ragdoll_template_from_desc(rig.desc, a.data(), tmpl));
        int relax = 0;
        for (const auto& pd : tmpl.parts) {
            if (pd.relax) {
                ++relax;
                CHECK(pd.kind == jr::LimbKind::Spine || pd.kind == jr::LimbKind::Head);
            }
        }
        CHECK(relax == 3); // pelvis->spine, spine->spine2, spine2->head
        Rig plain;
        jr::RagdollTemplate old_tmpl;
        CHECK(jr::build_ragdoll_template_from_desc(plain.desc, a.data(), old_tmpl));
        for (const auto& pd : old_tmpl.parts) CHECK(!pd.relax); // no rest pose known: v0.7.0's joints
    }
    { // Knockback and get-up are unchanged with the rest-pose trunk frames.
        g_rig_rest = true;
        const KnockRun r1 = simulate_flight(60.0f, 3.0f, 0.0f, true);
        const KnockRun r2 = simulate_flight(60.0f, 2.1f, 2.6f, true);
        g_rig_rest = false;
        report("rest frames: flying_land 3.0 s", r1);
        report("rest frames: wall_land turned", r2);
        for (const KnockRun* r : {&r1, &r2}) {
            CHECK(r->saw_knockback && r->released);
            CHECK(r->max_step < 7.0f);
            CHECK(r->max_kick < 1.5f);
            CHECK(r->release_step < 0.02f);
            CHECK(r->max_limb_error < 0.75f);
            CHECK(r->min_low > -3.0f && r->max_low < 8.0f);
            CHECK(r->hump < 7.0f);
        }
    }
    { // Config: clamped, NaN-safe.
        jr::PhysicsWorld world;
        std::string err;
        CHECK(world.init(err));
        jr::PhysicsTuning t;
        t.ragdoll.trunk_relax = 50.0f;
        world.apply_tuning(t);
        CHECK(world.tuning().ragdoll.trunk_relax == 3.0f);
        t.ragdoll.trunk_relax = std::nanf("");
        world.apply_tuning(t);
        CHECK(world.tuning().ragdoll.trunk_relax == 1.0f);
        world.shutdown();
    }
    { // Passive trunk bridge bones (Spine1, Neck, Clavicle) must unbend cleanly instead of staying baked to the death frame.
        jr::StudioModelDesc desc;
        desc.name = "models/test/vtmb_bridge.mdl";
        struct Spec { const char* name; int par; float px, py, pz; };
        const Spec specs[] = {
            {"Bip01",            -1,  0.0f, 0.0f,  0.0f},
            {"Bip01 Pelvis",      0,  0.0f, 0.0f, 38.0f},
            {"Bip01 Spine",       1,  0.0f, 0.0f,  4.0f},
            {"Bip01 Spine1",      2,  0.0f, 0.0f,  5.0f}, // passive bridge between Spine and Spine2
            {"Bip01 Spine2",      3,  0.0f, 0.0f,  6.0f},
            {"Bip01 Neck",        4,  0.0f, 0.0f,  6.0f}, // passive bridge between Spine2 and Head
            {"Bip01 Head",        5,  0.0f, 0.0f,  4.0f},
            {"Bip01 L Clavicle",  5,  0.0f, 2.0f,  0.0f}, // passive child of Neck
            {"Bip01 L UpperArm",  7,  0.0f, 5.0f,  0.0f},
            {"Bip01 R Thigh",     1,  0.0f,-4.0f, -2.0f},
        };
        for (const auto& s : specs) {
            jr::StudioBoneInfo bi(s.name, s.par);
            bi.has_rest = true;
            bi.rest_pos[0] = s.px; bi.rest_pos[1] = s.py; bi.rest_pos[2] = s.pz;
            bi.rest_quat[3] = 1.0f;
            desc.bones.push_back(bi);
        }
        const int nb = static_cast<int>(desc.bones.size());
        // Spawn lying on its side with Spine1 and Neck heavily kinked (0.6 rad ~= 34 deg each) in the death frame.
        std::vector<JPH::Vec3> wp(nb);
        std::vector<JPH::Quat> wq(nb);
        const JPH::Quat root_q = JPH::Quat::sRotation(JPH::Vec3::sAxisX(), 1.5708f);
        for (int i = 0; i < nb; ++i) {
            const auto& bi = desc.bones[static_cast<std::size_t>(i)];
            JPH::Quat lq = JPH::Quat::sIdentity();
            if (i == 3 || i == 5) lq = JPH::Quat::sRotation(JPH::Vec3::sAxisY(), 0.60f); // Spine1 & Neck bent at death!
            const JPH::Vec3 lp(bi.rest_pos[0], bi.rest_pos[1], bi.rest_pos[2]);
            if (bi.parent < 0) {
                wp[i] = JPH::Vec3(0.0f, 0.0f, 14.0f);
                wq[i] = root_q;
            } else {
                wp[i] = wp[bi.parent] + wq[bi.parent] * lp;
                wq[i] = (wq[bi.parent] * lq).Normalized();
            }
        }
        std::vector<float> bones(static_cast<std::size_t>(nb) * 12, 0.0f);
        for (int i = 0; i < nb; ++i) {
            jr::jolt_to_source_mat3x4(JPH::RVec3(wp[i] * jr::kSourceToJolt), wq[i], bones.data() + i * 12);
        }
        jr::RagdollTemplate tmpl;
        CHECK(jr::build_ragdoll_template_from_desc(desc, bones.data(), tmpl));
        CHECK(tmpl.trunk_bridges.size() == 2);  // Spine1 and Neck
        CHECK(tmpl.trunk_children.size() == 1); // L Clavicle

        jr::PhysicsWorld world;
        load_floor(world);
        jr::KillEvent ev;
        ev.entity_index = 173;
        CHECK(world.spawn_ragdoll_for_test(173, reinterpret_cast<void*>(0x1173u), desc, bones.data(), ev, 1.0));
        for (int f = 0; f < 180; ++f) world.step(1.0f / 60.0f, 1.0f);
        std::vector<float> drawn = bones;
        world.on_client_bones(173, 0xFFFFFFFFu, reinterpret_cast<void*>(0x1173u), nullptr, drawn.data(), nb, 4.0);
        // Check rendered Neck rotation relative to Spine2: must have relaxed far below the 34 deg death-frame kink.
        JPH::RVec3 p_s2, p_nk; JPH::Quat q_s2, q_nk;
        jr::source_mat3x4_to_jolt(drawn.data() + 4 * 12, p_s2, q_s2);
        jr::source_mat3x4_to_jolt(drawn.data() + 5 * 12, p_nk, q_nk);
        const JPH::Quat q_rel = (q_s2.Conjugated() * q_nk).Normalized();
        const float neck_deg = 2.0f * std::acos(std::clamp(std::fabs(q_rel.GetW()), 0.0f, 1.0f)) * 57.2958f;
        std::printf("passive bridge neck after relax: %.1f deg (started at 34.4 deg death kink)\n", neck_deg);
        CHECK(neck_deg < 10.0f);
        world.shutdown();
    }
}

// The player stands at `at` (feet), then moves to `to` at `speed` in/s.
void move_player(jr::PhysicsWorld& world, int idx, JPH::Vec3 at, JPH::Vec3 to, float speed, float& max_speed, float& min_z) {
    jr::PlayerProxy pl;
    pl.valid = true;
    pl.height = 72.0f;
    const float len = (to - at).Length();
    const int frames = std::max(1, static_cast<int>(len / speed * 60.0f + 0.5f));
    jr::RagdollProbe p;
    for (int f = 1; f <= frames; ++f) {
        const JPH::Vec3 o = at + (to - at) * (static_cast<float>(f) / static_cast<float>(frames));
        pl.origin[0] = o.GetX(); pl.origin[1] = o.GetY(); pl.origin[2] = 0.0f;
        world.set_player(pl);
        world.step(1.0f / 60.0f, 1.0f);
        if (world.probe_ragdoll(idx, p)) {
            max_speed = std::max(max_speed, p.max_speed);
            min_z = std::min(min_z, p.min_z);
        }
    }
}

// Bug 2: S then W right away nudges the body again (v0.7.0 kept it locked for up to 5 s while the player stood in it).
void test_quick_back_and_forth() {
    struct Result { float moved_w = 0.0f, max_speed = 0.0f, min_z = 1e30f; };
    auto run = [](bool step_back) {
        Rig rig;
        jr::PhysicsWorld world;
        load_floor(world);
        jr::PhysicsTuning t = world.tuning();
        t.corpse.player_push_distance = 8.0f;
        world.apply_tuning(t);
        CHECK(settle_corpse(world, rig, 175, JPH::Vec3::sZero()));
        jr::RagdollProbe p0;
        world.probe_ragdoll(175, p0);
        Result r;
        const float x = p0.center[0];
        // 1. Walk straight into the trunk and on: the allowance is used up, the player ends up wading in the body.
        JPH::Vec3 pos(x, p0.center[1] - 80.0f, 0.0f);
        const JPH::Vec3 deep(x, p0.center[1] + 20.0f, 0.0f); // (a heavy body is shoved some 20 in)
        move_player(world, 175, pos, deep, 120.0f, r.max_speed, r.min_z);
        pos = deep;
        jr::RagdollProbe p1;
        world.probe_ragdoll(175, p1);
        // 2. S: back off 20 in - or, as the control, just stand.
        const JPH::Vec3 back = step_back ? pos - JPH::Vec3(0.0f, 20.0f, 0.0f) : pos;
        if (step_back) move_player(world, 175, pos, back, 120.0f, r.max_speed, r.min_z);
        else for (int f = 0; f < 7; ++f) world.step(1.0f / 60.0f, 1.0f);
        jr::RagdollProbe p2;
        world.probe_ragdoll(175, p2);
        // 3. W at once: 30 in forward at a walk, then half a second to see where the body ends up.
        move_player(world, 175, back, back + JPH::Vec3(0.0f, 30.0f, 0.0f), 120.0f, r.max_speed, r.min_z);
        for (int f = 0; f < 30; ++f) world.step(1.0f / 60.0f, 1.0f);
        jr::RagdollProbe p3;
        world.probe_ragdoll(175, p3);
        r.moved_w = p3.center[1] - p2.center[1];
        std::printf("  %s: first shove moved the body %.1f in, the W stroke %.1f in (fastest part %.2f m/s, lowest %.1f in)\n",
                    step_back ? "S then W" : "stand then W (same direction)", p1.center[1] - p0.center[1], r.moved_w,
                    r.max_speed, r.min_z);
        world.shutdown();
        return r;
    };
    std::printf("quick back and forth (Bug 2):\n");
    const Result sw = run(true);
    const Result same = run(false);
    CHECK(sw.moved_w > same.moved_w + 1.5f); // a turn-back is a new stroke; standing a moment and walking on is not
    CHECK(sw.moved_w > 1.8f);      // the W right after S shoves the body again (v0.7.0: limbs only, the trunk waded through)
    CHECK(sw.max_speed < 6.0f);     // a walking push, not a kick
    CHECK(sw.min_z > -2.0f);        // never pressed into the floor
    { // Tapping S/W five times in a row: every W moves it, nothing explodes, and it is never thrown.
        Rig rig;
        jr::PhysicsWorld world;
        load_floor(world);
        CHECK(settle_corpse(world, rig, 176, JPH::Vec3::sZero()));
        jr::RagdollProbe p;
        world.probe_ragdoll(176, p);
        float max_speed = 0.0f, min_z = 1e30f;
        JPH::Vec3 pos(p.center[0], p.center[1] - 60.0f, 0.0f);
        int pushed = 0;
        for (int k = 0; k < 5; ++k) {
            world.probe_ragdoll(176, p);
            const float y0 = p.center[1];
            std::vector<std::array<float, 3>> was(static_cast<std::size_t>(p.parts));
            for (int pi = 0; pi < p.parts; ++pi) world.ragdoll_part_position(176, pi, was[static_cast<std::size_t>(pi)].data());
            const JPH::Vec3 in(pos.GetX(), p.center[1] - 4.0f, 0.0f); // W: up to the middle of the body
            move_player(world, 176, pos, in, 120.0f, max_speed, min_z);
            const JPH::Vec3 out(in.GetX(), in.GetY() - 16.0f, 0.0f); // S: a short step back
            move_player(world, 176, in, out, 120.0f, max_speed, min_z);
            pos = out;
            world.probe_ragdoll(176, p);
            float most = 0.0f;
            for (int pi = 0; pi < p.parts; ++pi) {
                float now[3];
                world.ragdoll_part_position(176, pi, now);
                const float* w = was[static_cast<std::size_t>(pi)].data();
                most = std::max(most, std::sqrt((now[0] - w[0]) * (now[0] - w[0]) + (now[1] - w[1]) * (now[1] - w[1]) +
                                                (now[2] - w[2]) * (now[2] - w[2])));
            }
            std::printf("  tap %d: body moved %.1f in, the part moved most %.1f in\n", k, p.center[1] - y0, most);
            // Every tap shows: something of the body is knocked along (a heavy one: a few centimetres at least).
            if (most > 1.2f) ++pushed;
        }
        world.probe_ragdoll(176, p);
        std::printf("  5 quick W/S taps: %d moved the body, fastest part %.2f m/s, lowest %.1f in\n", pushed, max_speed, min_z);
        CHECK(pushed >= 4);
        CHECK(max_speed < 6.0f);
        CHECK(min_z > -2.0f);
        CHECK(std::isfinite(p.center[0]) && std::isfinite(p.center[1]));
        world.shutdown();
    }
    { // Brief slow S reversal (8 in/s = 0.20 m/s for 0.1 s, even while standing slightly past COM) then W still unlocks!
        Rig rig;
        jr::PhysicsWorld world;
        load_floor(world);
        CHECK(settle_corpse(world, rig, 177, JPH::Vec3::sZero()));
        jr::RagdollProbe p0;
        world.probe_ragdoll(177, p0);
        float max_speed = 0.0f, min_z = 1e30f;
        // Exhaust shove allowance so player ends up wading past COM.
        const JPH::Vec3 start(p0.center[0], p0.center[1] - 80.0f, 0.0f);
        const JPH::Vec3 past(p0.center[0], p0.center[1] + 18.0f, 0.0f); // (a heavy body is shoved some 20 in)
        move_player(world, 177, start, past, 120.0f, max_speed, min_z);
        // Very brief slow S reversal (0.20 m/s = 7.9 in/s for ~0.12 s = 1 in back).
        const JPH::Vec3 tap_s = past - JPH::Vec3(0.0f, 1.0f, 0.0f);
        move_player(world, 177, past, tap_s, 8.0f, max_speed, min_z);
        jr::RagdollProbe p_before;
        world.probe_ragdoll(177, p_before);
        // Instant W forward.
        move_player(world, 177, tap_s, tap_s + JPH::Vec3(0.0f, 24.0f, 0.0f), 120.0f, max_speed, min_z);
        for (int f = 0; f < 30; ++f) world.step(1.0f / 60.0f, 1.0f);
        jr::RagdollProbe p_after;
        world.probe_ragdoll(177, p_after);
        const float moved = p_after.center[1] - p_before.center[1];
        std::printf("  brief slow S (0.20 m/s) then W: moved %.1f in (max %.2f m/s, min_z %.1f)\n", moved, max_speed, min_z);
        CHECK(moved > 1.5f);
        CHECK(max_speed < 6.0f && min_z > -2.0f);
        world.shutdown();
    }
}

// Bug 3: shots reach a corpse from a camera inside a prop's box, through grates, from a third-person camera behind a wall,
// and a corpse against a wall still visibly reacts.
void test_shots_reach_corpses() {
    Rig rig;
    { // The camera inside a door's / prop's box (v0.7.0: hit at distance 0, every shot missed).
        jr::PhysicsWorld world;
        load_floor(world);
        CHECK(settle_corpse(world, rig, 180, JPH::Vec3::sZero()));
        jr::RagdollProbe p;
        world.probe_ragdoll(180, p);
        const float origin[3] = {p.center[0] - 80.0f, p.center[1], 60.0f};
        const float dir[3] = {80.0f, 0.0f, p.center[2] - 60.0f};
        jr::KinematicPropDesc box; // a 48 in box around the shooter's eyes (a door frame, an awning, a big prop)
        box.entity_index = 400;
        box.origin[0] = origin[0]; box.origin[1] = origin[1]; box.origin[2] = 60.0f;
        for (int k = 0; k < 3; ++k) { box.mins[k] = -24.0f; box.maxs[k] = 24.0f; }
        world.sync_kinematic_props({box}, 1.0f / 60.0f);
        CHECK(world.kinematic_prop_count() == 1);
        jr::CorpseHit h;
        CHECK(world.hit_corpse_ray(origin, dir, 4096.0f, 25.0f, &h));
        CHECK(h.entity_index == 180);
        // The same box between the shooter and the body still shields it.
        box.origin[0] = p.center[0] - 40.0f; box.origin[2] = 30.0f;
        box.mins[0] = -2.0f; box.maxs[0] = 2.0f;
        world.sync_kinematic_props({box}, 1.0f / 60.0f);
        CHECK(!world.hit_corpse_ray(origin, dir, 4096.0f, 25.0f));
        const jr::ShotTrace& st = world.last_shot_trace();
        std::printf("shot from inside a prop box: hit; through a door: stopped at blocker %d (entity %d) after %.0f in\n",
                    st.blocker, st.blocker_entity, st.blocker_dist);
        CHECK(st.blocker == jr::ShotTrace::Prop && st.blocker_entity == 400);
        CHECK(st.blocker_dist > 30.0f && st.blocker_dist < 50.0f);
        world.shutdown();
    }
    { // Grates (fences, cages, vents) stop bodies but not bullets; walls and windows stop both.
        jr::PhysicsWorld world;
        std::string err;
        CHECK(world.init(err));
        const jr::BrushPlane floor_slab[6] = {
            { 1, 0, 0, 3000.0f}, {-1, 0, 0, 3000.0f}, {0, 1, 0, 3000.0f}, {0, -1, 0, 3000.0f}, {0, 0, 1, 0.0f}, {0, 0, -1, 32.0f},
        };
        const jr::BrushPlane grate[6] = { // a fence at x -42..-40
            { 1, 0, 0, -40.0f}, {-1, 0, 0, 42.0f}, {0, 1, 0, 200.0f}, {0, -1, 0, 200.0f}, {0, 0, 1, 100.0f}, {0, 0, -1, 0.0f},
        };
        JPH::TriangleList tris, grate_tris;
        jr::clip_brush_to_triangles(floor_slab, 6, tris);
        jr::clip_brush_to_triangles(grate, 6, grate_tris);
        for (auto& tr : grate_tris) tr.mMaterialIndex = jr::kMaterialShotThrough;
        JPH::TriangleList all = tris;
        all.insert(all.end(), grate_tris.begin(), grate_tris.end());
        CHECK(world.load_world_from_triangles(all));
        CHECK(settle_corpse(world, rig, 181, JPH::Vec3::sZero()));
        jr::RagdollProbe p;
        world.probe_ragdoll(181, p);
        const float origin[3] = {-120.0f, p.center[1], 50.0f};
        const float dir[3] = {p.center[0] + 120.0f, 0.0f, p.center[2] - 50.0f};
        jr::CorpseHit h;
        CHECK(world.hit_corpse_ray(origin, dir, 4096.0f, 25.0f, &h));
        CHECK(world.last_shot_trace().passed == 1);
        world.shutdown();
        // ... but a body still cannot pass the grate: a box thrown at it (in a world with nothing else in it) stops in front.
        jr::PhysicsWorld fence;
        CHECK(fence.init(err));
        CHECK(fence.load_world_from_triangles(all));
        const float box_start[3] = {0.0f, 60.0f, 20.0f};
        const float box_fwd[3] = {-1.0f, 0.0f, 0.0f};
        CHECK(fence.spawn_test_box(box_start, box_fwd, 250.0f));
        float box_min_x = 1e9f;
        for (int f = 0; f < 60; ++f) {
            fence.step(1.0f / 60.0f, 1.0f);
            std::vector<jr::DebugLine> lines;
            const float cam[3] = {0, 0, 64};
            fence.collect_debug_lines(cam, 1, lines);
            CHECK(lines.size() == 12);
            for (const auto& l : lines) box_min_x = std::min({box_min_x, l.x0, l.x1});
        }
        std::printf("grate: shot passed it and hit the corpse; a box thrown at it got no further than x %.1f (grate face at -40)\n", box_min_x);
        CHECK(box_min_x < -20.0f); // it really flew at the grate
        CHECK(box_min_x > -46.0f); // and stopped at it (a corner may touch into the 2 in fence; without it: x ~ -250)
        fence.shutdown();
        // The same brush as a plain wall (material 0) stops the shot.
        jr::PhysicsWorld walled;
        CHECK(walled.init(err));
        JPH::TriangleList wall_all = tris;
        jr::clip_brush_to_triangles(grate, 6, wall_all);
        CHECK(walled.load_world_from_triangles(wall_all));
        CHECK(settle_corpse(walled, rig, 182, JPH::Vec3::sZero()));
        CHECK(!walled.hit_corpse_ray(origin, dir, 4096.0f, 25.0f));
        CHECK(walled.last_shot_trace().blocker == jr::ShotTrace::World);
        walled.shutdown();
    }
    if (v070::kGame[0]) { // The hospital (sm_medical_1) has 10 grate brushes (contents 0x10000008): they come out marked.
        const std::string bsp = std::string(v070::kGame) + "\\Unofficial_Patch\\maps\\sm_medical_1.bsp";
        if (v070::exists(bsp)) {
            jr::MapCollisionOptions opt;
            opt.include_static_props = false;
            JPH::TriangleList tris;
            jr::MapCollisionInfo info;
            std::string summary;
            CHECK(jr::extract_map_collision_from_bsp_file(bsp.c_str(), opt, tris, info, summary));
            std::size_t grate = 0;
            for (const auto& tr : tris) if (tr.mMaterialIndex == jr::kMaterialShotThrough) ++grate;
            std::printf("sm_medical_1: %zu of %zu world triangles are grates (shots pass them)\n", grate, tris.size());
            CHECK(grate >= 60 && grate < tris.size() / 10);
            jr::PhysicsWorld world;
            std::string err;
            CHECK(world.init(err));
            CHECK(world.load_world_from_triangles(tris));
            world.shutdown();
        }
    }
    { // Third person: the camera stands behind a wall the player has its back to; the shot starts at the player.
        jr::PhysicsWorld world;
        load_floor(world);
        CHECK(settle_corpse(world, rig, 183, JPH::Vec3::sZero()));
        jr::RagdollProbe p;
        world.probe_ragdoll(183, p);
        jr::KinematicPropDesc wall; // between the camera (x -150) and the player (x -90)
        wall.entity_index = 401;
        wall.origin[0] = p.center[0] - 120.0f; wall.origin[1] = p.center[1]; wall.origin[2] = 60.0f;
        wall.mins[0] = -2.0f; wall.mins[1] = -80.0f; wall.mins[2] = -60.0f;
        wall.maxs[0] = 2.0f; wall.maxs[1] = 80.0f; wall.maxs[2] = 60.0f;
        world.sync_kinematic_props({wall}, 1.0f / 60.0f);
        jr::CorpseAttack shot;
        shot.kind = jr::HitKind::Bullet;
        shot.origin[0] = p.center[0] - 150.0f; shot.origin[1] = p.center[1]; shot.origin[2] = 80.0f;
        shot.dir[0] = 150.0f; shot.dir[1] = 0.0f; shot.dir[2] = p.center[2] - 80.0f;
        CHECK(world.corpse_attack(shot) == 0); // from the camera: the wall behind the player is in the way
        const float fl = std::sqrt(150.0f * 150.0f + (p.center[2] - 80.0f) * (p.center[2] - 80.0f));
        const float t_eye = 60.0f; // the player's eyes lie on the camera ray, 60 in ahead of the camera
        shot.has_shooter_eye = true;
        shot.shooter_eye[0] = shot.origin[0] + shot.dir[0] / fl * t_eye;
        shot.shooter_eye[1] = shot.origin[1];
        shot.shooter_eye[2] = shot.origin[2] + shot.dir[2] / fl * t_eye;
        CHECK(world.corpse_attack(shot) == 1);
        // A camera beside the player (first person) is unchanged: the eye at the camera adds nothing.
        jr::CorpseAttack fp = shot;
        std::memcpy(fp.shooter_eye, fp.origin, sizeof(fp.origin));
        CHECK(world.corpse_attack(fp) == 0);
        world.shutdown();
    }
    { // A corpse lying against a wall, shot towards the wall: it still visibly jolts (v0.7.0 pressed it into the wall).
        jr::PhysicsWorld world;
        load_floor(world);
        CHECK(settle_corpse(world, rig, 184, JPH::Vec3::sZero()));
        jr::RagdollProbe p;
        world.probe_ragdoll(184, p);
        // The body lies along x; the wall runs along its +y side, touching the arm on that side.
        float max_y = -1e9f;
        int near_part = 0;
        for (int pi = 0; pi < p.parts; ++pi) {
            const JPH::Vec3 q = part_pos(world, 184, pi);
            if (q.GetY() > max_y) { max_y = q.GetY(); near_part = pi; }
        }
        jr::KinematicPropDesc wall;
        wall.entity_index = 402;
        wall.origin[0] = p.center[0]; wall.origin[1] = max_y + 5.0f; wall.origin[2] = 40.0f;
        wall.mins[0] = -80.0f; wall.mins[1] = -2.0f; wall.mins[2] = -40.0f;
        wall.maxs[0] = 80.0f; wall.maxs[1] = 2.0f; wall.maxs[2] = 40.0f;
        world.sync_kinematic_props({wall}, 1.0f / 60.0f);
        for (int f = 0; f < 30; ++f) world.step(1.0f / 60.0f, 1.0f);
        const JPH::Vec3 target = part_pos(world, 184, near_part);
        // A standing shooter on the open side aims down at the arm next to the wall: the push goes into the wall.
        const float origin[3] = {target.GetX(), target.GetY() - 12.0f, 60.0f};
        const float dir[3] = {0.0f, 12.0f, target.GetZ() - 60.0f};
        jr::CorpseHit h;
        CHECK(world.hit_corpse_ray(origin, dir, 4096.0f, 55.0f, &h));
        CHECK(h.part == near_part);
        const JPH::Vec3 before = part_pos(world, 184, h.part);
        float moved = 0.0f;
        for (int f = 0; f < 15; ++f) {
            world.step(1.0f / 60.0f, 1.0f);
            moved = std::max(moved, (part_pos(world, 184, h.part) - before).Length());
        }
        world.probe_ragdoll(184, p);
        std::printf("shot into a body against a wall: part %d moved up to %.2f in within 0.25 s, lowest %.1f in\n", h.part, moved, p.min_z);
        CHECK(moved > 4.0f); // v0.7.0 (pushed straight into the wall): 1.4 in
        CHECK(p.min_z > -2.0f);
        world.shutdown();
    }
}

} // namespace v071

// ---- v0.7.2: limbs (real VTMB skeletons from the game's packs) ----
namespace v072 {

using v070::kGame;
bool g_trace = false; // offline_tests.exe trace: per-frame joint angles of the kick tests
constexpr float kRad = 3.14159265f / 180.0f;

struct RealModel {
    jr::StudioModelDesc desc;
    std::vector<std::uint8_t> buf;
    int nb = 0;
    int bone(const char* name) const {
        for (int i = 0; i < nb; ++i) {
            if (desc.bones[static_cast<std::size_t>(i)].name == name) return i;
        }
        return -1;
    }
};

bool load_real(jr::DiskGameFiles& files, const std::string& path, RealModel& m) {
    if (!files.read(path, m.buf) || m.buf.size() < 0x110) return false;
    if (!jr::read_studio_model_desc(m.buf.data(), m.desc)) return false;
    m.nb = static_cast<int>(m.desc.bones.size());
    for (const auto& b : m.desc.bones) {
        if (!b.has_rest) return false;
    }
    return true;
}

// World matrices (Source units) of the model's rest pose with extra turns on some bones (applied in the bone's own frame
// after its rest rotation), the whole body turned by root_rot about the model origin and moved by root_pos.
std::vector<float> pose(const RealModel& m, const std::vector<std::pair<int, JPH::Quat>>& turns, JPH::Quat root_rot,
                        JPH::Vec3 root_pos) {
    std::vector<JPH::Vec3> wp(static_cast<std::size_t>(m.nb));
    std::vector<JPH::Quat> wq(static_cast<std::size_t>(m.nb));
    std::vector<float> out(static_cast<std::size_t>(m.nb) * 12, 0.0f);
    for (int i = 0; i < m.nb; ++i) {
        const auto& b = m.desc.bones[static_cast<std::size_t>(i)];
        const JPH::Vec3 lp(b.rest_pos[0], b.rest_pos[1], b.rest_pos[2]);
        JPH::Quat lq = JPH::Quat(b.rest_quat[0], b.rest_quat[1], b.rest_quat[2], b.rest_quat[3]).Normalized();
        for (const auto& t : turns) {
            if (t.first == i) lq = (lq * t.second).Normalized();
        }
        if (b.parent < 0) {
            wp[static_cast<std::size_t>(i)] = root_pos + root_rot * lp;
            wq[static_cast<std::size_t>(i)] = (root_rot * lq).Normalized();
        } else {
            wp[static_cast<std::size_t>(i)] = wp[static_cast<std::size_t>(b.parent)] + wq[static_cast<std::size_t>(b.parent)] * lp;
            wq[static_cast<std::size_t>(i)] = (wq[static_cast<std::size_t>(b.parent)] * lq).Normalized();
        }
        jr::jolt_to_source_mat3x4(JPH::RVec3(wp[static_cast<std::size_t>(i)] * jr::kSourceToJolt), wq[static_cast<std::size_t>(i)],
                                  out.data() + i * 12);
    }
    return out;
}

jr::BoneTRS trs(const std::vector<float>& bones, int b) { return jr::trs_from_mat3x4(bones.data() + b * 12); }

// Bend of a Bip01 hinge (elbow: upper arm -> forearm, knee: thigh -> calf), degrees: > 0 bent, < 0 bent backwards. `off`:
// how far the lower bone is turned any other way (sideways or twisted), degrees.
// v0.8.0: `side` alone: the sideways bend (about the bone's Y), without the turn about the bone (X, the forearm's own twist).
float hinge_flex(const std::vector<float>& bones, int upper, int lower, float* off = nullptr, float* side = nullptr) {
    JPH::Quat rel = (trs(bones, upper).rot.Conjugated() * trs(bones, lower).rot).Normalized();
    if (rel.GetW() < 0.0f) rel = -rel;
    if (off) {
        const float s = std::sqrt(rel.GetX() * rel.GetX() + rel.GetY() * rel.GetY());
        *off = 2.0f * std::asin(std::min(1.0f, s)) / kRad;
    }
    // The lower bone's axis (X) seen from the upper bone: the hinge swings it in the XY plane; out of that plane is sideways.
    if (side) *side = std::asin(std::min(1.0f, std::fabs(rel.RotateAxisX().GetZ()))) / kRad;
    return -2.0f * std::atan2(rel.GetZ(), rel.GetW()) / kRad;
}

// How far a child bone sits from where its parent's frame puts it (inches): 0 = the skeleton is in one piece there.
float joint_gap(const std::vector<float>& bones, const RealModel& m, int child) {
    const int par = m.desc.bones[static_cast<std::size_t>(child)].parent;
    const auto& b = m.desc.bones[static_cast<std::size_t>(child)];
    const jr::BoneTRS p = trs(bones, par), c = trs(bones, child);
    const JPH::Vec3 want = p.pos + p.rot * JPH::Vec3(b.rest_pos[0], b.rest_pos[1], b.rest_pos[2]);
    return (c.pos - want).Length();
}

int part_of(const RealModel& m, const char* bone) {
    jr::RagdollTemplate t;
    std::vector<float> b = pose(m, {}, JPH::Quat::sIdentity(), JPH::Vec3::sZero());
    if (!jr::build_ragdoll_template_from_desc(m.desc, b.data(), t)) return -1;
    const int sb = m.bone(bone);
    return sb >= 0 ? t.bone_to_part[static_cast<std::size_t>(sb)] : -1;
}

std::vector<float> draw(jr::PhysicsWorld& w, int idx, const std::vector<float>& like, int nb, double now) {
    std::vector<float> d = like;
    w.on_client_bones(idx, 0xFFFFFFFFu, reinterpret_cast<void*>(static_cast<std::uintptr_t>(0x7200u + idx)), nullptr, d.data(), nb, now);
    return d;
}

// Over the whole run (the frames right after the kick overshoot a little: a limit is a stiff spring, not a wall) and once
// it has settled (the last 12 frames).
struct KickRun {
    float min_flex = 1e9f, max_flex = -1e9f, max_off = 0.0f, max_gap = 0.0f;
    float end_min_flex = 1e9f, end_max_flex = -1e9f, end_off = 0.0f;
    float max_side = 0.0f, end_side = 0.0f; // v0.8.0: sideways bend only (off = sideways + twist)
    bool finite = true;
};

// Free fall (no world: gravity moves every part alike), standing in the rest pose; the joint is bent by an equal and
// opposite pair of impulses on its lower and upper bone (a lone kick mostly swings the whole limb at the hip / shoulder).

// v0.8.0: v0.7.2's forearm reached to the fingertips (its center ~9 in from the elbow); the forearm now ends at the wrist
// (center ~4 in) and the hand is a body of its own (~13 in). A kick on "the forearm" pushes the same point as before: half
// of it on the forearm, half on its hand (with a hand; without one the forearm gets all of it).
bool hand_of(jr::PhysicsWorld& world, int idx, const RealModel& m, int lower_bone, int& part) {
    for (int b = 0; b < m.nb; ++b) {
        if (m.desc.bones[static_cast<std::size_t>(b)].parent != lower_bone) continue;
        part = world.part_for_bone_for_test(idx, b);
        if (part >= 0) return true;
    }
    return false;
}

void push_lower_arm(jr::PhysicsWorld& world, int idx, const RealModel& m, int lower_bone, JPH::Vec3 impulse) {
    int hand = -1;
    const float k = hand_of(world, idx, m, lower_bone, hand) ? 0.5f : 1.0f;
    const float i[3] = {k * impulse.GetX(), k * impulse.GetY(), k * impulse.GetZ()};
    world.push_part_for_test(idx, world.part_for_bone_for_test(idx, lower_bone), i);
    if (hand >= 0) world.push_part_for_test(idx, hand, i);
}

KickRun kick_hinge(const RealModel& m, bool anatomical, const char* upper, const char* lower, JPH::Vec3 impulse,
                   const std::vector<float>* template_pose = nullptr) {
    KickRun k;
    jr::PhysicsWorld world;
    std::string err;
    CHECK(world.init(err));
    jr::PhysicsTuning t = world.tuning();
    t.ragdoll.anatomical_limbs = anatomical;
    world.apply_tuning(t);
    const std::vector<float> bones = pose(m, {}, JPH::Quat::sIdentity(), JPH::Vec3(0.0f, 0.0f, 3000.0f));
    jr::KillEvent ev;
    ev.entity_index = 301;
    CHECK(world.spawn_ragdoll_for_test(301, reinterpret_cast<void*>(0x7301u), m.desc, bones.data(), ev, 1.0, jr::RagdollMode::Dead,
                                       jr::KnockbackKind::Flight, nullptr, template_pose ? template_pose->data() : nullptr));
    const int ub = m.bone(upper), lb = m.bone(lower);
    const float imp[3] = {impulse.GetX(), impulse.GetY(), impulse.GetZ()};
    const float opp[3] = {-impulse.GetX(), -impulse.GetY(), -impulse.GetZ()};
    (void)imp;
    CHECK(world.part_for_bone_for_test(301, lb) >= 0);
    push_lower_arm(world, 301, m, lb, impulse);
    CHECK(world.push_part_for_test(301, world.part_for_bone_for_test(301, ub), opp));
    for (int f = 0; f < 45; ++f) {
        world.step(1.0f / 60.0f, 1.0f);
        const std::vector<float> d = draw(world, 301, bones, m.nb, 1.0 + f / 60.0);
        float off = 0.0f, side = 0.0f;
        const float flex = hinge_flex(d, ub, lb, &off, &side);
        k.finite = k.finite && std::isfinite(flex);
        k.min_flex = std::min(k.min_flex, flex);
        k.max_flex = std::max(k.max_flex, flex);
        k.max_off = std::max(k.max_off, off);
        k.max_side = std::max(k.max_side, side);
        k.max_gap = std::max(k.max_gap, joint_gap(d, m, lb));
        if (f >= 33) {
            k.end_min_flex = std::min(k.end_min_flex, flex);
            k.end_max_flex = std::max(k.end_max_flex, flex);
            k.end_off = std::max(k.end_off, off);
            k.end_side = std::max(k.end_side, side);
        }
        if (g_trace && f % 3 == 0) {
            const JPH::Quat rel = (trs(d, ub).rot.Conjugated() * trs(d, lb).rot).Normalized();
            float tyz[3] = {}, lim[4] = {};
            world.joint_state_for_test(301, world.part_for_bone_for_test(301, lb), tyz, lim);
            std::printf("   f%02d flex %.1f off %.1f rel(%.3f %.3f %.3f %.3f) gap %.2f | jolt twist %.1f swingY %.1f swingZ %.1f "
                        "(limits %.1f %.1f %.1f)\n", f, flex, off, rel.GetX(), rel.GetY(), rel.GetZ(), rel.GetW(),
                        joint_gap(d, m, lb), tyz[0], tyz[1], tyz[2], lim[0], lim[1], lim[2]);
        }
    }
    world.shutdown();
    return k;
}

void test_joint_directions(const RealModel& m) {
    // Standing guard faces -Y: a knee bends when the calf swings back (+Y), an elbow when the forearm swings forward (-Y).
    struct Case { const char* name; const char* upper; const char* lower; JPH::Vec3 bend; float mass; float max_ok; };
    const Case cases[] = {
        {"left knee",   "Bip01 L Thigh",    "Bip01 L Calf",    JPH::Vec3(0.0f, 1.0f, 0.0f), 5.0f, 140.0f},
        {"right knee",  "Bip01 R Thigh",    "Bip01 R Calf",    JPH::Vec3(0.0f, 1.0f, 0.0f), 5.0f, 140.0f},
        {"left elbow",  "Bip01 L UpperArm", "Bip01 L Forearm", JPH::Vec3(0.0f, -1.0f, 0.3f), 2.5f, 145.0f},
        {"right elbow", "Bip01 R UpperArm", "Bip01 R Forearm", JPH::Vec3(0.0f, -1.0f, 0.3f), 2.5f, 145.0f},
    };
    for (const Case& c : cases) {
        const JPH::Vec3 dir = c.bend.Normalized();
        const KickRun back_new = kick_hinge(m, true, c.upper, c.lower, -dir * (c.mass * 7.0f));
        const KickRun bend_new = kick_hinge(m, true, c.upper, c.lower, dir * (c.mass * 7.0f));
        const JPH::Vec3 side = dir.Cross(JPH::Vec3::sAxisZ()).Normalized();
        const KickRun side_new = kick_hinge(m, true, c.upper, c.lower, side * (c.mass * 6.0f));
        const KickRun back_old = kick_hinge(m, false, c.upper, c.lower, -dir * (c.mass * 7.0f));
        const KickRun side_old = kick_hinge(m, false, c.upper, c.lower, side * (c.mass * 6.0f));
        std::printf("%s: bent backwards v0.7.1 %.1f deg (settles %.1f, off-axis %.1f), v0.7.2 %.1f deg (settles %.1f); bent the right "
                    "way v0.7.2 up to %.1f deg; sideways off-axis v0.7.1 %.1f deg (settles %.1f), v0.7.2 %.1f deg (settles %.1f); "
                    "joint gap %.2f in\n", c.name, back_old.min_flex, back_old.end_min_flex, back_old.max_off, back_new.min_flex,
                    back_new.end_min_flex, bend_new.max_flex, side_old.max_off, side_old.end_off, side_new.max_off,
                    side_new.end_off, std::max(bend_new.max_gap, back_new.max_gap));
        CHECK(back_new.finite && bend_new.finite && side_new.finite);
        CHECK(back_new.end_min_flex > -5.0f);             // never stays bent backwards
        CHECK(back_new.min_flex > -15.0f);                // (only a brief give under a violent kick)
        CHECK(back_old.min_flex < -20.0f || back_old.max_off > 20.0f); // v0.7.1 had no such stop
        CHECK(bend_new.max_flex > 60.0f);                 // bends freely the right way (not stiff)
        CHECK(bend_new.max_flex < c.max_ok + 6.0f);       // but never folds shut
        // A hinge: little sideways give (6 deg elbow, 4 deg knee). v0.8.0: the lower bone's own turn (twist: 15 deg at the
        // elbow) is counted apart: a sideways kick on forearm and hand turns the forearm to that limit (the hand hangs off
        // its axis).
        std::printf("%s: sideways kick v0.8.0: sideways bend %.1f deg (settles %.1f), with its own turn %.1f (settles %.1f)\n",
                    c.name, side_new.max_side, side_new.end_side, side_new.max_off, side_new.end_off);
        CHECK(side_new.end_side < 9.0f && side_new.max_side < 16.0f);
        CHECK(side_new.end_off < 22.0f && side_new.max_off < 34.0f);
        CHECK(side_new.max_off < side_old.max_off);
        CHECK(std::max(bend_new.max_gap, back_new.max_gap) < 0.8f);
    }
}

// Screenshot 1: the first guard of the model died crouched (knees and elbows bent 120 deg); its template is shared with every
// later guard. A guard that dies straight and is then pushed around on the floor.
struct FoldRun {
    float min_knee = 1e9f, max_knee = -1e9f, min_elbow = 1e9f, max_elbow = -1e9f;
    float max_gap = 0.0f, hand_gap = 0.0f, foot_gap = 0.0f, min_z = 1e9f, max_speed = 0.0f, min_elbow_axis = 1e9f;
    bool finite = true;
};

FoldRun push_around(const RealModel& m, bool anatomical) {
    FoldRun r;
    jr::PhysicsWorld world;
    load_floor(world);
    jr::PhysicsTuning t = world.tuning();
    t.ragdoll.anatomical_limbs = anatomical;
    world.apply_tuning(t);
    const int lt = m.bone("Bip01 L Thigh"), lc = m.bone("Bip01 L Calf"), rt = m.bone("Bip01 R Thigh"), rc = m.bone("Bip01 R Calf");
    const int lu = m.bone("Bip01 L UpperArm"), lf = m.bone("Bip01 L Forearm"), ru = m.bone("Bip01 R UpperArm"), rf = m.bone("Bip01 R Forearm");
    const int lh = m.bone("Bip01 L Hand"), rh = m.bone("Bip01 R Hand"), lfo = m.bone("Bip01 L Foot"), rfo = m.bone("Bip01 R Foot");
    const int pelvis = m.bone("Bip01 Pelvis"), s2 = m.bone("Bip01 Spine2"), neck = m.bone("Bip01 Neck");
    const JPH::Quat bend = JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), -120.0f * kRad);
    const std::vector<float> crouched = pose(m, {{lc, bend}, {rc, bend}, {lf, bend}, {rf, bend}}, JPH::Quat::sIdentity(), JPH::Vec3::sZero());
    // Face down, straight, just above the floor (standing +Z becomes -Y, the front -Y becomes the floor side).
    const std::vector<float> prone = pose(m, {}, JPH::Quat::sRotation(JPH::Vec3::sAxisX(), 90.0f * kRad), JPH::Vec3(0.0f, 0.0f, 8.0f));
    jr::KillEvent ev;
    ev.entity_index = 310;
    CHECK(world.spawn_ragdoll_for_test(310, reinterpret_cast<void*>(0x7310u), m.desc, prone.data(), ev, 1.0,
                                       jr::RagdollMode::Dead, jr::KnockbackKind::Flight, nullptr, crouched.data()));
    double now = 1.0;
    int frame = 0;
    auto sample = [&]() {
        const std::vector<float> d = draw(world, 310, prone, m.nb, now);
        for (int k = 0; k < 2; ++k) {
            const float knee = hinge_flex(d, k ? rt : lt, k ? rc : lc);
            const float elbow = hinge_flex(d, k ? ru : lu, k ? rf : lf);
            r.finite = r.finite && std::isfinite(knee) && std::isfinite(elbow);
            r.min_knee = std::min(r.min_knee, knee);
            r.max_knee = std::max(r.max_knee, knee);
            r.min_elbow = std::min(r.min_elbow, elbow);
            r.max_elbow = std::max(r.max_elbow, elbow);
            for (int b : {k ? rc : lc, k ? rf : lf}) r.max_gap = std::max(r.max_gap, joint_gap(d, m, b));
            r.hand_gap = std::max(r.hand_gap, joint_gap(d, m, k ? rh : lh));
            if (g_trace && anatomical && (joint_gap(d, m, k ? rf : lf) > 0.8f || joint_gap(d, m, k ? rh : lh) > 0.8f ||
                                          joint_gap(d, m, k ? rc : lc) > 0.8f)) {
                std::printf("   trace frame %d side %d: knee gap %.2f elbow gap %.2f wrist gap %.2f\n", frame, k,
                            joint_gap(d, m, k ? rc : lc), joint_gap(d, m, k ? rf : lf), joint_gap(d, m, k ? rh : lh));
            }
            r.foot_gap = std::max(r.foot_gap, joint_gap(d, m, k ? rfo : lfo));
            // The elbow never ends up inside the trunk: its distance from the pelvis -> chest -> neck line.
            const JPH::Vec3 e = trs(d, k ? rf : lf).pos;
            float best = 1e9f;
            const int line[3] = {pelvis, s2, neck};
            for (int sgm = 0; sgm < 2; ++sgm) {
                const JPH::Vec3 a = trs(d, line[sgm]).pos, b = trs(d, line[sgm + 1]).pos;
                const JPH::Vec3 ab = b - a;
                const float tt = std::clamp((e - a).Dot(ab) / std::max(1e-4f, ab.LengthSq()), 0.0f, 1.0f);
                best = std::min(best, (e - (a + ab * tt)).Length());
            }
            r.min_elbow_axis = std::min(r.min_elbow_axis, best);
        }
        jr::RagdollProbe p;
        if (world.probe_ragdoll(310, p)) {
            r.min_z = std::min(r.min_z, p.min_z);
            r.max_speed = std::max(r.max_speed, p.max_speed);
        }
    };
    auto run = [&](int frames) {
        for (int f = 0; f < frames; ++f) {
            world.step(1.0f / 60.0f, 1.0f);
            now += 1.0 / 60.0;
            if ((++frame % 3) == 0) sample();
        }
    };
    run(90);
    if (g_trace && anatomical) std::printf("   trace frame %d: walking starts\n", frame);
    jr::RagdollProbe p0;
    world.probe_ragdoll(310, p0);
    // Walk through the legs, the arms and the trunk, back and forth, quickly and slowly; turn round (S, W) in the body.
    jr::PlayerProxy pl;
    pl.valid = true;
    pl.height = 72.0f;
    for (int pass = 0; pass < 8; ++pass) {
        jr::RagdollProbe p;
        world.probe_ragdoll(310, p);
        const float across = (pass % 4 - 1.5f) * 14.0f;     // legs, hips, chest, arms
        const float x0 = p.center[0] + (pass % 2 ? 60.0f : -60.0f), x1 = p.center[0] + (pass % 2 ? -60.0f : 60.0f);
        const float speed = (pass % 3 == 0) ? 60.0f : 150.0f;
        const int frames = static_cast<int>(120.0f / speed * 60.0f);
        for (int f = 0; f <= frames; ++f) {
            const float tt = static_cast<float>(f) / static_cast<float>(frames);
            pl.origin[0] = x0 + (x1 - x0) * tt;
            pl.origin[1] = p.center[1] + across;
            pl.origin[2] = 0.0f;
            world.set_player(pl);
            run(1);
        }
        if (pass == 5) { // a quick S, W in the body
            for (int f = 0; f < 20; ++f) { pl.origin[0] += (f < 10 ? -3.0f : 3.0f); world.set_player(pl); run(1); }
        }
        pl.valid = false;
        world.set_player(pl);
        run(20);
        pl.valid = true;
    }
    // Shots at the calves and forearms from above.
    for (int k = 0; k < 6; ++k) {
        const int part = world.part_for_bone_for_test(310, m.bone((k % 4 == 0) ? "Bip01 L Calf" : (k % 4 == 1) ? "Bip01 R Forearm" : (k % 4 == 2) ? "Bip01 R Calf" : "Bip01 L Forearm"));
        float target[3];
        world.ragdoll_part_position(310, part, target);
        const float origin[3] = {target[0] + ((k % 2) ? 50.0f : -50.0f), target[1] + 20.0f, target[2] + 60.0f};
        const float dir[3] = {target[0] - origin[0], target[1] - origin[1], target[2] - origin[2]};
        jr::CorpseHit diag_hit;
        world.hit_corpse_ray(origin, dir, 4096.0f, 30.0f, &diag_hit);
        if (g_trace && anatomical) std::printf("   trace frame %d shot %d aimed part %d hit part %d\n", frame, k, part, diag_hit.part);
        run(25);
    }
    run(120);
    world.shutdown();
    return r;
}

void test_push_around_no_fold(const RealModel& m) {
    const FoldRun old_way = push_around(m, false);
    const FoldRun fixed = push_around(m, true);
    for (const FoldRun* r : {&old_way, &fixed}) {
        std::printf("pushed about (template from a crouched death) %s: knees %.1f..%.1f deg, elbows %.1f..%.1f deg, joint gap %.2f in, "
                    "hand %.3f / foot %.3f in, elbow from the trunk line >= %.1f in, lowest %.1f in, fastest %.2f m/s\n",
                    r == &old_way ? "v0.7.1" : "v0.7.2", r->min_knee, r->max_knee, r->min_elbow, r->max_elbow, r->max_gap,
                    r->hand_gap, r->foot_gap, r->min_elbow_axis, r->min_z, r->max_speed);
    }
    // The bug: v0.7.1's joints are centred on the crouched first death. The knees can never straighten (or, bent far, fold).
    CHECK(old_way.min_knee > 40.0f || old_way.max_knee > 150.0f);
    // Folding: the same template, the calf bent hard against the thigh.
    const std::vector<float> crouched = pose(m, {{m.bone("Bip01 L Calf"), JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), -135.0f * kRad)},
                                                 {m.bone("Bip01 R Calf"), JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), -135.0f * kRad)}},
                                             JPH::Quat::sIdentity(), JPH::Vec3::sZero());
    const KickRun fold_old = kick_hinge(m, false, "Bip01 L Thigh", "Bip01 L Calf", JPH::Vec3(0.0f, 50.0f, 0.0f), &crouched);
    const KickRun fold_new = kick_hinge(m, true, "Bip01 L Thigh", "Bip01 L Calf", JPH::Vec3(0.0f, 50.0f, 0.0f), &crouched);
    std::printf("knee bent hard, template from a crouched death: v0.7.1 folds to %.1f deg, v0.7.2 stops at %.1f deg (settles %.1f)\n",
                fold_old.max_flex, fold_new.max_flex, fold_new.end_max_flex);
    CHECK(fold_old.max_flex > fold_new.max_flex);
    CHECK(fold_new.max_flex < 146.0f && fold_new.end_max_flex < 141.0f);
    CHECK(fixed.finite);
    CHECK(fixed.max_knee < 146.0f && fixed.max_elbow < 151.0f);   // never folded shut
    CHECK(fixed.min_knee > -10.0f && fixed.min_elbow > -10.0f);   // never bent backwards
    CHECK(fixed.max_gap < 1.0f);                                  // knees and elbows stay joined (a shot: < 1 in for a moment)
    CHECK(fixed.hand_gap < 1.0f && fixed.foot_gap < 0.01f);       // hands (v0.8.0: a wrist joint) and feet never come off
    CHECK(fixed.min_z > -2.0f);                                   // nothing through the floor
    CHECK(fixed.min_elbow_axis > 3.0f);                           // the arms stay out of the trunk
    CHECK(fixed.max_speed < 9.5f);
}

// Bug 2: the kill came in a pass that built only the hitbox bones (and their parents). Fingers, toes and the limb helper
// bones still held a frame from 40 inches back (the NPC walked on since its low-detail model last built them).
void test_stale_fingers_and_toes(const RealModel& m) {
    std::vector<int> hb_mask(static_cast<std::size_t>(m.nb), 0);
    for (const auto& hb : m.desc.hitboxes) {
        for (int b = hb.bone; b >= 0; b = m.desc.bones[static_cast<std::size_t>(b)].parent) hb_mask[static_cast<std::size_t>(b)] = 1;
    }
    std::vector<std::uint32_t> bits((static_cast<std::size_t>(m.nb) + 31) / 32, 0u);
    for (int b = 0; b < m.nb; ++b) {
        if (hb_mask[static_cast<std::size_t>(b)]) bits[static_cast<std::size_t>(b >> 5)] |= 1u << (b & 31);
    }
    // A slight fist in the animation, so a rest-pose stand-in would also be told apart.
    std::vector<std::pair<int, JPH::Quat>> fist;
    for (int b = 0; b < m.nb; ++b) {
        if (m.desc.bones[static_cast<std::size_t>(b)].name.find("Finger") != std::string::npos) {
            fist.push_back({b, JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), 25.0f * kRad)});
        }
    }
    const JPH::Quat lying = JPH::Quat::sRotation(JPH::Vec3::sAxisX(), -90.0f * kRad);
    const std::vector<float> back = pose(m, fist, lying, JPH::Vec3(-40.0f, 0.0f, 8.0f));
    const std::vector<float> now = pose(m, fist, lying, JPH::Vec3(0.0f, 0.0f, 8.0f));
    std::vector<float> stale = now;
    for (int b = 0; b < m.nb; ++b) {
        if (!hb_mask[static_cast<std::size_t>(b)]) std::memcpy(stale.data() + b * 12, back.data() + b * 12, 12 * sizeof(float));
    }
    const std::vector<float> rest_hands = pose(m, {}, lying, JPH::Vec3(0.0f, 0.0f, 8.0f));
    std::vector<int> ends;
    for (int b = 0; b < m.nb; ++b) {
        if (!hb_mask[static_cast<std::size_t>(b)] && m.desc.bones[static_cast<std::size_t>(b)].parent >= 0) ends.push_back(b);
    }
    // Largest error of a passive bone against `want`, relative to its parent (inches and degrees).
    // The limb helpers (Elbow) turn with their joint on purpose: compared at spawn only.
    auto error = [&](const std::vector<float>& d, const std::vector<float>& want, float& deg, bool helpers = true) {
        float worst = 0.0f;
        deg = 0.0f;
        for (int b : ends) {
            const std::string& n = m.desc.bones[static_cast<std::size_t>(b)].name;
            if (!helpers && (n.find("Elbow") != std::string::npos || n.find("Knee") != std::string::npos ||
                             n.find("Wrist") != std::string::npos)) continue;
            const int par = m.desc.bones[static_cast<std::size_t>(b)].parent;
            const jr::BoneTRS ld = jr::trs_local(trs(d, par), trs(d, b)), lw = jr::trs_local(trs(want, par), trs(want, b));
            worst = std::max(worst, (ld.pos - lw.pos).Length());
            const JPH::Quat q = (ld.rot.Conjugated() * lw.rot).Normalized();
            deg = std::max(deg, 2.0f * std::acos(std::clamp(std::fabs(q.GetW()), 0.0f, 1.0f)) / kRad);
        }
        return worst;
    };
    const int lh = m.bone("Bip01 L Hand"), lfi = m.bone("Bip01 L Finger1"), lfo = m.bone("Bip01 L Foot"), lto = m.bone("Bip01 L Toe0");
    float results[3] = {}, degs[3] = {}, palm[3] = {}, foot[3] = {};
    for (int k = 0; k < 3; ++k) { // 0: v0.7.1 (every matrix taken as built), 1: watched alive before, 2: never seen before
        jr::PhysicsWorld world;
        load_floor(world);
        jr::PhysicsTuning tt = world.tuning();
        tt.ragdoll.hand_relax = 0.0f; // v0.8.0: this test is about stale bones, not the dead hand's relax (test_dead_hands)
        world.apply_tuning(tt);
        const int idx = 320 + k;
        if (k == 1) {
            for (int f = 0; f < 4; ++f) world.note_bones_for_test(idx, m.desc, back.data(), nullptr, 0.5 + f / 60.0);
        }
        jr::KillEvent ev;
        ev.entity_index = idx;
        CHECK(world.spawn_ragdoll_for_test(idx, reinterpret_cast<void*>(static_cast<std::uintptr_t>(0x7320u + k)), m.desc, stale.data(),
                                           ev, 1.0, jr::RagdollMode::Dead, jr::KnockbackKind::Flight, k == 0 ? nullptr : bits.data()));
        const std::vector<float> d = draw(world, idx, stale, m.nb, 1.0);
        results[k] = error(d, k == 2 ? rest_hands : now, degs[k]);
        palm[k] = (trs(d, lfi).pos - trs(d, lh).pos).Length();
        foot[k] = (trs(d, lto).pos - trs(d, lfo).pos).Length();
        // And it stays that way while the body is pushed about.
        for (int f = 0; f < 90; ++f) {
            world.step(1.0f / 60.0f, 1.0f);
            if (f == 30) {
                const float imp[3] = {0.0f, 25.0f, 10.0f};
                world.push_part_for_test(idx, world.part_for_bone_for_test(idx, m.bone("Bip01 L Forearm")), imp);
                world.push_part_for_test(idx, world.part_for_bone_for_test(idx, m.bone("Bip01 R Calf")), imp);
            }
        }
        const std::vector<float> d2 = draw(world, idx, stale, m.nb, 2.5);
        float deg2 = 0.0f;
        const float later = error(d2, k == 2 ? rest_hands : now, deg2, false);
        if (k > 0) {
            CHECK(later < 0.05f + 0.02f && deg2 < 1.0f);
        }
        world.shutdown();
    }
    const float palm_want = (trs(now, lfi).pos - trs(now, lh).pos).Length();
    const float foot_want = (trs(now, lto).pos - trs(now, lfo).pos).Length();
    std::printf("kill in a hitbox-only pass, fingers/toes/helpers 40 in stale: worst passive bone off by (null bits guarded) %.3f in, "
                "v0.7.2 %.3f in (seen alive) / %.3f in (never seen: rest pose); hand->finger %.2f / %.2f / %.2f in "
                "(animation %.2f), foot->toe %.2f / %.2f / %.2f in (animation %.2f)\n",
                results[0], results[1], results[2], palm[0], palm[1], palm[2], palm_want, foot[0], foot[1], foot[2], foot_want);
    // Review guard: even when computed_bits is null (k==0), stale 40-in passive offsets are rejected by the rest-length guard.
    CHECK(std::fabs(palm[0] - palm_want) < 0.05f && std::fabs(foot[0] - foot_want) < 0.05f);
    CHECK(results[1] < 0.05f && degs[1] < 1.0f);      // the animation's own hands and feet
    CHECK(results[2] < 0.05f && degs[2] < 1.0f);      // the model's rest hands and feet
    CHECK(std::fabs(palm[1] - palm_want) < 0.05f && std::fabs(foot[1] - foot_want) < 0.05f);

    // Review regression 1: unbuilt fingers/toes holding all-zero matrices must NOT inherit zero scale.
    {
        std::vector<float> zeroed = now;
        for (int b = 0; b < m.nb; ++b) {
            if (!hb_mask[static_cast<std::size_t>(b)]) std::memset(zeroed.data() + b * 12, 0, 12 * sizeof(float));
        }
        jr::PhysicsWorld world;
        load_floor(world);
        jr::KillEvent ev;
        ev.entity_index = 325;
        CHECK(world.spawn_ragdoll_for_test(325, reinterpret_cast<void*>(0x7325u), m.desc, zeroed.data(), ev, 1.0,
                                           jr::RagdollMode::Dead, jr::KnockbackKind::Flight, bits.data()));
        const std::vector<float> d = draw(world, 325, zeroed, m.nb, 1.0);
        const jr::BoneTRS fi = trs(d, lfi), to = trs(d, lto);
        CHECK(fi.scale.GetX() > 0.9f && fi.scale.GetY() > 0.9f && fi.scale.GetZ() > 0.9f);
        CHECK(to.scale.GetX() > 0.9f && to.scale.GetY() > 0.9f && to.scale.GetZ() > 0.9f);
        CHECK(std::fabs((fi.pos - trs(d, lh).pos).Length() - palm_want) < 0.05f);
        world.shutdown();
    }

    // Review regression 2: reused entity_index slot with a different entity_handle must NOT inherit old PoseHistory::built.
    {
        jr::PhysicsWorld world;
        load_floor(world);
        const int idx = 326;
        // Entity A (handle 0x2000 | idx) had curled fists built earlier.
        world.note_bones_for_test(idx, m.desc, back.data(), nullptr, 0.5, (1u << 13) | idx, nullptr);
        // Entity B (handle 0x4000 | idx) reuses the slot and dies at low LOD without fingers built -> must use rest pose, NOT A's fist.
        jr::KillEvent ev;
        ev.entity_index = idx;
        ev.entity_handle = (2u << 13) | idx;
        CHECK(world.spawn_ragdoll_for_test(idx, reinterpret_cast<void*>(0x7326u), m.desc, stale.data(), ev, 1.0,
                                           jr::RagdollMode::Dead, jr::KnockbackKind::Flight, bits.data()));
        const std::vector<float> d = draw(world, idx, stale, m.nb, 1.0);
        float deg_rest = 0.0f;
        const float err_rest = error(d, rest_hands, deg_rest);
        CHECK(err_rest < 0.05f && deg_rest < 1.0f);
        world.shutdown();
    }
}

// The elbow helper turns with about half the elbow's bend; the skin there no longer folds in.
void test_elbow_helper(const RealModel& m) {
    const int ua = m.bone("Bip01 L UpperArm"), fa = m.bone("Bip01 L Forearm"), el = m.bone("Bip01 L Elbow");
    if (el < 0) return;
    jr::RagdollTemplate t;
    const std::vector<float> rest = pose(m, {}, JPH::Quat::sIdentity(), JPH::Vec3(0.0f, 0.0f, 3000.0f));
    CHECK(jr::build_ragdoll_template_from_desc(m.desc, rest.data(), t));
    CHECK(t.limb_helpers.size() >= 2);
    float share = 0.0f;
    for (const auto& h : t.limb_helpers) {
        if (h.studio_bone == el) share = h.share;
    }
    jr::PhysicsWorld world;
    std::string err;
    CHECK(world.init(err));
    jr::KillEvent ev;
    ev.entity_index = 330;
    CHECK(world.spawn_ragdoll_for_test(330, reinterpret_cast<void*>(0x7330u), m.desc, rest.data(), ev, 1.0));
    const float imp[3] = {0.0f, -17.0f, 5.0f};
    push_lower_arm(world, 330, m, fa, JPH::Vec3(imp[0], imp[1], imp[2]));
    for (int f = 0; f < 30; ++f) world.step(1.0f / 60.0f, 1.0f);
    const std::vector<float> d = draw(world, 330, rest, m.nb, 1.5);
    const float flex0 = hinge_flex(rest, ua, fa), flex = hinge_flex(d, ua, fa);
    const float helper0 = hinge_flex(rest, ua, el), helper = hinge_flex(d, ua, el);
    std::printf("elbow bent %.1f -> %.1f deg: helper %.1f -> %.1f deg (share %.2f, follows %.2f of the bend)\n", flex0, flex,
                helper0, helper, share, (helper - helper0) / std::max(1.0f, flex - flex0));
    CHECK(flex - flex0 > 20.0f);
    CHECK(std::fabs((helper - helper0) - share * (flex - flex0)) < 4.0f);
    CHECK(joint_gap(d, m, el) < 0.01f);
    world.shutdown();
}

// Which parts may touch: thighs, calves and a forearm against the chest do; parts that overlap standing do not.
void test_self_collision(const RealModel& m) {
    jr::RagdollTemplate t;
    const std::vector<float> rest = pose(m, {}, JPH::Quat::sIdentity(), JPH::Vec3::sZero());
    CHECK(jr::build_ragdoll_template_from_desc(m.desc, rest.data(), t));
    auto part = [&](const char* n) { return t.bone_to_part[static_cast<std::size_t>(m.bone(n))]; };
    const auto* filter = static_cast<const JPH::GroupFilterTable*>(t.settings->mParts[0].mCollisionGroup.GetGroupFilter());
    CHECK(filter != nullptr);
    if (!filter) return;
    auto collide = [&](const char* a, const char* b) {
        return filter->IsCollisionEnabled(static_cast<JPH::CollisionGroup::SubGroupID>(part(a)), static_cast<JPH::CollisionGroup::SubGroupID>(part(b)));
    };
    std::printf("self collision: thighs %d, calves %d, L forearm-chest %d, L forearm-R thigh %d, L upper arm-spine %d, head-spine %d\n",
                collide("Bip01 L Thigh", "Bip01 R Thigh"), collide("Bip01 L Calf", "Bip01 R Calf"),
                collide("Bip01 L Forearm", "Bip01 Spine2"), collide("Bip01 L Forearm", "Bip01 R Thigh"),
                collide("Bip01 L UpperArm", "Bip01 Spine"), collide("Bip01 Head", "Bip01 Spine"));
    CHECK(collide("Bip01 L Thigh", "Bip01 R Thigh"));
    CHECK(collide("Bip01 L Calf", "Bip01 R Calf"));
    CHECK(collide("Bip01 L Forearm", "Bip01 Spine2"));
    CHECK(collide("Bip01 R Forearm", "Bip01 Spine"));
    CHECK(!collide("Bip01 L Thigh", "Bip01 Pelvis"));  // parent and child never
    CHECK(!collide("Bip01 Head", "Bip01 Spine"));      // overlap standing (the Spine hitbox reaches up to the head)
}

// A model dropped on its back from its rest pose (lowest bone 7 in up): fastest part (m/s) and lowest point (in) over 2 s.
void drop_stats(const RealModel& m, bool anatomical, float& fastest, float& lowest) {
    fastest = 0.0f;
    lowest = 1e30f;
    jr::PhysicsWorld world;
    load_floor(world);
    jr::PhysicsTuning t = world.tuning();
    t.ragdoll.anatomical_limbs = anatomical;
    world.apply_tuning(t);
    const JPH::Quat on_back = JPH::Quat::sRotation(JPH::Vec3::sAxisX(), -90.0f * kRad);
    const std::vector<float> at0 = pose(m, {}, on_back, JPH::Vec3::sZero());
    float lowest_bone = 1e30f;
    for (int b = 0; b < m.nb; ++b) lowest_bone = std::min(lowest_bone, at0[static_cast<std::size_t>(b) * 12 + 11]);
    const std::vector<float> lying = pose(m, {}, on_back, JPH::Vec3(0.0f, 0.0f, 7.0f - lowest_bone));
    jr::KillEvent ev;
    ev.entity_index = 345;
    if (!world.spawn_ragdoll_for_test(345, reinterpret_cast<void*>(0x7345u), m.desc, lying.data(), ev, 1.0)) return;
    for (int f = 0; f < 120; ++f) {
        world.step(1.0f / 60.0f, 1.0f);
        jr::RagdollProbe p;
        if (f > 5 && world.probe_ragdoll(345, p)) {
            fastest = std::max(fastest, p.max_speed);
            lowest = std::min(lowest, p.min_z);
        }
    }
    world.shutdown();
}

// Every humanoid character model in the game: joints from its rest pose, and a drop that stays calm and anatomical.
void test_all_character_models(jr::DiskGameFiles& files) {
    std::vector<std::string> paths;
    // Model list: every models/character/*.mdl named in the packs' directories.
    for (int i = 0; i < 200; ++i) {
        char name[512];
        std::snprintf(name, sizeof(name), "%s\\Vampire\\pack%03d.vpk", kGame, i);
        std::FILE* fp = nullptr;
        if (fopen_s(&fp, name, "rb") != 0 || !fp) continue;
        std::uint8_t tail[9] = {};
        std::fseek(fp, -9, SEEK_END);
        const long end = std::ftell(fp) + 9;
        bool ok = std::fread(tail, 1, 9, fp) == 9;
        std::uint32_t count = 0, off = 0;
        std::memcpy(&count, tail, 4);
        std::memcpy(&off, tail + 4, 4);
        std::vector<std::uint8_t> dir;
        if (ok && static_cast<long>(off) < end - 9) {
            dir.resize(static_cast<std::size_t>(end - 9 - static_cast<long>(off)));
            ok = std::fseek(fp, static_cast<long>(off), SEEK_SET) == 0 && std::fread(dir.data(), 1, dir.size(), fp) == dir.size();
        }
        std::fclose(fp);
        std::size_t o = 0;
        for (std::uint32_t k = 0; ok && k < count && o + 4 <= dir.size(); ++k) {
            std::uint32_t n = 0;
            std::memcpy(&n, dir.data() + o, 4);
            o += 4;
            if (n == 0 || o + n + 8 > dir.size()) break;
            std::string e(reinterpret_cast<const char*>(dir.data() + o), n);
            o += n + 8;
            while (!e.empty() && e.back() == '\0') e.pop_back();
            const std::string p = jr::normalize_game_path(e);
            if (p.rfind("models/character/", 0) == 0 && p.size() > 4 && p.compare(p.size() - 4, 4, ".mdl") == 0) paths.push_back(p);
        }
    }
    std::sort(paths.begin(), paths.end());
    paths.erase(std::unique(paths.begin(), paths.end()), paths.end());
    int humanoids = 0, full = 0, with_helpers = 0, calm = 0, anatomical_ok = 0, crowds = 0, custom_rigs = 0, with_hands = 0;
    float worst_knee = -1e9f, worst_back = 1e9f, worst_speed = 0.0f, worst_low = 1e9f;
    std::string worst_name;
    for (const std::string& path : paths) {
        RealModel m;
        if (!load_real(files, path, m)) continue;
        const int lt = m.bone("Bip01 L Thigh"), lc = m.bone("Bip01 L Calf"), lu = m.bone("Bip01 L UpperArm"), lf = m.bone("Bip01 L Forearm");
        const int rt = m.bone("Bip01 R Thigh"), rc = m.bone("Bip01 R Calf"), ru = m.bone("Bip01 R UpperArm"), rf = m.bone("Bip01 R Forearm");
        if (lt < 0 || lc < 0 || lu < 0 || lf < 0 || rt < 0 || rc < 0 || ru < 0 || rf < 0 || m.bone("Bip01 Pelvis") < 0 ||
            m.bone("Bip01 Head") < 0) continue;
        if (m.bone("Bip02 Pelvis") >= 0) { // a crowd (rat_crowd: ten skeletons in one model): reported, not a humanoid
            ++crowds;
            float f_old = 0.0f, l_old = 0.0f, f_new = 0.0f, l_new = 0.0f;
            drop_stats(m, false, f_old, l_old);
            drop_stats(m, true, f_new, l_new);
            std::printf("  crowd %s: dropped v0.7.1 fastest %.2f m/s lowest %.1f in; v0.7.2 fastest %.2f m/s lowest %.1f in\n",
                        path.c_str(), f_old, l_old, f_new, l_new);
            continue;
        }
        ++humanoids;
        jr::RagdollTemplate t;
        const std::vector<float> rest = pose(m, {}, JPH::Quat::sIdentity(), JPH::Vec3::sZero());
        if (!jr::build_ragdoll_template_from_desc(m.desc, rest.data(), t)) continue;
        if (t.anatomical && t.anatomical_joints == 8 + t.hands) ++full;
        if (t.hands == 2) ++with_hands;
        else std::printf("  %s: %d anatomical joints\n", path.c_str(), t.anatomical_joints);
        if (!t.limb_helpers.empty()) ++with_helpers;
        // Dropped on its back from the rest pose, then a kick on each shin and forearm.
        jr::PhysicsWorld world;
        load_floor(world);
        // Rest poses are not all upright (beast forms, posed corpses): the lowest bone 7 in above the floor.
        const JPH::Quat on_back = JPH::Quat::sRotation(JPH::Vec3::sAxisX(), -90.0f * kRad);
        const std::vector<float> at0 = pose(m, {}, on_back, JPH::Vec3::sZero());
        float lowest_bone = 1e30f;
        for (int b = 0; b < m.nb; ++b) lowest_bone = std::min(lowest_bone, at0[static_cast<std::size_t>(b) * 12 + 11]);
        const std::vector<float> lying = pose(m, {}, on_back, JPH::Vec3(0.0f, 0.0f, 7.0f - lowest_bone));
        jr::KillEvent ev;
        ev.entity_index = 340;
        if (!world.spawn_ragdoll_for_test(340, reinterpret_cast<void*>(0x7340u), m.desc, lying.data(), ev, 1.0)) { world.shutdown(); continue; }
        float max_knee = -1e9f, min_flex = 1e9f, end_min_flex = 1e9f, max_speed = 0.0f, low = 1e9f;
        const char* worst_joint = "";
        bool finite = true;
        for (int f = 0; f < 150; ++f) {
            if (f == 40) {
                for (const char* n : {"Bip01 L Calf", "Bip01 R Calf", "Bip01 L Forearm", "Bip01 R Forearm"}) {
                    const float imp[3] = {(f & 1) ? 8.0f : -8.0f, 12.0f, 14.0f};
                    world.push_part_for_test(340, world.part_for_bone_for_test(340, m.bone(n)), imp);
                }
            }
            world.step(1.0f / 60.0f, 1.0f);
            if (f % 5) continue;
            const std::vector<float> d = draw(world, 340, lying, m.nb, 1.0 + f / 60.0);
            for (const auto& jt : {std::make_pair(lt, lc), std::make_pair(rt, rc), std::make_pair(lu, lf), std::make_pair(ru, rf)}) {
                const float fl = hinge_flex(d, jt.first, jt.second);
                finite = finite && std::isfinite(fl);
                if (jt.first == lt || jt.first == rt) max_knee = std::max(max_knee, fl);
                if (fl < min_flex) {
                    min_flex = fl;
                    worst_joint = m.desc.bones[static_cast<std::size_t>(jt.second)].name.c_str();
                }
                if (f >= 100) end_min_flex = std::min(end_min_flex, fl);
            }
            jr::RagdollProbe p;
            if (world.probe_ragdoll(340, p)) {
                if (f > 5) max_speed = std::max(max_speed, p.max_speed);
                low = std::min(low, p.min_z);
            }
        }
        world.shutdown();
        // Models posed bent in their rest pose (corpse props) may start beyond -3 deg; they only need to stay there.
        const float rest_back = std::min({hinge_flex(rest, lt, lc), hinge_flex(rest, rt, rc), hinge_flex(rest, lu, lf), hinge_flex(rest, ru, rf), 0.0f});
        // The bend is measured about the Bip01 hinge axis (the bone's Z): only meaningful where elbow and knee are such hinges
        // (a few custom rigs of posed corpse props are not; they only have to stay calm).
        bool biped = true;
        for (const auto& jt : {std::make_pair(lt, lc), std::make_pair(rt, rc), std::make_pair(lu, lf), std::make_pair(ru, rf)}) {
            const JPH::Quat q = (trs(rest, jt.first).rot.Conjugated() * trs(rest, jt.second).rot).Normalized();
            biped = biped && std::sqrt(q.GetX() * q.GetX() + q.GetY() * q.GetY()) < 0.08f;
        }
        if (!biped) ++custom_rigs;
        // Kicked limbs may overshoot a limit for a moment (-15 deg); settled they are back within it.
        const bool good = finite && (!biped || (max_knee < 146.0f && min_flex > std::min(-15.0f, rest_back - 8.0f) &&
                                                end_min_flex > std::min(-5.0f, rest_back - 3.0f)));
        if (good) ++anatomical_ok;
        else std::printf("  %s: knee up to %.1f, least bend %.1f deg (%s), settled %.1f, rest %.1f\n", path.c_str(), max_knee,
                         min_flex, worst_joint, end_min_flex, rest_back);
        // Sinking: compared with v0.7.1 (some models' own hitboxes are odd; the new joints must not make it worse).
        bool sinks_ok = low > -2.0f;
        if (!sinks_ok) {
            float f_old = 0.0f, l_old = 0.0f, f_new = 0.0f, l_new = 0.0f;
            drop_stats(m, false, f_old, l_old);
            drop_stats(m, true, f_new, l_new);
            sinks_ok = l_new > l_old - 3.0f; // as v0.7.1 (hengeyokai's own hitboxes reach under it)
            std::printf("  %s: lowest %.1f in when kicked; plain drop v0.7.1 lowest %.1f in, v0.7.2 %.1f in\n", path.c_str(), low,
                        l_old, l_new);
        }
        if (finite && max_speed < 8.0f && sinks_ok) ++calm;
        else std::printf("  %s: fastest %.2f m/s, lowest %.1f in\n", path.c_str(), max_speed, low);
        if (max_knee > worst_knee) { worst_knee = max_knee; worst_name = path; }
        if (biped) worst_back = std::min(worst_back, min_flex);
        worst_speed = std::max(worst_speed, max_speed);
        worst_low = std::min(worst_low, low);
    }
    std::printf("character models: %d humanoid (+%d crowds, %d custom rigs), %d with all limb joints (8 + wrists) from the rest pose, %d "
                "with simulated hands, %d with elbow/knee helpers; dropped and kicked: %d within the limbs' ranges, %d calm (largest knee "
                "bend %.1f deg [%s], least bend %.1f deg, fastest %.2f m/s, lowest %.1f in)\n", humanoids, crowds, custom_rigs, full,
                with_hands, with_helpers, anatomical_ok, calm, worst_knee, worst_name.c_str(), worst_back, worst_speed, worst_low);
    CHECK(humanoids > 250);
    CHECK(full == humanoids);
    CHECK(with_hands > humanoids - 10); // v0.8.0: (almost) every humanoid gets two simulated hands
    CHECK(with_helpers > 50);
    CHECK(anatomical_ok == humanoids);
    CHECK(calm == humanoids);
}

// The live modes on a real skeleton: a hit reaction, and a knockdown that gets up again.
void test_flinch_and_getup(const RealModel& m) {
    const std::vector<float> stand = pose(m, {}, JPH::Quat::sIdentity(), JPH::Vec3::sZero());
    void* ent = reinterpret_cast<void*>(0x7350u);
    { // A hit: the body gives, the animation takes over again; nothing simulated is left behind.
        jr::PhysicsWorld world;
        load_floor(world);
        static char key[512];
        world.register_model_for_test(key, m.desc);
        float worst = 0.0f, step = 0.0f;
        int last_moved = 0, worst_bone = 0, step_bone = 0;
        bool finite = true;
        std::vector<float> prev = stand, prev2 = stand;
        float kick = 0.0f;
        for (int f = 0; f < 240; ++f) {
            std::vector<float> d = stand;
            if (f == 5) world.trigger_hit_flinch(punch(350));
            world.on_client_bones(350, 0xFFFFFFFFu, ent, key, d.data(), m.nb, 1.0 + f / 60.0);
            for (std::size_t i = 0; i < d.size(); ++i) {
                finite = finite && std::isfinite(d[i]);
                if (i % 4 == 3) {
                    if (std::fabs(d[i] - stand[i]) > worst) { worst = std::fabs(d[i] - stand[i]); worst_bone = static_cast<int>(i / 12); }
                    if (std::fabs(d[i] - prev[i]) > step) { step = std::fabs(d[i] - prev[i]); step_bone = static_cast<int>(i / 12); }
                    if (std::fabs(d[i] - stand[i]) > 0.001f) last_moved = f;
                    kick = std::max(kick, std::fabs(d[i] - 2.0f * prev[i] + prev2[i]));
                }
            }
            prev2 = prev;
            prev = d;
            world.step(1.0f / 60.0f, 1.0f);
        }
        std::printf("real guard hit: furthest bone %s, fastest bone %s\n", m.desc.bones[static_cast<std::size_t>(worst_bone)].name.c_str(),
                    m.desc.bones[static_cast<std::size_t>(step_bone)].name.c_str());
        std::printf("real guard hit: furthest bone %.2f in from the animation, largest step %.2f in a frame (its largest change "
                    "%.2f in), back after %.2f s\n", worst, step, kick, (last_moved - 5) / 60.0f);
        CHECK(finite);
        CHECK(world.active_ragdoll_count() == 0);
        CHECK(worst > 1.5f && worst < 16.0f);
        CHECK(step < 2.6f);     // a finger tip at the end of a flung arm
        CHECK(kick < 1.3f);     // and it never starts or stops with a jerk
        CHECK(last_moved > 25 && last_moved < 200);
        world.shutdown();
    }
    { // Knockdown, on the ground for 2 s, then up again.
        jr::PhysicsWorld world;
        load_floor(world);
        CHECK(world.spawn_ragdoll_for_test(351, ent, m.desc, stand.data(), punch(351), 1.0, jr::RagdollMode::Knockback,
                                           jr::KnockbackKind::Knockdown));
        jr::KnockbackDown down;
        down.entity_index = 351;
        down.duration = 2.0f;
        world.knockback_down(down, 1.0);
        bool released = false, finite = true;
        float low = 1e9f, fastest = 0.0f;
        int frames = 0;
        for (int f = 0; f < 600 && !released; ++f, ++frames) {
            std::vector<float> d = stand;
            world.on_client_bones(351, 0xFFFFFFFFu, ent, nullptr, d.data(), m.nb, 1.0 + f / 60.0);
            for (float v : d) finite = finite && std::isfinite(v);
            world.step(1.0f / 60.0f, 1.0f);
            jr::RagdollProbe p;
            if (world.probe_ragdoll(351, p)) {
                low = std::min(low, p.min_z);
                fastest = std::max(fastest, p.max_speed);
            }
            released = world.active_ragdoll_count() == 0;
        }
        std::printf("real guard knockdown: up again after %.2f s, lowest %.1f in, fastest %.2f m/s\n", frames / 60.0f, low, fastest);
        CHECK(finite && released);
        CHECK(low > -3.0f);
        CHECK(fastest < 9.0f);
        world.shutdown();
    }
}

void test_config() {
    jr::PhysicsWorld world;
    std::string err;
    CHECK(world.init(err));
    CHECK(world.tuning().ragdoll.anatomical_limbs); // on by default
    world.shutdown();
}

void test_limbs() {
    test_config();
    if (!kGame[0]) {
        std::printf("v0.7.2 limb tests skipped: pass --game <vtmb-dir> or set VTMB_GAME_DIR\n");
        return;
    }
    jr::DiskGameFiles files(kGame, {"Unofficial_Patch", "Vampire"});
    RealModel guard;
    if (!load_real(files, "models/character/npc/common/security_guard/security_guard.mdl", guard)) {
        std::printf("v0.7.2 limb tests skipped: VTMB not found at %s\n", kGame);
        return;
    }
    std::printf("security_guard.mdl: %d bones, %d hitboxes\n", guard.nb, static_cast<int>(guard.desc.hitboxes.size()));
    test_joint_directions(guard);
    test_push_around_no_fold(guard);
    test_stale_fingers_and_toes(guard);
    test_elbow_helper(guard);
    test_self_collision(guard);
    test_flinch_and_getup(guard);
    test_all_character_models(files);
}

} // namespace v072

// ======================================================================================================================
// v0.8.0: wrists and hands, dead fingers, burning vampires' skeletons
// ======================================================================================================================
namespace v080 {

using v070::kGame;
using v072::RealModel;
using v072::draw;
using v072::joint_gap;
using v072::kRad;
using v072::load_real;
using v072::pose;
using v072::trs;

// The bone and every bone hanging below it (Source models list parents before children).
std::vector<int> subtree(const RealModel& m, int root) {
    std::vector<int> out;
    if (root < 0) return out;
    std::vector<std::uint8_t> in(static_cast<std::size_t>(m.nb), 0);
    in[static_cast<std::size_t>(root)] = 1;
    out.push_back(root);
    for (int b = root + 1; b < m.nb; ++b) {
        const int p = m.desc.bones[static_cast<std::size_t>(b)].parent;
        if (p >= 0 && in[static_cast<std::size_t>(p)]) {
            in[static_cast<std::size_t>(b)] = 1;
            out.push_back(b);
        }
    }
    return out;
}

// Points of a hand: its bones, and the fingertips (a last finger joint plus 85 % of its own length, as the hand body).
std::vector<JPH::Vec3> hand_points(const std::vector<float>& d, const RealModel& m, const std::vector<int>& hand, bool tips_only = false) {
    // The hand and its fingers only: weapon / attachment bones below a hand are not part of the visible hand.
    auto finger = [&](int b) { return m.desc.bones[static_cast<std::size_t>(b)].name.find("Finger") != std::string::npos; };
    std::vector<JPH::Vec3> out;
    for (int b : hand) {
        if (b != hand.front() && !finger(b)) continue;
        const jr::BoneTRS t = trs(d, b);
        if (!tips_only) out.push_back(t.pos);
        bool leaf = true;
        for (int c : hand) leaf = leaf && !(m.desc.bones[static_cast<std::size_t>(c)].parent == b && finger(c));
        if (!leaf || b == hand.front()) continue;
        const float* rp = m.desc.bones[static_cast<std::size_t>(b)].rest_pos;
        const float len = std::sqrt(rp[0] * rp[0] + rp[1] * rp[1] + rp[2] * rp[2]);
        out.push_back(t.pos + t.rot.RotateAxisX() * (0.85f * len));
    }
    return out;
}

// A bone's rotation relative to its parent's (the "local" the game animates).
JPH::Quat local_rot(const std::vector<float>& d, const RealModel& m, int b) {
    const int p = m.desc.bones[static_cast<std::size_t>(b)].parent;
    return (trs(d, p).rot.Conjugated() * trs(d, b).rot).Normalized();
}

float angle_between(JPH::Quat a, JPH::Quat b) {
    const float c = std::min(1.0f, std::fabs(a.Dot(b)));
    return 2.0f * std::acos(c) / kRad;
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. sm_medical_1: the corridor wall with the "CONTROLLED SUBSTANCES" window (user report: a dead guard's hand through it).
// From the map (brushes of world model 0): the wall's corridor face is x = 1080; solid 4 in thick below the window
// (brush 294: x 1080..1084, y 580..704, z 192..230), two 1 in glass panes (CONTENTS_WINDOW, brushes 667/668: y 593..639 and
// 654..701, z 230..298) with posts between, the corridor floor at z 192 (brush 303).
// ---------------------------------------------------------------------------------------------------------------------
constexpr float kWallX = 1080.0f;
constexpr float kFloorZ = 192.0f;

void add_box(JPH::TriangleList& tris, float x0, float y0, float z0, float x1, float y1, float z1) {
    const jr::BrushPlane p[6] = {{1, 0, 0, x1}, {-1, 0, 0, -x0}, {0, 1, 0, y1}, {0, -1, 0, -y0}, {0, 0, 1, z1}, {0, 0, -1, -z0}};
    jr::clip_brush_to_triangles(p, 6, tris);
}

// The real map when it is installed, else the same brushes by hand.
bool medical_geometry(JPH::TriangleList& tris) {
    if (kGame[0]) for (const char* dir : {"Unofficial_Patch", "Vampire"}) {
        const std::string path = std::string(kGame) + "\\" + dir + "\\maps\\sm_medical_1.bsp";
        if (!file_exists(path.c_str())) continue;
        std::string summary;
        if (jr::extract_world_triangles_from_bsp_file(path.c_str(), tris, summary)) {
            std::printf("sm_medical_1 (%s): %s\n", dir, summary.c_str());
            return true;
        }
    }
    add_box(tris, 968, 16, 188, 1520, 788, kFloorZ);   // 303: floor
    add_box(tris, 1080, 580, 192, 1084, 704, 230);     // 294: wall below the window
    add_box(tris, 1080, 580, 298, 1084, 704, 320);     // 292: above
    add_box(tris, 1080, 580, 230, 1084, 593, 298);     // 296, 295, 293: posts
    add_box(tris, 1080, 639, 230, 1084, 654, 298);
    add_box(tris, 1080, 701, 230, 1084, 704, 298);
    add_box(tris, 1080, 593, 230, 1081, 639, 298);     // 668, 667: glass
    add_box(tris, 1080, 654, 230, 1081, 701, 298);
    add_box(tris, 1080, 704, 192, 1084, 726, 320);     // 291
    add_box(tris, 968, 480, 320, 1155, 784, 322);      // 310: ceiling
    return false;
}

// The first wall hit of a ray along +x (Source units), or 1e9.
float ray_x(const JPH::TriangleList& tris, float x0, float y, float z) {
    float best = 1e9f;
    const JPH::Vec3 o(x0, y, z), dir(1, 0, 0);
    for (const JPH::Triangle& t : tris) {
        const JPH::Vec3 a = JPH::Vec3(t.mV[0].x, t.mV[0].y, t.mV[0].z) * jr::kJoltToSource;
        const JPH::Vec3 b = JPH::Vec3(t.mV[1].x, t.mV[1].y, t.mV[1].z) * jr::kJoltToSource;
        const JPH::Vec3 c = JPH::Vec3(t.mV[2].x, t.mV[2].y, t.mV[2].z) * jr::kJoltToSource;
        const JPH::Vec3 e1 = b - a, e2 = c - a, pv = dir.Cross(e2);
        const float det = e1.Dot(pv);
        if (std::fabs(det) < 1e-9f) continue;
        const JPH::Vec3 tv = o - a;
        const float u = tv.Dot(pv) / det;
        if (u < 0.0f || u > 1.0f) continue;
        const JPH::Vec3 qv = tv.Cross(e1);
        const float v = dir.Dot(qv) / det;
        if (v < 0.0f || u + v > 1.0f) continue;
        const float s = e2.Dot(qv) / det;
        if (s > 0.0f) best = std::min(best, x0 + s);
    }
    return best;
}

void test_medical_wall_geometry(const JPH::TriangleList& tris) {
    // Wall below the window, both glass panes, the post between them, and the window seen low and high.
    const float pts[][2] = {{616, 200}, {660, 225}, {616, 240}, {616, 290}, {680, 260}, {646, 260}};
    bool all = true;
    for (const auto& p : pts) {
        const float x = ray_x(tris, 1040.0f, p[0], p[1]);
        std::printf("sm_medical_1 wall: ray at y %.0f z %.0f hits x %.2f\n", p[0], p[1], x);
        all = all && std::fabs(x - kWallX) < 0.6f;
    }
    CHECK(all); // the window glass (CONTENTS_WINDOW) is part of the collision world, not only the solid wall
    // The corridor floor right in front of the wall.
    float floor = -1e9f;
    for (const JPH::Triangle& t : tris) {
        const float z = t.mV[0].z * jr::kJoltToSource;
        if (std::fabs(t.mV[1].z * jr::kJoltToSource - z) > 0.01f || std::fabs(t.mV[2].z * jr::kJoltToSource - z) > 0.01f) continue;
        if (z > 200.0f) continue;
        const float xs[3] = {t.mV[0].x * jr::kJoltToSource, t.mV[1].x * jr::kJoltToSource, t.mV[2].x * jr::kJoltToSource};
        const float ys[3] = {t.mV[0].y * jr::kJoltToSource, t.mV[1].y * jr::kJoltToSource, t.mV[2].y * jr::kJoltToSource};
        if (*std::min_element(xs, xs + 3) <= 1060.0f && *std::max_element(xs, xs + 3) >= 1060.0f &&
            *std::min_element(ys, ys + 3) <= 640.0f && *std::max_element(ys, ys + 3) >= 640.0f) {
            floor = std::max(floor, z);
        }
    }
    std::printf("sm_medical_1 corridor floor at x 1060 y 640: z %.1f\n", floor);
    CHECK(std::fabs(floor - kFloorZ) < 0.5f);
}

struct WallRun {
    float hand_x = -1e9f;  // furthest any hand bone / fingertip reached along +x
    float body_x = -1e9f;  // furthest any other bone reached
    float end_hand_x = -1e9f;
    bool finite = true;
};

// The body's turn about z (degrees, applied after `base`) that brings the right hand furthest out along +x from the pelvis.
JPH::Quat face_right_hand_to_wall(const RealModel& m, JPH::Quat base, const std::vector<std::pair<int, JPH::Quat>>& turns) {
    const std::vector<int> hand = subtree(m, m.bone("Bip01 R Hand"));
    const int pelvis = m.bone("Bip01 Pelvis");
    float best = -1e9f;
    JPH::Quat best_q = base;
    for (int yaw = 0; yaw < 360; yaw += 5) {
        const JPH::Quat q = (JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), static_cast<float>(yaw) * kRad) * base).Normalized();
        const std::vector<float> d = pose(m, turns, q, JPH::Vec3::sZero());
        float x = -1e9f;
        for (const JPH::Vec3& p : hand_points(d, m, hand)) x = std::max(x, p.GetX());
        x -= trs(d, pelvis).pos.GetX();
        if (x > best) { best = x; best_q = q; }
    }
    return best_q;
}

// The furthest along +x any hitbox corner reaches (where the body's colliders start).
float hitbox_reach_x(const std::vector<float>& d, const RealModel& m, const std::vector<std::uint8_t>* skip = nullptr) {
    float x = -1e9f;
    for (const auto& h : m.desc.hitboxes) {
        if (h.bone < 0 || h.bone >= m.nb || (skip && (*skip)[static_cast<std::size_t>(h.bone)])) continue;
        const jr::BoneTRS t = trs(d, h.bone);
        for (int c = 0; c < 8; ++c) {
            const JPH::Vec3 l((c & 1) ? h.bbmax[0] : h.bbmin[0], (c & 2) ? h.bbmax[1] : h.bbmin[1], (c & 4) ? h.bbmax[2] : h.bbmin[2]);
            x = std::max(x, (t.pos + t.rot * l).GetX());
        }
    }
    return x;
}

// scenario 0: standing 1 in from the window with the right side to it, shot towards the wall (falls into the glass);
// 1: the same, shot twice as hard and the arm flung into the wall as it falls (10 m/s);
// 2 / 3: lying on the floor beside the wall, right arm towards it, the wrist bent back / palm-wards 55 deg, the arm flung
// into the wall three times (10 m/s); 4: lying with the forearm along the wall and the wrist bent 55 deg towards it (the
// screenshot: v0.7.2's rigid hand stuck out of the forearm's capsule, through the wall), the forearm pushed against it.
WallRun press_into_wall(const JPH::TriangleList& tris, const RealModel& m, bool wrists, int scenario) {
    WallRun w;
    jr::PhysicsWorld world;
    std::string err;
    CHECK(world.init(err));
    CHECK(world.load_world_from_triangles(tris));
    jr::PhysicsTuning t = world.tuning();
    t.ragdoll.wrist_joints = wrists;
    world.apply_tuning(t);
    const int hb = m.bone("Bip01 R Hand"), fa = m.bone("Bip01 R Forearm");
    const std::vector<int> hand = subtree(m, hb);
    std::vector<std::uint8_t> in_hand(static_cast<std::size_t>(m.nb), 0);
    for (int b : hand) in_hand[static_cast<std::size_t>(b)] = 1;
    std::vector<std::pair<int, JPH::Quat>> turns;
    if (scenario == 2) turns.push_back({hb, JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), -55.0f * kRad)});
    if (scenario == 3) turns.push_back({hb, JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), 55.0f * kRad)});
    const bool lying = scenario >= 2;
    // Lying: on the back (the model's up turned to +y first, then laid down so its front faces up).
    JPH::Quat base = JPH::Quat::sIdentity();
    if (lying) {
        float best_h = 1e9f;
        for (const JPH::Quat& c : {JPH::Quat::sRotation(JPH::Vec3::sAxisX(), 90.0f * kRad), JPH::Quat::sRotation(JPH::Vec3::sAxisX(), -90.0f * kRad),
                                   JPH::Quat::sRotation(JPH::Vec3::sAxisY(), 90.0f * kRad), JPH::Quat::sRotation(JPH::Vec3::sAxisY(), -90.0f * kRad)}) {
            const std::vector<float> d = pose(m, turns, c, JPH::Vec3::sZero());
            float lo = 1e9f, hi = -1e9f;
            for (int b = 0; b < m.nb; ++b) { lo = std::min(lo, d[static_cast<std::size_t>(b) * 12 + 11]); hi = std::max(hi, d[static_cast<std::size_t>(b) * 12 + 11]); }
            if (hi - lo < best_h) { best_h = hi - lo; base = c; }
        }
    }
    JPH::Quat q = base;
    if (scenario == 4) {
        std::vector<std::uint8_t> arm(static_cast<std::size_t>(m.nb), 0);
        for (int b : subtree(m, m.bone("Bip01 R UpperArm"))) arm[static_cast<std::size_t>(b)] = 1;
        float best = -1e9f;
        for (float sgn : {-1.0f, 1.0f}) {
            const std::vector<std::pair<int, JPH::Quat>> tr = {{hb, JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), sgn * 55.0f * kRad)}};
            for (int yaw = 0; yaw < 360; yaw += 5) {
                const JPH::Quat qq = (JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), static_cast<float>(yaw) * kRad) * base).Normalized();
                const std::vector<float> d = pose(m, tr, qq, JPH::Vec3::sZero());
                if (std::fabs(trs(d, fa).rot.RotateAxisX().GetX()) > 0.25f) continue; // the forearm along the wall
                float hx = -1e9f;
                for (const JPH::Vec3& p : hand_points(d, m, hand)) hx = std::max(hx, p.GetX());
                const float score = hx - hitbox_reach_x(d, m, &arm); // the hand nearest the wall, the rest of the body away
                if (score > best) { best = score; q = qq; turns = tr; }
            }
        }
    } else {
        q = face_right_hand_to_wall(m, base, turns);
    }
    std::vector<float> d0 = pose(m, turns, q, JPH::Vec3::sZero());
    float reach = -1e9f, reach_y = 0.0f, low = 1e9f;
    for (const JPH::Vec3& p : hand_points(d0, m, hand)) {
        if (p.GetX() > reach) { reach = p.GetX(); reach_y = p.GetY(); }
    }
    for (int b = 0; b < m.nb; ++b) low = std::min(low, d0[static_cast<std::size_t>(b) * 12 + 11]);
    // Hand and colliders 1 in from the wall, the hand over the middle of the first pane (y 616); feet / back above the floor.
    reach = std::max(reach, hitbox_reach_x(d0, m));
    const float z = kFloorZ + (lying ? 7.0f : 2.0f) - low;
    const std::vector<float> start = pose(m, turns, q, JPH::Vec3(kWallX - 1.0f - reach, 616.0f - reach_y, z));
    jr::KillEvent ev;
    ev.damage = 30.0f;
    ev.force[0] = lying ? 0.0f : (scenario == 1 ? 18000.0f : 9000.0f);
    ev.hit_pos[0] = trs(start, m.bone("Bip01 Spine2")).pos.GetX();
    ev.hit_pos[1] = trs(start, m.bone("Bip01 Spine2")).pos.GetY();
    ev.hit_pos[2] = trs(start, m.bone("Bip01 Spine2")).pos.GetZ();
    void* ent = reinterpret_cast<void*>(0x7600u);
    if (!world.spawn_ragdoll_for_test(360, ent, m.desc, start.data(), ev, 1.0)) {
        CHECK(false);
        world.shutdown();
        return w;
    }
    for (int f = 0; f < 200; ++f) {
        if (lying && (f == 2 || f == 50 || f == 100)) v072::push_lower_arm(world, 360, m, fa, JPH::Vec3(16.0f, 0.0f, 2.0f));
        if (scenario == 1 && f == 15) v072::push_lower_arm(world, 360, m, fa, JPH::Vec3(16.0f, 0.0f, -2.0f));
        world.step(1.0f / 60.0f, 1.0f);
        const std::vector<float> d = draw(world, 360, start, m.nb, 1.0 + f / 60.0);
        float hx = -1e9f;
        for (const JPH::Vec3& p : hand_points(d, m, hand)) {
            w.finite = w.finite && std::isfinite(p.GetX());
            hx = std::max(hx, p.GetX());
        }
        w.hand_x = std::max(w.hand_x, hx);
        if (f >= 180) w.end_hand_x = std::max(w.end_hand_x, hx);
        for (int b = 0; b < m.nb; ++b) {
            if (!in_hand[static_cast<std::size_t>(b)]) w.body_x = std::max(w.body_x, d[static_cast<std::size_t>(b) * 12 + 3]);
        }
    }
    world.shutdown();
    return w;
}

void test_medical_wall(const RealModel& guard) {
    JPH::TriangleList tris;
    const bool real = medical_geometry(tris);
    test_medical_wall_geometry(tris);
    static const char* const kNames[5] = {"falls into the window", "shot hard, arm flung into the window", "arm flung, wrist bent back",
                                          "arm flung, wrist bent palm-wards", "forearm along the wall, wrist bent towards it"};
    float worst_new = -1e9f, worst_old = -1e9f;
    for (int s = 0; s < 5; ++s) {
        const WallRun o = press_into_wall(tris, guard, false, s);
        const WallRun n = press_into_wall(tris, guard, true, s);
        std::printf("sm_medical_1 %s (%s map): fingertips reach x %.2f (settled %.2f), other bones %.2f; v0.7.2 rigid hand: %.2f "
                    "(settled %.2f)  [wall face 1080, far side 1084 / glass 1081]\n", kNames[s], real ? "real" : "rebuilt",
                    n.hand_x, n.end_hand_x, n.body_x, o.hand_x, o.end_hand_x);
        CHECK(n.finite && o.finite);
        CHECK(n.hand_x < kWallX + 1.0f);      // the hand and its fingers stop at the wall (1 in: the glass's own thickness)
        CHECK(n.end_hand_x < kWallX + 0.5f);  // ... and do not rest inside it
        CHECK(n.body_x < kWallX);              // no bone centre in the wall
        worst_new = std::max(worst_new, n.hand_x);
        worst_old = std::max(worst_old, o.hand_x);
    }
    std::printf("sm_medical_1: deepest fingertip v0.8.0 %.2f in into the wall, v0.7.2 %.2f in\n", worst_new - kWallX, worst_old - kWallX);
    CHECK(worst_old > kWallX + 2.0f); // the report: a hand that is not simulated goes through
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Wrists: the hand bends at the wrist within its range, collides, and the dead fingers relax.
// ---------------------------------------------------------------------------------------------------------------------

// The wrist's bend relative to the rest pose (degrees): flex > 0 towards the palm (about the hand's Z), side about its Y.
void wrist_bend(const std::vector<float>& d, const RealModel& m, int fa, int hb, float& flex, float& side) {
    const auto& b = m.desc.bones[static_cast<std::size_t>(hb)];
    const JPH::Quat rest_local = JPH::Quat(b.rest_quat[0], b.rest_quat[1], b.rest_quat[2], b.rest_quat[3]).Normalized();
    const JPH::Quat now_local = (trs(d, fa).rot.Conjugated() * trs(d, hb).rot).Normalized();
    const JPH::Vec3 x = (rest_local.Conjugated() * now_local).Normalized().RotateAxisX();
    flex = std::atan2(x.GetY(), x.GetX()) / kRad;
    side = std::asin(std::clamp(x.GetZ(), -1.0f, 1.0f)) / kRad;
}

void test_wrist_template(const RealModel& m) {
    jr::RagdollTemplate t;
    const std::vector<float> rest = pose(m, {}, JPH::Quat::sIdentity(), JPH::Vec3::sZero());
    CHECK(jr::build_ragdoll_template_from_desc(m.desc, rest.data(), t));
    CHECK(t.hands == 2);
    for (const char* side : {"Bip01 L ", "Bip01 R "}) {
        const int hp = t.bone_to_part[static_cast<std::size_t>(m.bone((std::string(side) + "Hand").c_str()))];
        const int fp = t.bone_to_part[static_cast<std::size_t>(m.bone((std::string(side) + "Forearm").c_str()))];
        CHECK(hp >= 0 && fp >= 0 && hp != fp);
        if (hp < 0 || fp < 0) continue;
        const auto& h = t.parts[static_cast<std::size_t>(hp)];
        const float hm = t.settings->mParts[static_cast<std::size_t>(hp)].mMassPropertiesOverride.mMass;
        const float fm = t.settings->mParts[static_cast<std::size_t>(fp)].mMassPropertiesOverride.mMass;
        std::printf("%sHand: part %d (forearm %d), %.2f kg (forearm %.2f kg), box %.1f x %.1f x %.1f in\n", side, hp, fp, hm, fm,
                    2.0f * h.half_extents[0] * jr::kJoltToSource, 2.0f * h.half_extents[1] * jr::kJoltToSource,
                    2.0f * h.half_extents[2] * jr::kJoltToSource);
        CHECK(h.kind == jr::LimbKind::Hand && h.parent_part == fp);
        CHECK(hm > 0.25f * fm && hm < 0.45f * fm); // a light leaf (35 % of its forearm), not evened out to the forearm's mass
        CHECK(h.half_extents[0] * 2.0f * jr::kJoltToSource > 5.0f); // the palm reaches out to the fingertips
    }
    // wrist_joints = 0: v0.7.2's hands (riding on the forearm).
    jr::RagdollTuning off;
    off.wrist_joints = false;
    jr::RagdollTemplate t0;
    CHECK(jr::build_ragdoll_template_from_desc(m.desc, rest.data(), t0, off));
    CHECK(t0.hands == 0 && t0.parts.size() + 2 == t.parts.size());
}

void test_wrist_bends(const RealModel& m) {
    const int fa = m.bone("Bip01 L Forearm"), hb = m.bone("Bip01 L Hand");
    const std::vector<float> rest = pose(m, {}, JPH::Quat::sIdentity(), JPH::Vec3(0.0f, 0.0f, 400.0f));
    const JPH::Quat hand_rot = trs(rest, hb).rot;
    for (int dir = -1; dir <= 1; dir += 2) { // towards the back of the hand, towards the palm
        jr::PhysicsWorld world;
        std::string err;
        CHECK(world.init(err));
        void* ent = reinterpret_cast<void*>(0x7610u);
        CHECK(world.spawn_ragdoll_for_test(361, ent, m.desc, rest.data(), punch(361), 1.0));
        // Free fall (no world): an equal and opposite pair on hand and forearm along the palm's normal (the hand's Y).
        const JPH::Vec3 n = hand_rot.RotateAxisY() * (1.2f * static_cast<float>(dir));
        const float a[3] = {n.GetX(), n.GetY(), n.GetZ()}, b[3] = {-n.GetX(), -n.GetY(), -n.GetZ()};
        CHECK(world.push_part_for_test(361, world.part_for_bone_for_test(361, hb), a));
        CHECK(world.push_part_for_test(361, world.part_for_bone_for_test(361, fa), b));
        float lo = 1e9f, hi = -1e9f, side = 0.0f, gap = 0.0f;
        bool finite = true;
        for (int f = 0; f < 40; ++f) {
            world.step(1.0f / 60.0f, 1.0f);
            const std::vector<float> d = draw(world, 361, rest, m.nb, 1.0 + f / 60.0);
            float fl = 0.0f, sd = 0.0f;
            wrist_bend(d, m, fa, hb, fl, sd);
            finite = finite && std::isfinite(fl);
            lo = std::min(lo, fl);
            hi = std::max(hi, fl);
            side = std::max(side, std::fabs(sd));
            gap = std::max(gap, joint_gap(d, m, hb));
        }
        world.shutdown();
        std::printf("wrist kicked %s: bend %.1f..%.1f deg (palm-wards +), sideways %.1f, wrist gap %.2f in\n",
                    dir > 0 ? "palm-wards" : "back", lo, hi, side, gap);
        CHECK(finite);
        if (dir > 0) CHECK(hi > 20.0f && hi < 56.0f);   // bends, up to 45 deg (+ a stiff spring's overshoot)
        else CHECK(lo < -20.0f && lo > -60.0f);         // back: up to 48 deg
        CHECK(side < 16.0f);                            // sideways 10 deg
        CHECK(gap < 0.6f);                              // the hand stays on the wrist
    }
}

// Dropped from 1 m, face down then on its back, the arms kicked into the floor: hands and fingers stay above it.
void test_hands_on_floor(const RealModel& m) {
    for (int k = 0; k < 2; ++k) {
        for (int wrists = 0; wrists < 2; ++wrists) {
            jr::PhysicsWorld world;
            load_floor(world);
            jr::PhysicsTuning t = world.tuning();
            t.ragdoll.wrist_joints = wrists != 0;
            world.apply_tuning(t);
            const JPH::Quat q = JPH::Quat::sRotation(JPH::Vec3::sAxisX(), (k ? -90.0f : 90.0f) * kRad);
            const std::vector<float> at0 = pose(m, {}, q, JPH::Vec3::sZero());
            float lowest = 1e9f;
            for (int b = 0; b < m.nb; ++b) lowest = std::min(lowest, at0[static_cast<std::size_t>(b) * 12 + 11]);
            const std::vector<float> start = pose(m, {}, q, JPH::Vec3(0.0f, 0.0f, 40.0f - lowest));
            CHECK(world.spawn_ragdoll_for_test(362, reinterpret_cast<void*>(0x7620u), m.desc, start.data(), punch(362), 1.0));
            std::vector<int> hands = subtree(m, m.bone("Bip01 L Hand"));
            for (int b : subtree(m, m.bone("Bip01 R Hand"))) hands.push_back(b);
            float low = 1e9f, end_low = 1e9f;
            for (int f = 0; f < 180; ++f) {
                if (f == 45) {
                    v072::push_lower_arm(world, 362, m, m.bone("Bip01 L Forearm"), JPH::Vec3(0.0f, 0.0f, -9.0f));
                    v072::push_lower_arm(world, 362, m, m.bone("Bip01 R Forearm"), JPH::Vec3(0.0f, 0.0f, -9.0f));
                }
                world.step(1.0f / 60.0f, 1.0f);
                const std::vector<float> d = draw(world, 362, start, m.nb, 1.0 + f / 60.0);
                for (const JPH::Vec3& p : hand_points(d, m, hands)) {
                    low = std::min(low, p.GetZ());
                    if (f >= 150) end_low = std::min(end_low, p.GetZ());
                }
            }
            world.shutdown();
            std::printf("dropped %s, arms kicked into the floor (%s): fingertips lowest %.2f in, settled %.2f in\n",
                        k ? "on its back" : "face down", wrists ? "v0.8.0 wrists" : "v0.7.2 rigid hands", low, end_low);
            if (wrists) {
                CHECK(low > -1.0f);
                CHECK(end_low > -0.5f);
            }
        }
    }
}

// A splayed, bent-back death pose (a T-pose or gesture hand): the dead fingers go to the template's loose curl within ~1 s,
// smoothly; hand_relax = 0 keeps the death pose; a flinch (alive) keeps the animation's fingers.
void test_dead_hands(const RealModel& m) {
    jr::RagdollTemplate t;
    const std::vector<float> rest = pose(m, {}, JPH::Quat::sIdentity(), JPH::Vec3::sZero());
    CHECK(jr::build_ragdoll_template_from_desc(m.desc, rest.data(), t));
    std::vector<std::pair<int, JPH::Quat>> splay;
    int curls = 0;
    for (const jr::FingerBone& f : t.fingers) {
        if (!f.curl) continue;
        ++curls;
        const bool knuckle = m.desc.bones[static_cast<std::size_t>(f.parent)].name.find("Finger") == std::string::npos;
        const float spread = knuckle ? ((f.studio_bone % 2) ? 18.0f : -18.0f) : 0.0f;
        splay.push_back({f.studio_bone, (JPH::Quat::sRotation(JPH::Vec3::sAxisY(), spread * kRad) *
                                         JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), (knuckle ? 25.0f : -12.0f) * kRad)).Normalized()});
    }
    std::printf("%d finger joints relax in a dead hand (of %zu finger bones)\n", curls, t.fingers.size());
    CHECK(curls >= 20); // 2 x (thumb + 4 fingers) x 2..3 joints
    const std::vector<float> dying = pose(m, splay, JPH::Quat::sIdentity(), JPH::Vec3(0.0f, 0.0f, 3.0f));
    for (int mode = 0; mode < 3; ++mode) { // 0: dead, 1: dead with hand_relax 0, 2: a flinch
        jr::PhysicsWorld world;
        load_floor(world);
        jr::PhysicsTuning tt = world.tuning();
        if (mode == 1) tt.ragdoll.hand_relax = 0.0f;
        world.apply_tuning(tt);
        void* ent = reinterpret_cast<void*>(0x7630u);
        static char key[512];
        const void* hdr = nullptr;
        if (mode == 2) {
            world.register_model_for_test(key, m.desc);
            hdr = key;
        } else {
            CHECK(world.spawn_ragdoll_for_test(363, ent, m.desc, dying.data(), punch(363), 1.0, jr::RagdollMode::Dead,
                                               jr::KnockbackKind::Flight, nullptr, rest.data()));
        }
        float first = 0.0f, end_err = 0.0f, end_pose_err = 0.0f, max_step = 0.0f, gap = 0.0f, flinch_err = 0.0f;
        std::vector<float> prev;
        for (int f = 0; f < 150; ++f) {
            std::vector<float> d = dying;
            if (mode == 2 && f == 3) world.trigger_hit_flinch(punch(363));
            world.on_client_bones(363, 0xFFFFFFFFu, ent, hdr, d.data(), m.nb, 1.0 + f / 60.0);
            for (const jr::FingerBone& fb : t.fingers) {
                const int b = fb.studio_bone;
                const JPH::Quat now = local_rot(d, m, b), death = local_rot(dying, m, b);
                gap = std::max(gap, joint_gap(d, m, b));
                if (f == 0) first = std::max(first, angle_between(now, death));
                if (!prev.empty()) max_step = std::max(max_step, angle_between(now, local_rot(prev, m, b)));
                if (mode == 2) flinch_err = std::max(flinch_err, angle_between(now, death));
                if (f >= 140) {
                    const JPH::Quat want = fb.curl ? JPH::Quat(fb.relax_rot[0], fb.relax_rot[1], fb.relax_rot[2], fb.relax_rot[3]).Normalized()
                                                   : death;
                    end_err = std::max(end_err, angle_between(now, want));
                    end_pose_err = std::max(end_pose_err, angle_between(now, death));
                }
            }
            prev = d;
            world.step(1.0f / 60.0f, 1.0f);
        }
        world.shutdown();
        static const char* const kMode[3] = {"dead", "dead, hand_relax 0", "living, hit"};
        std::printf("fingers (%s): at death %.1f deg from the death pose, settled %.1f deg from the relaxed curl / %.1f from the "
                    "death pose, largest change per frame %.1f deg, finger joint gap %.3f in\n", kMode[mode], first, end_err,
                    end_pose_err, max_step, gap);
        CHECK(gap < 0.05f); // fingers stay on the hand
        if (mode == 0) {
            CHECK(first < 1.0f);        // no snap at the moment of death
            CHECK(end_err < 2.0f);      // the loose curl
            CHECK(end_pose_err > 15.0f);
            CHECK(max_step < 4.0f);     // eased in over ~0.9 s
        } else if (mode == 1) {
            CHECK(end_pose_err < 0.5f); // v0.7.2: the death pose kept
        } else {
            CHECK(flinch_err < 0.5f);   // alive: the animation's fingers
        }
    }
}

// Every humanoid's relaxed fingers curl towards the palm (their tips come in along the hand) and the template keeps the
// hand + finger bones consistent; a few different bodies, dropped dead, keep every finger on its hand.
void test_fingers_all_models(jr::DiskGameFiles& files) {
    static const char* const kSome[] = {
        "models/character/npc/common/security_guard/security_guard.mdl",
        "models/character/npc/common/sabbat_henchman/sabbat_henchman.mdl",
        "models/character/npc/unique/santa_monica/lily/lilydamaged.mdl",
        "models/character/npc/unique/santa_monica/asianvampire/asianvampire.mdl",
        "models/character/npc/unique/giovanni_mansion/victor/victor.mdl",
        "models/character/npc/common/skeleton/skeleton_female.mdl",
    };
    int checked = 0;
    for (const char* path : kSome) {
        RealModel m;
        if (!load_real(files, path, m)) { std::printf("  (%s not found)\n", path); continue; }
        ++checked;
        const std::vector<float> rest = pose(m, {}, JPH::Quat::sIdentity(), JPH::Vec3::sZero());
        jr::RagdollTemplate t;
        CHECK(jr::build_ragdoll_template_from_desc(m.desc, rest.data(), t));
        // The relaxed pose of the hand alone: every finger tip comes in along the hand's X.
        std::vector<std::pair<int, JPH::Quat>> relaxed;
        for (const jr::FingerBone& f : t.fingers) {
            if (!f.curl) continue;
            const auto& b = m.desc.bones[static_cast<std::size_t>(f.studio_bone)];
            const JPH::Quat r0 = JPH::Quat(b.rest_quat[0], b.rest_quat[1], b.rest_quat[2], b.rest_quat[3]).Normalized();
            const JPH::Quat r1 = JPH::Quat(f.relax_rot[0], f.relax_rot[1], f.relax_rot[2], f.relax_rot[3]).Normalized();
            relaxed.push_back({f.studio_bone, (r0.Conjugated() * r1).Normalized()});
        }
        const std::vector<float> rel = pose(m, relaxed, JPH::Quat::sIdentity(), JPH::Vec3::sZero());
        int in_count = 0, tips = 0;
        for (const char* side : {"Bip01 L Hand", "Bip01 R Hand"}) {
            const int hb = m.bone(side);
            if (hb < 0) continue;
            const std::vector<int> hand = subtree(m, hb);
            const jr::BoneTRS h0 = trs(rest, hb), h1 = trs(rel, hb);
            const std::vector<JPH::Vec3> p0 = hand_points(rest, m, hand, true), p1 = hand_points(rel, m, hand, true);
            for (std::size_t i = 0; i < p0.size() && i < p1.size(); ++i) {
                const float x0 = (h0.rot.Conjugated() * (p0[i] - h0.pos)).GetX(), x1 = (h1.rot.Conjugated() * (p1[i] - h1.pos)).GetX();
                ++tips;
                if (x1 < x0 - 0.1f) ++in_count;
            }
        }
        std::printf("  %s: %zu finger bones, %d hands; relaxed: %d of %d finger ends come in towards the palm\n", path, t.fingers.size(),
                    t.hands, in_count, tips);
        CHECK(t.hands == 2);
        CHECK(tips >= 8 && in_count >= tips - 2); // (a thumb tip may move sideways only)
        // Dropped dead and kicked: every finger bone stays on its parent.
        jr::PhysicsWorld world;
        load_floor(world);
        const JPH::Quat on_back = JPH::Quat::sRotation(JPH::Vec3::sAxisX(), -90.0f * kRad);
        const std::vector<float> at0 = pose(m, {}, on_back, JPH::Vec3::sZero());
        float lowest = 1e9f;
        for (int b = 0; b < m.nb; ++b) lowest = std::min(lowest, at0[static_cast<std::size_t>(b) * 12 + 11]);
        const std::vector<float> start = pose(m, {}, on_back, JPH::Vec3(0.0f, 0.0f, 10.0f - lowest));
        CHECK(world.spawn_ragdoll_for_test(364, reinterpret_cast<void*>(0x7640u), m.desc, start.data(), punch(364), 1.0));
        float gap = 0.0f, low = 1e9f;
        for (int f = 0; f < 120; ++f) {
            if (f == 30) {
                v072::push_lower_arm(world, 364, m, m.bone("Bip01 L Forearm"), JPH::Vec3(6.0f, 9.0f, 4.0f));
                v072::push_lower_arm(world, 364, m, m.bone("Bip01 R Forearm"), JPH::Vec3(-6.0f, -9.0f, 4.0f));
            }
            world.step(1.0f / 60.0f, 1.0f);
            const std::vector<float> d = draw(world, 364, start, m.nb, 1.0 + f / 60.0);
            for (const jr::FingerBone& fb : t.fingers) gap = std::max(gap, joint_gap(d, m, fb.studio_bone));
            jr::RagdollProbe p;
            if (world.probe_ragdoll(364, p)) low = std::min(low, p.min_z);
        }
        world.shutdown();
        std::printf("  %s dropped and kicked: finger joint gap %.3f in, lowest %.1f in\n", path, gap, low);
        CHECK(gap < 0.05f);
        CHECK(low > -2.0f);
    }
    CHECK(checked >= 4);
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. Burning vampires' skeletons (IDA, vampire.dll / client.dll: see physics_world.cpp, "burning vampires' skeletons").
// The dead vampire is a Jolt ragdoll; the game's dynamic_prop with skeleton_male/female.mdl follows it (MOVETYPE_FOLLOW,
// bone merge by name) while the body fades out (render fx 27). Its bones come to the plugin's bone pass either merged from
// the body or standing in the prop's own pose: either way it must show the vampire's ragdoll, bone for bone.
// ---------------------------------------------------------------------------------------------------------------------

std::vector<float> stand_on_floor(const RealModel& m, float x, float y) {
    const std::vector<float> at0 = pose(m, {}, JPH::Quat::sIdentity(), JPH::Vec3::sZero());
    float lowest = 1e9f;
    for (int b = 0; b < m.nb; ++b) lowest = std::min(lowest, at0[static_cast<std::size_t>(b) * 12 + 11]);
    return pose(m, {}, JPH::Quat::sIdentity(), JPH::Vec3(x, y, 2.0f - lowest));
}

// The game's bone merge (C_BaseAnimating::BuildTransformations, MOVETYPE_FOLLOW): every bone with a matching name copied.
std::vector<float> bone_merge(const RealModel& skel, const std::vector<float>& skel_own, const RealModel& body, const std::vector<float>& body_bones) {
    std::vector<float> out = skel_own;
    for (int b = 0; b < skel.nb; ++b) {
        const int s = body.bone(skel.desc.bones[static_cast<std::size_t>(b)].name.c_str());
        if (s >= 0) std::memcpy(out.data() + b * 12, body_bones.data() + s * 12, 12 * sizeof(float));
    }
    return out;
}

struct SkelRun {
    float max_err = 0.0f;       // largest distance of a matching skeleton bone from the vampire ragdoll's (inches)
    float max_rot_err = 0.0f;   // ... and turn (degrees)
    float max_gap = 0.0f;       // its other bones (weapon attachments): distance from where their parent puts them
    float pelvis_drop = 0.0f;   // how far the skeleton's pelvis came down
    float pelvis_dx = 0.0f;     // ... and moved along the killing blow (+x)
    bool linked = false;
    bool finite = true;
    jr::SkeletonNote note;
    float merge_gap = -1.0f;    // the debug note: how far the game's own bones for it were from the ragdoll after 0.5 s
};

// The skeleton (index 401) next to a dead vampire (400, killed by a blow along +x); `merged`: its bones come in bone-merged
// from the body, else standing in its own pose where the vampire stood (the report: "stays standing stiff").
SkelRun run_skeleton_follow(const RealModel& vamp, const RealModel& skel, bool merged, int frames = 150) {
    SkelRun r;
    jr::PhysicsWorld world;
    load_floor(world);
    const std::vector<float> vstand = stand_on_floor(vamp, 0.0f, 0.0f), sstand = stand_on_floor(skel, 0.0f, 0.0f);
    jr::KillEvent ev;
    ev.damage = 40.0f;
    ev.force[0] = 6000.0f;
    ev.hit_pos[2] = 50.0f;
    void* vent = reinterpret_cast<void*>(0x7700u);
    void* sent = reinterpret_cast<void*>(0x7701u);
    CHECK(world.spawn_ragdoll_for_test(400, vent, vamp.desc, vstand.data(), ev, 1.0));
    const int sp = skel.bone("Bip01 Pelvis");
    const float z0 = trs(sstand, sp).pos.GetZ(), x0 = trs(sstand, sp).pos.GetX();
    for (int f = 0; f < frames; ++f) {
        const double now = 1.0 + f / 60.0;
        std::vector<float> vb = vstand;
        world.on_client_bones(400, 0x10190u, vent, nullptr, vb.data(), vamp.nb, now);
        std::vector<float> sb = merged ? bone_merge(skel, sstand, vamp, vb) : sstand;
        world.on_client_bones(401, 0x10191u, sent, skel.buf.data(), sb.data(), skel.nb, now);
        r.linked = r.linked || world.skeleton_source(401) == 400;
        for (int b = 0; b < skel.nb; ++b) {
            for (int k = 0; k < 12; ++k) r.finite = r.finite && std::isfinite(sb[static_cast<std::size_t>(b) * 12 + k]);
            const int s = vamp.bone(skel.desc.bones[static_cast<std::size_t>(b)].name.c_str());
            if (s >= 0) {
                r.max_err = std::max(r.max_err, (trs(sb, b).pos - trs(vb, s).pos).Length());
                r.max_rot_err = std::max(r.max_rot_err, angle_between(trs(sb, b).rot, trs(vb, s).rot));
            } else if (skel.desc.bones[static_cast<std::size_t>(b)].parent >= 0) {
                r.max_gap = std::max(r.max_gap, joint_gap(sb, skel, b));
            }
        }
        r.pelvis_drop = std::max(r.pelvis_drop, z0 - trs(sb, sp).pos.GetZ());
        r.pelvis_dx = trs(sb, sp).pos.GetX() - x0;
        world.step(1.0f / 60.0f, 1.0f);
    }
    float mn[3], mx[3];
    jr::RagdollProbe p;
    const bool bounds = world.get_ragdoll_world_bounds(sent, mn, mx) && world.probe_ragdoll(400, p);
    CHECK(bounds); // the skeleton is drawn (and culled) where the vampire's ragdoll lies
    if (bounds) CHECK(p.center[0] > mn[0] && p.center[0] < mx[0] && p.center[2] > mn[2] && p.center[2] < mx[2]);
    CHECK(world.take_skeleton_note(r.note));
    jr::SkeletonNote merge;
    CHECK(world.take_skeleton_note(merge) && merge.merge_gap >= 0.0f && merge.source_index == 400);
    r.merge_gap = merge.merge_gap;
    world.remove_entity(401); // the game removes the burnt-out skeleton after 3.5 s
    CHECK(world.skeleton_link_count() == 0);
    CHECK(world.entity_ragdoll_mode(400) == jr::RagdollMode::Dead && world.active_ragdoll_count() == 1);
    world.shutdown();
    return r;
}

void test_skeleton_models(jr::DiskGameFiles& files, RealModel& male, RealModel& female) {
    const bool have_m = load_real(files, "models/character/npc/common/skeleton/skeleton_male.mdl", male);
    const bool have_f = load_real(files, "models/character/npc/common/skeleton/skeleton_female.mdl", female);
    CHECK(have_m && have_f);
    for (RealModel* m : {&male, &female}) {
        if (m->nb == 0) continue;
        std::string name;
        CHECK(jr::read_studio_model_name(m->buf.data(), name));
        jr::RagdollTemplate t;
        const std::vector<float> rest = pose(*m, {}, JPH::Quat::sIdentity(), JPH::Vec3::sZero());
        CHECK(jr::build_ragdoll_template_from_desc(m->desc, rest.data(), t));
        std::printf("%s: %d bones, %zu hitboxes; ragdoll %zu parts, %d rest-pose joints, %d hands, %zu finger bones\n", name.c_str(),
                    m->nb, m->desc.hitboxes.size(), t.parts.size(), t.anatomical_joints, t.hands, t.fingers.size());
        CHECK(name.find("npc/common/skeleton/skeleton_") != std::string::npos); // what skeleton_models matches by default
        CHECK(t.parts.size() >= 14 && t.anatomical && t.hands == 2); // no feet hitboxes on the skeletons
    }
}

void test_vampire_skeletons(jr::DiskGameFiles& files) {
    RealModel male, female, henchman, lily, guard;
    test_skeleton_models(files, male, female);
    const bool have_v = load_real(files, "models/character/npc/common/sabbat_henchman/sabbat_henchman.mdl", henchman);
    const bool have_l = load_real(files, "models/character/npc/unique/santa_monica/lily/lilydamaged.mdl", lily);
    load_real(files, "models/character/npc/common/security_guard/security_guard.mdl", guard);
    CHECK(have_v && have_l);
    if (!have_v || male.nb == 0) return;

    // a) Follows the vampire's ragdoll, bone for bone, whether the game merged its bones or left it standing.
    for (int merged = 0; merged < 2; ++merged) {
        for (int who = 0; who < 2; ++who) {
            const RealModel& v = who ? lily : henchman;
            const RealModel& s = who ? female : male;
            if (v.nb == 0 || s.nb == 0) continue;
            const SkelRun r = run_skeleton_follow(v, s, merged != 0);
            std::printf("%s skeleton (%s): linked %s (pelvis %.1f in apart, %d of %d bones by name), off the ragdoll %.3f in / %.2f "
                        "deg, other bones off %.3f in; fell %.1f in, moved %.1f in along the blow\n", who ? "female" : "male",
                        merged ? "bones merged by the game" : "standing in its own pose", r.linked ? "yes" : "no", r.note.pelvis_gap,
                        r.note.mapped_bones, r.note.total_bones, r.max_err, r.max_rot_err, r.max_gap, r.pelvis_drop, r.pelvis_dx);
            CHECK(r.linked && r.finite);
            CHECK(r.note.source_index == 400 && !r.note.own_ragdoll);
            CHECK(r.note.mapped_bones >= s.nb - 4);
            CHECK(r.max_err < 0.01f && r.max_rot_err < 0.1f);
            CHECK(r.max_gap < 0.01f);
            CHECK(r.pelvis_drop > 20.0f); // it collapses with the body
            std::printf("  debug note: the game's bones for it %.1f in from the ragdoll after 0.5 s\n", r.merge_gap);
            CHECK(merged ? r.merge_gap < 0.05f : r.merge_gap > 6.0f); // tells in game which of the two it is
        }
    }

    // b) The vampire's ragdoll goes first (removed): the skeleton goes on with a ragdoll of its own from the pose it showed,
    // with the motion it had.
    {
        jr::PhysicsWorld world;
        load_floor(world);
        const std::vector<float> vstand = stand_on_floor(henchman, 0.0f, 0.0f), sstand = stand_on_floor(male, 0.0f, 0.0f);
        jr::KillEvent ev;
        ev.damage = 40.0f;
        ev.force[0] = 6000.0f;
        ev.hit_pos[2] = 50.0f;
        void* vent = reinterpret_cast<void*>(0x7710u);
        void* sent = reinterpret_cast<void*>(0x7711u);
        CHECK(world.spawn_ragdoll_for_test(400, vent, henchman.desc, vstand.data(), ev, 1.0));
        const int sp = male.bone("Bip01 Pelvis");
        std::vector<float> last, before_last;
        float jump = 0.0f, speed_before = 0.0f, speed_after = 0.0f, low = 1e9f;
        bool own = false, finite = true;
        for (int f = 0; f < 150; ++f) {
            const double now = 1.0 + f / 60.0;
            if (f < 12) {
                std::vector<float> vb = vstand;
                world.on_client_bones(400, 0x10190u, vent, nullptr, vb.data(), henchman.nb, now);
            } else if (f == 12) {
                world.remove_entity(400); // falling, ~0.2 s after the death
            }
            std::vector<float> sb = sstand;
            world.on_client_bones(401, 0x10191u, sent, male.buf.data(), sb.data(), male.nb, now);
            for (float x : sb) finite = finite && std::isfinite(x);
            if (f == 12) {
                own = world.active_ragdoll_count() == 1 && world.entity_ragdoll_mode(401) == jr::RagdollMode::Dead &&
                      world.skeleton_source(401) < 0;
                for (int b = 0; b < male.nb; ++b) jump = std::max(jump, (trs(sb, b).pos - trs(last, b).pos).Length());
                speed_before = (trs(last, sp).pos - trs(before_last, sp).pos).Length() * 60.0f;
            }
            if (f == 14) speed_after = (trs(sb, sp).pos - trs(last, sp).pos).Length() * 60.0f;
            if (f > 12) low = std::min(low, trs(sb, sp).pos.GetZ());
            before_last = last;
            last = sb;
            world.step(1.0f / 60.0f, 1.0f);
        }
        jr::SkeletonNote n1, n2;
        CHECK(world.take_skeleton_note(n1) && world.take_skeleton_note(n2));
        std::printf("skeleton, vampire removed while falling: own ragdoll %s (note: %s), largest bone jump %.2f in, pelvis %.0f in/s "
                    "before, %.0f in/s after, pelvis lowest %.1f in\n", own ? "yes" : "no", n2.own_ragdoll ? "own" : "-", jump,
                    speed_before, speed_after, low);
        CHECK(own && finite && n1.source_index == 400 && n2.own_ragdoll);
        CHECK(jump < 1.5f);                                // no pop: it starts from the pose it was showing
        CHECK(speed_after > 0.5f * speed_before && speed_before > 10.0f); // and keeps falling
        CHECK(low > 0.0f);                                 // onto the floor, not through it
        world.remove_entity(401);
        CHECK(world.active_ragdoll_count() == 0 && world.skeleton_link_count() == 0);
        world.shutdown();
    }

    // c) No vampire ragdoll to follow (the body was never a Jolt ragdoll, e.g. scripted or out of range): after
    // skeleton_wait the skeleton gets its own, pushed by the nearest recent kill.
    {
        jr::PhysicsWorld world;
        load_floor(world);
        const std::vector<float> sstand = stand_on_floor(male, 200.0f, 0.0f);
        jr::KillEvent ev;
        ev.entity_index = 410; // the vampire (its body stays as the game draws it)
        ev.damage = 40.0f;
        ev.force[0] = 8000.0f;
        ev.hit_pos[0] = 200.0f;
        ev.hit_pos[2] = 50.0f;
        world.queue_ragdoll(ev);
        void* sent = reinterpret_cast<void*>(0x7721u);
        const int sp = male.bone("Bip01 Pelvis");
        const float x0 = trs(sstand, sp).pos.GetX(), z0 = trs(sstand, sp).pos.GetZ();
        float untouched = 0.0f, dx = 0.0f, drop = 0.0f;
        int own_at = -1;
        for (int f = 0; f < 120; ++f) {
            std::vector<float> sb = sstand;
            world.on_client_bones(411, 0x1019Bu, sent, male.buf.data(), sb.data(), male.nb, 1.0 + f / 60.0);
            if (own_at < 0 && world.entity_ragdoll_mode(411) == jr::RagdollMode::Dead && world.active_ragdoll_count() > 0) own_at = f;
            if (own_at < 0) {
                for (std::size_t i = 0; i < sb.size(); ++i) untouched = std::max(untouched, std::fabs(sb[i] - sstand[i]));
            }
            dx = trs(sb, sp).pos.GetX() - x0;
            drop = std::max(drop, z0 - trs(sb, sp).pos.GetZ());
            world.step(1.0f / 60.0f, 1.0f);
        }
        jr::SkeletonNote n;
        CHECK(world.take_skeleton_note(n));
        std::printf("skeleton without a vampire ragdoll: game's bones kept %.2f s (max change %.3f), then its own ragdoll (note: %s); "
                    "fell %.1f in, pushed %.1f in along the blow\n", own_at / 60.0f, untouched, n.own_ragdoll ? "own" : "-", drop, dx);
        CHECK(own_at >= 13 && own_at <= 17); // skeleton_wait 0.25 s
        CHECK(untouched < 1e-4f && n.own_ragdoll && n.source_index < 0);
        CHECK(drop > 20.0f && dx > 3.0f);
        world.remove_entity(411);
        CHECK(world.active_ragdoll_count() == 0);
        world.shutdown();
    }

    // d) skeleton_ragdolls = 0: the game's own bones; other models (a guard) are never taken for a skeleton.
    {
        jr::PhysicsWorld world;
        load_floor(world);
        jr::PhysicsTuning t = world.tuning();
        t.skeleton_ragdolls = false;
        world.apply_tuning(t);
        const std::vector<float> sstand = stand_on_floor(male, 0.0f, 0.0f);
        float changed = 0.0f;
        for (int f = 0; f < 40; ++f) {
            std::vector<float> sb = sstand;
            world.on_client_bones(421, 0x1019Cu, reinterpret_cast<void*>(0x7731u), male.buf.data(), sb.data(), male.nb, 1.0 + f / 60.0);
            for (std::size_t i = 0; i < sb.size(); ++i) changed = std::max(changed, std::fabs(sb[i] - sstand[i]));
            world.step(1.0f / 60.0f, 1.0f);
        }
        CHECK(changed == 0.0f && world.active_ragdoll_count() == 0 && world.skeleton_link_count() == 0);
        t.skeleton_ragdolls = true;
        world.apply_tuning(t);
        if (guard.nb > 0) {
            const std::vector<float> gstand = stand_on_floor(guard, 0.0f, 0.0f);
            changed = 0.0f;
            for (int f = 0; f < 40; ++f) {
                std::vector<float> gb = gstand;
                world.on_client_bones(422, 0x1019Du, reinterpret_cast<void*>(0x7732u), guard.buf.data(), gb.data(), guard.nb, 2.0 + f / 60.0);
                for (std::size_t i = 0; i < gb.size(); ++i) changed = std::max(changed, std::fabs(gb[i] - gstand[i]));
                world.step(1.0f / 60.0f, 1.0f);
            }
            CHECK(changed == 0.0f && world.active_ragdoll_count() == 0 && world.skeleton_link_count() == 0);
        }
        std::printf("skeleton_ragdolls = 0 and a living guard: bones untouched\n");
        world.shutdown();
    }

    // e) Review regressions: exact m_hAimEnt follow-target linking (far away / decoy corpse / pending kill / zero hit_pos),
    //    partial computed_bits on skeleton, apply_tuning disabling skeleton_ragdolls, and negative-w finger rest_quat.
    {
        // Fake client C_BaseEntity buffer with m_pOuter == self (+0x1CC) and m_hAimEnt (+0x188).
        alignas(16) unsigned char fake_skel_ent[0x220] = {};
        auto init_fake_ent = [](unsigned char* buf, std::uint32_t aim_handle) {
            std::memset(buf, 0, 0x220);
            void* self = buf;
            std::memcpy(buf + 0x1CC, &self, sizeof(self));
            std::memcpy(buf + 0x188, &aim_handle, sizeof(aim_handle));
        };

        // e1) Target vampire 430 is 220 in away (> skeleton_link_radius 96 in) while decoy vampire 431 is right at (0,0,0):
        //     skeleton 432 with m_hAimEnt -> 430 must link to 430, never steal decoy 431.
        jr::PhysicsWorld world;
        load_floor(world);
        const std::vector<float> v_far = stand_on_floor(henchman, 220.0f, 0.0f);
        const std::vector<float> v_decoy = stand_on_floor(henchman, 0.0f, 0.0f);
        const std::vector<float> s_at0 = stand_on_floor(male, 0.0f, 0.0f);
        const std::uint32_t h_far = (1u << 13) | 430u;
        const std::uint32_t h_decoy = (1u << 13) | 431u;
        jr::KillEvent ev_far; ev_far.entity_handle = h_far; ev_far.damage = 40.0f; ev_far.force[0] = 4000.0f;
        jr::KillEvent ev_decoy; ev_decoy.entity_handle = h_decoy; ev_decoy.damage = 40.0f;
        CHECK(world.spawn_ragdoll_for_test(430, reinterpret_cast<void*>(0x7740u), henchman.desc, v_far.data(), ev_far, 1.0));
        CHECK(world.spawn_ragdoll_for_test(431, reinterpret_cast<void*>(0x7741u), henchman.desc, v_decoy.data(), ev_decoy, 1.0));
        init_fake_ent(fake_skel_ent, h_far);
        std::vector<float> sb = s_at0;
        // Pass partial computed_bits with unmapped / unbuilt bones zeroed out to verify rest-pose fallback safety.
        std::uint32_t bits[12] = {};
        const int sp = male.bone("Bip01 Pelvis");
        if (sp >= 0) bits[sp >> 5] |= 1u << (sp & 31);
        for (int b = 0; b < male.nb; ++b) {
            if (((bits[b >> 5] >> (b & 31)) & 1u) == 0) std::memset(sb.data() + b * 12, 0, 12 * sizeof(float));
        }
        world.on_client_bones(432, (1u << 13) | 432u, fake_skel_ent, male.buf.data(), sb.data(), male.nb, 1.0, bits);
        CHECK(world.skeleton_source(432) == 430);
        bool all_finite = true;
        for (float x : sb) all_finite = all_finite && std::isfinite(x);
        CHECK(all_finite);
        CHECK(trs(sb, sp).pos.GetX() > 180.0f); // snapped to far vampire 430, not decoy 431
        float mn[3], mx[3];
        CHECK(world.get_ragdoll_world_bounds(fake_skel_ent, mn, mx));
        // Disabling skeleton_ragdolls via apply_tuning clears active links and bounds forwarding immediately.
        jr::PhysicsTuning t = world.tuning();
        t.skeleton_ragdolls = false;
        world.apply_tuning(t);
        CHECK(world.skeleton_link_count() == 0);
        CHECK(!world.get_ragdoll_world_bounds(fake_skel_ent, mn, mx));
        world.shutdown();

        // e2) Target vampire 440 is in pending_kills_ while decoy 441 is already dead right next to skeleton 442:
        //     skeleton 442 must wait for 440 instead of stealing 441.
        {
            jr::PhysicsWorld w2;
            load_floor(w2);
            const std::uint32_t h_pend = (2u << 13) | 440u;
            const std::uint32_t h_dec = (2u << 13) | 441u;
            jr::KillEvent evp; evp.entity_index = 440; evp.entity_handle = h_pend; evp.damage = 50.0f; evp.force[0] = 7000.0f;
            jr::KillEvent evd; evd.entity_handle = h_dec; evd.damage = 40.0f;
            CHECK(w2.spawn_ragdoll_for_test(441, reinterpret_cast<void*>(0x7751u), henchman.desc, v_decoy.data(), evd, 1.0));
            w2.queue_ragdoll(evp); // 440 pending, not instantiated yet
            init_fake_ent(fake_skel_ent, h_pend);
            std::vector<float> sb2 = s_at0;
            w2.on_client_bones(442, (2u << 13) | 442u, fake_skel_ent, male.buf.data(), sb2.data(), male.nb, 1.0);
            CHECK(w2.skeleton_source(442) < 0); // did NOT steal decoy 441
            // Now let skeleton_wait elapse without 440 spawning: exact zero-hit_pos kill from 440 must still push 442!
            const float x0 = trs(s_at0, sp).pos.GetX();
            for (int f = 1; f < 60; ++f) {
                sb2 = s_at0;
                w2.on_client_bones(442, (2u << 13) | 442u, fake_skel_ent, male.buf.data(), sb2.data(), male.nb, 1.0 + f / 60.0);
                w2.step(1.0f / 60.0f, 1.0f);
            }
            CHECK(w2.entity_ragdoll_mode(442) == jr::RagdollMode::Dead && w2.active_ragdoll_count() == 2);
            CHECK(trs(sb2, sp).pos.GetX() - x0 > 3.0f); // received 440's zero-hit_pos force along +x
            w2.shutdown();
        }
    }

    // f) Negative-w finger rest_quat hemisphere invariance and hand-hit impulse routing to forearm.
    if (guard.nb > 0) {
        jr::StudioModelDesc neg = guard.desc;
        for (auto& b : neg.bones) {
            if (b.name.find("Finger") != std::string::npos && b.has_rest) {
                for (int k = 0; k < 4; ++k) b.rest_quat[k] = -b.rest_quat[k];
            }
        }
        const std::vector<float> rest = pose(guard, {}, JPH::Quat::sIdentity(), JPH::Vec3::sZero());
        jr::RagdollTemplate t_pos, t_neg;
        CHECK(jr::build_ragdoll_template_from_desc(guard.desc, rest.data(), t_pos));
        CHECK(jr::build_ragdoll_template_from_desc(neg, rest.data(), t_neg));
        CHECK(t_pos.fingers.size() == t_neg.fingers.size() && !t_pos.fingers.empty());
        float max_diff = 0.0f;
        for (std::size_t i = 0; i < t_pos.fingers.size(); ++i) {
            const JPH::Quat qa(t_pos.fingers[i].relax_rot[0], t_pos.fingers[i].relax_rot[1], t_pos.fingers[i].relax_rot[2], t_pos.fingers[i].relax_rot[3]);
            const JPH::Quat qb(t_neg.fingers[i].relax_rot[0], t_neg.fingers[i].relax_rot[1], t_neg.fingers[i].relax_rot[2], t_neg.fingers[i].relax_rot[3]);
            max_diff = std::max(max_diff, angle_between(qa, qb));
        }
        CHECK(max_diff < 0.05f);

        // Heavy killing hit right on Bip01 R Hand: routes impulse to forearm, wrist stays intact and body moves.
        jr::PhysicsWorld w3;
        load_floor(w3);
        const std::vector<float> gstand = stand_on_floor(guard, 0.0f, 0.0f);
        const int rhand = guard.bone("Bip01 R Hand");
        const JPH::Vec3 hp = trs(gstand, rhand).pos;
        jr::KillEvent hev;
        hev.damage = 80.0f;
        hev.impulse_mult = 2.0f;
        hev.force[0] = 15000.0f;
        hev.hit_pos[0] = hp.GetX(); hev.hit_pos[1] = hp.GetY(); hev.hit_pos[2] = hp.GetZ();
        CHECK(w3.spawn_ragdoll_for_test(450, reinterpret_cast<void*>(0x7760u), guard.desc, gstand.data(), hev, 1.0));
        float max_wgap = 0.0f;
        std::vector<float> gd = gstand;
        for (int f = 0; f < 40; ++f) {
            w3.step(1.0f / 60.0f, 1.0f);
            gd = draw(w3, 450, gstand, guard.nb, 1.0 + f / 60.0);
            max_wgap = std::max(max_wgap, joint_gap(gd, guard, rhand));
        }
        const int gpel = guard.bone("Bip01 Pelvis");
        CHECK(max_wgap < 1.2f);
        CHECK(trs(gd, gpel).pos.GetX() - trs(gstand, gpel).pos.GetX() > 4.0f);
        std::printf("review fixes: m_hAimEnt follow/pending/zero-hit_pos ok, -w finger diff %.3f deg, hand-hit wrist gap %.2f in\n",
                    max_diff, max_wgap);
        w3.shutdown();
    }
}

// Repeated player pushing over a prone/supine guard on a single-sided floor slab: forearms and hands never tunnel
// through the floor or fold shut into the upper arm after settling.
void test_arm_stump_push_stress(const RealModel& m) {
    const int lu = m.bone("Bip01 L UpperArm"), lf = m.bone("Bip01 L Forearm"), lh = m.bone("Bip01 L Hand");
    const int ru = m.bone("Bip01 R UpperArm"), rf = m.bone("Bip01 R Forearm"), rh = m.bone("Bip01 R Hand");
    const int lf1 = m.bone("Bip01 L Finger22"), rf1 = m.bone("Bip01 R Finger22");
    float worst_z = 1e9f, worst_flex = -1e9f;
    bool finite = true;
    for (int trial = 0; trial < 3; ++trial) {
        jr::PhysicsWorld world;
        load_floor(world);
        const JPH::Quat rot = (trial == 0) ? JPH::Quat::sRotation(JPH::Vec3::sAxisX(), 90.0f * kRad)
                            : (trial == 1) ? JPH::Quat::sRotation(JPH::Vec3::sAxisX(), -90.0f * kRad)
                                           : JPH::Quat::sIdentity();
        const std::vector<float> start = pose(m, {}, rot, JPH::Vec3(0.0f, 0.0f, (trial == 2) ? 3.0f : 10.0f));
        jr::KillEvent ev = punch(370 + trial);
        ev.force[0] = 3000.0f * std::cos(trial * 1.1f);
        ev.force[1] = 3000.0f * std::sin(trial * 1.1f);
        CHECK(world.spawn_ragdoll_for_test(370 + trial, reinterpret_cast<void*>(0x7650u + trial), m.desc, start.data(), ev, 1.0));
        double now = 1.0;
        for (int f = 0; f < 90; ++f) { world.step(1.0f / 60.0f, 1.0f); now += 1.0 / 60.0; }
        jr::PlayerProxy pl;
        pl.valid = true;
        for (int pass = 0; pass < 15; ++pass) {
            jr::RagdollProbe p;
            world.probe_ragdoll(370 + trial, p);
            float target[3] = {p.center[0], p.center[1], p.center[2]};
            if (pass % 3 == 1) world.ragdoll_part_position(370 + trial, world.part_for_bone_for_test(370 + trial, (pass & 1) ? lf : rf), target);
            const float ang = trial * 1.7f + pass * 0.93f;
            const float dx = std::cos(ang), dy = std::sin(ang);
            const float speed = (pass % 3 == 0) ? 90.0f : (pass % 3 == 1) ? 180.0f : 260.0f;
            pl.height = (pass % 3 == 0) ? 44.0f : 72.0f;
            const int steps = std::max(18, static_cast<int>(100.0f / speed * 60.0f));
            for (int f = 0; f <= steps; ++f) {
                const float s = -50.0f + 100.0f * (static_cast<float>(f) / static_cast<float>(steps));
                pl.origin[0] = target[0] + dx * s;
                pl.origin[1] = target[1] + dy * s;
                pl.origin[2] = 0.0f;
                world.set_player(pl);
                world.step(1.0f / 60.0f, 1.0f);
                now += 1.0 / 60.0;
            }
            if ((pass + 1) % 5 == 0) {
                pl.valid = false;
                world.set_player(pl);
                for (int f = 0; f < 60; ++f) { world.step(1.0f / 60.0f, 1.0f); now += 1.0 / 60.0; }
                const std::vector<float> d = draw(world, 370 + trial, start, m.nb, now);
                for (int side = 0; side < 2; ++side) {
                    const int u = side ? ru : lu, fa = side ? rf : lf, h = side ? rh : lh, ft = side ? rf1 : lf1;
                    const float z = std::min(trs(d, fa).pos.GetZ(), std::min(trs(d, h).pos.GetZ(), trs(d, ft).pos.GetZ()));
                    const float fl = v072::hinge_flex(d, u, fa);
                    finite = finite && std::isfinite(z) && std::isfinite(fl);
                    worst_z = std::min(worst_z, z);
                    worst_flex = std::max(worst_flex, fl);
                }
                pl.valid = true;
            }
        }
        world.shutdown();
    }
    std::printf("arm push stress (3 trials x 15 passes): settled arm/hand z >= %.2f in, max elbow flex %.1f deg\n",
                worst_z, worst_flex);
    CHECK(finite);
    CHECK(worst_z > -1.8f);     // no forearm/hand trapped under the single-sided floor
    CHECK(worst_flex < 130.0f); // no forearm folded shut inside the upper arm
}

void test_v080() {
    {
        jr::PhysicsWorld world;
        std::string err;
        CHECK(world.init(err));
        CHECK(world.tuning().ragdoll.wrist_joints && world.tuning().ragdoll.hand_relax == 1.0f && world.tuning().skeleton_ragdolls);
        world.shutdown();
    }
    if (!kGame[0]) {
        std::printf("v0.8.0 real-model tests skipped: pass --game <vtmb-dir> or set VTMB_GAME_DIR\n");
        return;
    }
    jr::DiskGameFiles files(kGame, {"Unofficial_Patch", "Vampire"});
    RealModel guard;
    if (!load_real(files, "models/character/npc/common/security_guard/security_guard.mdl", guard)) {
        std::printf("v0.8.0 tests skipped: VTMB not found at %s\n", kGame);
        return;
    }
    test_wrist_template(guard);
    test_wrist_bends(guard);
    test_hands_on_floor(guard);
    test_arm_stump_push_stress(guard);
    test_dead_hands(guard);
    test_medical_wall(guard);
    test_fingers_all_models(files);
    test_vampire_skeletons(files);
}

} // namespace v080


// ======================================================================================================================
// v0.8.1: living characters (hit reactions, stumble transitions) and corpses that weigh something
// ======================================================================================================================
namespace v081 {

char g_live_key[512] = {}; // a stand-in studiohdr_t* for the synthetic rig

// The synthetic rig stands facing +x (its left hip at +y). Bones: 1 pelvis, 2 spine, 3 chest, 4 head, 5/6/7 left arm,
// 8/9/10 right arm, 11/12/13 left leg, 14/15/16 right leg.
std::vector<float> standing(const Rig& rig, const JPH::Vec3& at = JPH::Vec3::sZero()) {
    std::vector<float> b;
    rig.body(at, 0.0f, 38.0f, 0.0f, b);
    return b;
}

// A shot arriving from the front (it travels towards -x) at `at`.
jr::KillEvent shot_at(int idx, const JPH::Vec3& at, const JPH::Vec3& travel = JPH::Vec3(-1.0f, 0.0f, 0.0f), float damage = 25.0f) {
    jr::KillEvent ev;
    ev.entity_index = idx;
    ev.damage = damage;
    ev.hit_kind = static_cast<std::uint8_t>(jr::HitKind::Bullet);
    for (int k = 0; k < 3; ++k) {
        ev.hit_pos[k] = at[static_cast<JPH::uint>(k)];
        ev.force[k] = travel[static_cast<JPH::uint>(k)] * 3000.0f;
    }
    return ev;
}

struct LiveRun {
    std::vector<std::vector<float>> shown, anim;
    int hit_frame = 6;
    float fps = 60.0f;
    // largest offset of a bone from the animation, and when it came
    float off(const Rig& rig, int bone, float* when = nullptr) const {
        float best = 0.0f;
        for (std::size_t f = 0; f < shown.size(); ++f) {
            const float d = (rig.pos(shown[f], bone) - rig.pos(anim[f], bone)).Length();
            if (d > best) {
                best = d;
                if (when) *when = static_cast<float>(static_cast<int>(f) - hit_frame) / fps;
            }
        }
        return best;
    }
    JPH::Vec3 offset_at(const Rig& rig, int bone, float seconds) const {
        const std::size_t f = std::min(shown.size() - 1, static_cast<std::size_t>(hit_frame + static_cast<int>(seconds * fps + 0.5f)));
        return rig.pos(shown[f], bone) - rig.pos(anim[f], bone);
    }
    // How sharply the added motion changes: the largest second difference of any listed bone's offset, per frame.
    float jerk(const Rig& rig, std::initializer_list<int> bones) const {
        float worst = 0.0f;
        for (std::size_t f = 2; f < shown.size(); ++f) {
            for (int b : bones) {
                const JPH::Vec3 a = rig.pos(shown[f], b) - rig.pos(anim[f], b);
                const JPH::Vec3 m = rig.pos(shown[f - 1], b) - rig.pos(anim[f - 1], b);
                const JPH::Vec3 z = rig.pos(shown[f - 2], b) - rig.pos(anim[f - 2], b);
                worst = std::max(worst, (a - m * 2.0f + z).Length());
            }
        }
        return worst;
    }
    float feet(const Rig& rig) const { return std::max(off(rig, 13), off(rig, 16)); }
    float limb(const Rig& rig) const {
        float e = 0.0f;
        for (const auto& s : shown) e = std::max(e, rig.limb_error(s));
        return e;
    }
    float last_residual(const Rig& rig) const { return rig.pose_diff(shown.back(), anim.back()); }
    float back_after(const Rig& rig) const { // seconds after the hit until the pose is the animation's again
        for (std::size_t f = shown.size(); f > 0; --f) {
            if (rig.pose_diff(shown[f - 1], anim[f - 1]) > 0.02f) return static_cast<float>(static_cast<int>(f) - hit_frame) / fps;
        }
        return 0.0f;
    }
};

// hits: (frame, event). running: the NPC runs in place of standing.
LiveRun live_run(const Rig& rig, const std::vector<std::pair<int, jr::KillEvent>>& hits, float fps = 60.0f, float seconds = 3.0f,
                 bool running = false) {
    LiveRun out;
    out.fps = fps;
    out.hit_frame = hits.empty() ? 0 : hits.front().first;
    jr::PhysicsWorld world;
    load_floor(world);
    world.register_model_for_test(g_live_key, rig.desc);
    void* ent = reinterpret_cast<void*>(0x8100u);
    const int frames = static_cast<int>(seconds * fps);
    for (int f = 0; f < frames; ++f) {
        const double now = 1.0 + f / static_cast<double>(fps);
        std::vector<float> a;
        if (running) rig.run(now, JPH::Vec3::sZero(), a); else a = standing(rig);
        std::vector<float> s = a;
        for (const auto& h : hits) {
            if (h.first == f) world.trigger_hit_flinch(h.second);
        }
        world.on_client_bones(810, 70, ent, g_live_key, s.data(), rig.nb, now);
        out.anim.push_back(std::move(a));
        out.shown.push_back(std::move(s));
        world.step(1.0f / fps, 1.0f);
    }
    CHECK(world.active_ragdoll_count() == 0); // a living character is never simulated for a hit
    world.shutdown();
    return out;
}

void test_zones() {
    Rig rig;
    jr::ReactRig rr;
    std::vector<std::string> names;
    std::vector<int> parents;
    for (const auto& b : rig.desc.bones) { names.push_back(b.name); parents.push_back(b.parent); }
    CHECK(jr::build_react_rig(names, parents, rr));
    const std::vector<float> pose = standing(rig);
    std::vector<jr::BoneTRS> w;
    for (int b = 0; b < rig.nb; ++b) w.push_back(jr::trs_from_mat3x4(pose.data() + b * 12));
    struct Case { float p[3]; jr::ReactZone zone; };
    const Case cases[] = {
        {{4, 0, 67}, jr::ReactZone::Head},      {{5, 0, 55}, jr::ReactZone::Chest},  {{5, 0, 43}, jr::ReactZone::Gut},
        {{3, 9, 55}, jr::ReactZone::ShoulderL}, {{3, -9, 55}, jr::ReactZone::ShoulderR},
        {{2, 11, 40}, jr::ReactZone::ArmL},     {{2, -11, 40}, jr::ReactZone::ArmR},
        {{3, 4, 14}, jr::ReactZone::LegL},      {{3, -4, 24}, jr::ReactZone::LegR},  {{500, 0, 0}, jr::ReactZone::Chest},
    };
    for (const Case& c : cases) {
        const jr::ReactZone z = jr::HitReaction::classify(rr, w, c.p, true);
        if (z != c.zone) std::printf("zone at %.0f %.0f %.0f: %d, wanted %d\n", c.p[0], c.p[1], c.p[2], int(z), int(c.zone));
        CHECK(z == c.zone);
    }
    // A model without legs (a view model, a prop) gets no reactions.
    names.resize(11);
    parents.resize(11);
    CHECK(!jr::build_react_rig(names, parents, rr));
}

void test_hit_reactions() {
    Rig rig;
    const JPH::Vec3 chest(5.0f, 0.0f, 55.0f), head(4.0f, 0.0f, 67.0f), gut(5.0f, 0.0f, 43.0f), hand(2.0f, 11.0f, 37.0f),
        leg(3.0f, 4.0f, 20.0f);
    const LiveRun c = live_run(rig, {{6, shot_at(810, chest)}});
    float chest_when = 0.0f, head_when = 0.0f;
    const float chest_off = c.off(rig, 3, &chest_when), head_off = c.off(rig, 4, &head_when);
    std::printf("hit, chest: chest %.2f in at %.2f s, head %.2f in at %.2f s, pelvis %.2f, hand %.2f; sharpest change trunk %.2f "
                "any %.2f in/frame; feet %.3f, limb err %.3f, back after %.2f s\n",
                chest_off, chest_when, head_off, head_when, c.off(rig, 1), c.off(rig, 7), c.jerk(rig, {1, 2, 3, 4}),
                c.jerk(rig, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}), c.feet(rig), c.limb(rig), c.back_after(rig));
    CHECK(rig.pose_diff(c.shown[6], c.anim[6]) < 0.02f);   // it starts from the animation, no jump
    CHECK(c.offset_at(rig, 3, 0.15f).GetX() < -1.0f);      // knocked back, the way the bullet went
    CHECK(chest_off > 2.0f && chest_off < 7.0f);           // clearly visible, not wild
    CHECK(head_off > 1.5f && head_off < 10.0f);
    CHECK(head_when > 0.07f && chest_when > 0.07f && chest_when < 0.35f); // builds up over a tenth of a second or more
    CHECK(c.jerk(rig, {1, 2, 3, 4}) < 0.75f);              // no sharp starts or stops
    CHECK(c.jerk(rig, {5, 6, 7, 8, 9, 10}) < 1.3f);
    CHECK(c.feet(rig) < 0.15f);                            // the feet stay planted
    CHECK(c.limb(rig) < 0.05f);                            // nothing stretches
    CHECK(c.back_after(rig) > 0.5f && c.back_after(rig) < 2.5f);
    CHECK(c.last_residual(rig) == 0.0f);                   // and then it is exactly the game's pose
    // The head is left behind for a moment (tipped back towards the shooter against the chest), then nods after it.
    auto head_tip = [&](float seconds) {
        const std::size_t f = static_cast<std::size_t>(c.hit_frame + static_cast<int>(seconds * c.fps + 0.5f));
        const JPH::Quat rel = (rig.rot(c.shown[f], 3).Conjugated() * rig.rot(c.shown[f], 4)).Normalized();
        return (rel * JPH::Vec3::sAxisZ()).GetX();
    };
    std::printf("hit, chest: head against chest tips %.3f at 0.08 s, %.3f at 0.28 s (+ towards the shooter)\n", head_tip(0.08f),
                head_tip(0.28f));
    CHECK(head_tip(0.08f) > 0.03f);
    CHECK(head_tip(0.28f) < head_tip(0.08f) - 0.05f);

    const LiveRun h = live_run(rig, {{6, shot_at(810, head)}});
    const LiveRun g = live_run(rig, {{6, shot_at(810, gut)}});
    const LiveRun a = live_run(rig, {{6, shot_at(810, hand)}});
    const LiveRun l = live_run(rig, {{6, shot_at(810, leg)}});
    std::printf("hit, head: head %.2f, chest %.2f | gut: pelvis back %.2f, head forward of it %.2f | left hand: hand %.2f, head %.2f, "
                "other hand %.2f | leg: pelvis down %.2f, knee %.2f, feet %.3f\n",
                h.off(rig, 4), h.off(rig, 3), -g.offset_at(rig, 1, 0.2f).GetX(),
                g.offset_at(rig, 4, 0.22f).GetX() - g.offset_at(rig, 1, 0.22f).GetX(), a.off(rig, 7), a.off(rig, 4), a.off(rig, 10),
                -l.offset_at(rig, 1, 0.2f).GetZ(), l.off(rig, 12), l.feet(rig));
    CHECK(h.off(rig, 4) > 2.0f && h.off(rig, 4) > 1.2f * h.off(rig, 3)); // the head snaps, the chest follows less
    CHECK(h.offset_at(rig, 4, 0.12f).GetX() < -1.0f);
    CHECK(g.offset_at(rig, 1, 0.2f).GetX() < -1.0f);                      // the hips give way ...
    CHECK(g.offset_at(rig, 4, 0.22f).GetX() - g.offset_at(rig, 1, 0.22f).GetX() > 1.0f); // ... and the body folds over
    CHECK(a.off(rig, 7) > 5.0f);                                          // a struck hand is flung
    CHECK(a.off(rig, 7) > 2.5f * a.off(rig, 4));
    CHECK(a.off(rig, 7) > 2.0f * a.off(rig, 10));
    CHECK(-l.offset_at(rig, 1, 0.2f).GetZ() > 1.5f);                      // a struck leg gives: the weight drops
    for (const LiveRun* r : {&h, &g, &a, &l}) {
        CHECK(r->feet(rig) < 0.2f);
        CHECK(r->limb(rig) < 0.05f);
        CHECK(r->jerk(rig, {1, 2, 3, 4}) < 0.9f);
        CHECK(r->jerk(rig, {5, 6, 7, 8, 9, 10}) < 1.6f);
        CHECK(r->last_residual(rig) == 0.0f);
    }

    // A shotgun and a heavy blow move a body more than a pistol; damage with strength 0 or the switch off: nothing.
    jr::KillEvent sg = shot_at(810, chest);
    sg.hit_kind = static_cast<std::uint8_t>(jr::HitKind::Shotgun);
    sg.damage = 60.0f;
    const LiveRun s = live_run(rig, {{6, sg}});
    std::printf("hit, shotgun to the chest: chest %.2f in (pistol %.2f)\n", s.off(rig, 3), chest_off);
    CHECK(s.off(rig, 3) > 1.4f * chest_off);
    CHECK(s.feet(rig) < 0.3f);
    CHECK(s.limb(rig) < 0.05f);

    // The same motion at 30 and at 144 frames a second.
    const LiveRun slow = live_run(rig, {{3, shot_at(810, chest)}}, 30.0f);
    const LiveRun fast = live_run(rig, {{14, shot_at(810, chest)}}, 144.0f);
    std::printf("hit, frame rates: head %.2f in at 30 fps, %.2f at 144 fps\n", slow.off(rig, 4), fast.off(rig, 4));
    CHECK(std::fabs(slow.off(rig, 4) - fast.off(rig, 4)) < 0.15f * fast.off(rig, 4));

    // Automatic fire: a dozen hits a tenth of a second apart add up smoothly, stay within a body's reach, and end.
    std::vector<std::pair<int, jr::KillEvent>> burst;
    for (int k = 0; k < 12; ++k) burst.push_back({6 + k * 6, shot_at(810, (k % 2) ? chest : gut)});
    const LiveRun b = live_run(rig, burst, 60.0f, 5.0f);
    std::printf("hit, burst of 12: head %.2f in, pelvis %.2f, feet %.3f, limb err %.3f, trunk sharpest %.2f, back after %.2f s\n",
                b.off(rig, 4), b.off(rig, 1), b.feet(rig), b.limb(rig), b.jerk(rig, {1, 2, 3, 4}), b.back_after(rig));
    CHECK(b.off(rig, 4) < 16.0f);
    CHECK(b.off(rig, 1) < 8.0f);
    CHECK(b.feet(rig) < 0.5f);
    CHECK(b.limb(rig) < 0.05f);
    CHECK(b.jerk(rig, {1, 2, 3, 4}) < 1.2f);
    CHECK(b.last_residual(rig) == 0.0f);

    // Running: the legs keep running (the feet are where the animation has them).
    const LiveRun run = live_run(rig, {{20, shot_at(810, chest)}}, 60.0f, 2.5f, true);
    std::printf("hit while running: feet %.3f in off the animation, chest %.2f, limb err %.3f\n", run.feet(rig), run.off(rig, 3),
                run.limb(rig));
    CHECK(run.feet(rig) < 0.6f);
    CHECK(run.off(rig, 3) > 2.0f);
    CHECK(run.limb(rig) < 0.05f);

    // Nobody hits: not one bone is touched.
    const LiveRun quiet = live_run(rig, {}, 60.0f, 1.0f, true);
    for (std::size_t f = 0; f < quiet.shown.size(); ++f) CHECK(rig.pose_diff(quiet.shown[f], quiet.anim[f]) == 0.0f);
}

// The client builds bones in several passes: a later pass computes the missing ones on top of what we wrote.
void test_bone_passes() {
    Rig rig;
    auto run = [&](bool split) {
        std::vector<std::vector<float>> out;
        jr::PhysicsWorld world;
        load_floor(world);
        world.register_model_for_test(g_live_key, rig.desc);
        void* ent = reinterpret_cast<void*>(0x8101u);
        std::vector<float> array = standing(rig);
        for (int f = 0; f < 60; ++f) {
            const double now = 1.0 + f / 60.0;
            std::vector<float> a;
            rig.run(now, JPH::Vec3::sZero(), a);
            if (f == 6) world.trigger_hit_flinch(shot_at(811, JPH::Vec3(5.0f, 0.0f, 55.0f)));
            if (!split) {
                array = a;
                world.on_client_bones(811, 70, ent, g_live_key, array.data(), rig.nb, now);
            } else {
                std::uint32_t first[4] = {0, 0, 0, 0}, second[4] = {0, 0, 0, 0};
                for (int b = 0; b < rig.nb; ++b) (b <= 4 ? first : second)[0] |= 1u << b;
                for (int b = 0; b <= 4; ++b) std::memcpy(array.data() + b * 12, a.data() + b * 12, 12 * sizeof(float));
                world.on_client_bones(811, 70, ent, g_live_key, array.data(), rig.nb, now, first);
                for (int b = 5; b < rig.nb; ++b) { // as the engine does: the parent in the array times the animated local
                    const int p = rig.desc.bones[static_cast<std::size_t>(b)].parent;
                    const jr::BoneTRS local = jr::trs_local(jr::trs_from_mat3x4(a.data() + p * 12), jr::trs_from_mat3x4(a.data() + b * 12));
                    jr::trs_to_mat3x4(jr::trs_apply(jr::trs_from_mat3x4(array.data() + p * 12), local), array.data() + b * 12);
                }
                world.on_client_bones(811, 70, ent, g_live_key, array.data(), rig.nb, now, second);
            }
            out.push_back(array);
            world.step(1.0f / 60.0f, 1.0f);
        }
        world.shutdown();
        return out;
    };
    const auto one = run(false);
    const auto two = run(true);
    float diff = 0.0f, limb = 0.0f;
    for (std::size_t f = 7; f < one.size(); ++f) {
        diff = std::max(diff, rig.jump(one[f], two[f]));
        limb = std::max(limb, rig.limb_error(two[f]));
    }
    std::printf("bone passes: one pass against two, bones differ %.3f in, limb err %.4f\n", diff, limb);
    CHECK(diff < 0.35f); // (the leg IK sees last pass's animation for the legs in the first pass: a run's one-pass lag)
    CHECK(limb < 0.05f);
}

void test_bump_reaction() {
    Rig rig;
    jr::KillEvent bump;
    bump.entity_index = 810;
    bump.hit_pos[0] = 6.0f; bump.hit_pos[1] = 5.0f; bump.hit_pos[2] = 52.0f; // the runner meets the left front
    bump.force[0] = -1000.0f; bump.force[2] = 80.0f;
    bump.damage = jr::NpcBumpConfig{}.flinch_impulse;
    bump.hit_kind = static_cast<std::uint8_t>(jr::HitKind::Bump);
    bump.bump_reaction = static_cast<std::uint8_t>(jr::BumpReaction::Brush);
    const LiveRun brush = live_run(rig, {{6, bump}});
    bump.bump_reaction = static_cast<std::uint8_t>(jr::BumpReaction::Stumble);
    const LiveRun stumble = live_run(rig, {{6, bump}});
    float when = 0.0f;
    const float lean = brush.off(rig, 3, &when);
    std::printf("run-in, brush: chest %.2f in at %.2f s (left shoulder %.2f, right %.2f), pelvis %.2f, feet %.3f, sharpest trunk "
                "%.2f arms %.2f, back after %.2f s | with the game's stumble under it: chest %.2f\n",
                lean, when, brush.off(rig, 5), brush.off(rig, 8), brush.off(rig, 1), brush.feet(rig), brush.jerk(rig, {1, 2, 3, 4}),
                brush.jerk(rig, {5, 6, 7, 8, 9, 10}), brush.back_after(rig), stumble.off(rig, 3));
    CHECK(brush.offset_at(rig, 3, 0.25f).GetX() < -2.0f); // carried along, away from the runner
    CHECK(brush.offset_at(rig, 5, 0.2f).GetX() < brush.offset_at(rig, 8, 0.2f).GetX() - 0.7f); // the struck side turns away
    CHECK(when > 0.15f && when < 0.5f);                   // a shove, slower than a bullet
    CHECK(brush.jerk(rig, {1, 2, 3, 4}) < 0.5f);
    CHECK(brush.jerk(rig, {5, 6, 7, 8, 9, 10}) < 0.9f);
    CHECK(brush.feet(rig) < 0.2f);
    CHECK(brush.limb(rig) < 0.05f);
    CHECK(brush.last_residual(rig) == 0.0f);
    CHECK(stumble.off(rig, 3) < 0.85f * lean);
}

// The game's stumble animations snap in (studio flag) and out fast; ours blend, keeping the motion going.
void test_stumble_transitions() {
    Rig rig;
    struct Game {
        int sequence = 1;
        float cycle = 0.0f;
        float origin[3] = {};
    };
    auto pose_of = [&](int sequence, float cycle, const float origin[3], std::vector<float>& out) {
        const JPH::Vec3 at(origin[0], origin[1], origin[2]);
        if (sequence == 5) { // a stumble: leaning back hard and sinking, from its very first frame on
            rig.body(at, 0.32f + 0.10f * std::sin(cycle * 3.14f), 34.0f, 0.35f, out);
        } else {
            rig.body(at, 0.0f, 38.0f, 0.0f, out);
        }
    };
    auto run = [&](bool smooth, bool moving, std::vector<std::vector<float>>& shown, std::vector<std::vector<float>>& anim,
                   unsigned* transitions, bool restart = false) {
        Game game;
        jr::PhysicsWorld world;
        load_floor(world);
        jr::PhysicsTuning t = world.tuning();
        t.smooth_stumbles = smooth;
        world.apply_tuning(t);
        world.register_model_for_test(g_live_key, rig.desc);
        jr::LiveHooks hooks;
        hooks.read_state = [&game](const void*, jr::LiveAnimState& o) {
            o.sequence = game.sequence;
            o.cycle = game.cycle;
            std::memcpy(o.origin, game.origin, sizeof(o.origin));
            o.yaw = 0.0f;
            return true;
        };
        hooks.read_sequence = [](const void*, int sequence, jr::LiveSequenceInfo& o) {
            o.name = sequence == 5 ? "knockback_small_high_back" : (sequence == 2 ? "run_all" : "walk_all");
            o.activity = sequence == 5 ? "ACT_KNOCKBACK_SMALL_HIGH_BACK" : "ACT_WALK";
            return true;
        };
        world.set_live_hooks(std::move(hooks));
        for (int f = 0; f < 150; ++f) {
            const double now = 1.0 + f / 60.0;
            if (moving) game.origin[0] = 2.0f * f;
            game.sequence = f < 30 ? 1 : (f < 70 ? 5 : (f < 120 ? 1 : 2));
            game.cycle = f < 30 ? 0.0f : (f < 70 ? (f - 30) / 60.0f : 0.0f);
            if (restart && f >= 50 && f < 70) game.cycle = (f - 50) / 60.0f;
            std::vector<float> a;
            pose_of(game.sequence, game.cycle, game.origin, a);
            std::vector<float> s = a;
            world.on_client_bones(812, 70, reinterpret_cast<void*>(0x8102u), g_live_key, s.data(), rig.nb, now);
            anim.push_back(a);
            shown.push_back(s);
            world.step(1.0f / 60.0f, 1.0f);
        }
        if (transitions) *transitions = world.live().transitions_started();
        world.shutdown();
    };
    for (bool moving : {false, true}) {
        std::vector<std::vector<float>> raw, raw_anim, soft, anim;
        unsigned raw_n = 0, soft_n = 0;
        run(false, moving, raw, raw_anim, &raw_n);
        run(true, moving, soft, anim, &soft_n);
        // How far bones move in one frame, apart from the entity's own travel.
        auto step_of = [&](const std::vector<std::vector<float>>& s, int from, int to) {
            float worst = 0.0f;
            for (int f = from; f < to; ++f) {
                for (int b = 1; b < rig.nb; ++b) {
                    const JPH::Vec3 travel(moving ? 2.0f : 0.0f, 0.0f, 0.0f);
                    worst = std::max(worst, (rig.pos(s[static_cast<std::size_t>(f)], b) - rig.pos(s[static_cast<std::size_t>(f - 1)], b) - travel).Length());
                }
            }
            return worst;
        };
        const float into_raw = step_of(raw, 29, 34), into = step_of(soft, 29, 48), out_raw = step_of(raw, 69, 74),
                    out = step_of(soft, 69, 112);
        float limb = 0.0f;
        for (const auto& s : soft) limb = std::max(limb, rig.limb_error(s));
        std::printf("stumble%s: into it a bone jumps %.2f in a frame (game: %.2f), out of it %.2f (game: %.2f), limb err %.3f, "
                    "%u transitions\n", moving ? " while moving" : "", into, into_raw, out, out_raw, limb, soft_n);
        CHECK(raw_n == 0);
        CHECK(into_raw > 5.0f);
        CHECK(into < 0.2f * into_raw);
        CHECK(out < 0.15f * out_raw);
        CHECK(soft_n == 2);                                               // walk -> run is left to the game
        CHECK(rig.pose_diff(soft[29], anim[29]) < 0.001f);                // nothing before it
        CHECK(rig.jump(soft[48], anim[48]) < 0.3f);                       // in the stumble after the blend
        CHECK(rig.pose_diff(soft[112], anim[112]) < 0.002f);              // exactly the game's pose again
        CHECK(rig.pose_diff(soft[130], anim[130]) == 0.0f);
        CHECK(limb < 0.75f);
    }
    { // The stumble's animation steps 16 in back from the entity; the game then moves the entity there as it switches.
        Game game;
        jr::PhysicsWorld world;
        load_floor(world);
        world.register_model_for_test(g_live_key, rig.desc);
        jr::LiveHooks hooks;
        hooks.read_state = [&game](const void*, jr::LiveAnimState& o) {
            o.sequence = game.sequence;
            o.cycle = game.cycle;
            std::memcpy(o.origin, game.origin, sizeof(o.origin));
            o.yaw = 0.0f;
            return true;
        };
        hooks.read_sequence = [](const void*, int sequence, jr::LiveSequenceInfo& o) {
            o.name = sequence == 5 ? "knockback_normal_high_back" : "idle01";
            return true;
        };
        world.set_live_hooks(std::move(hooks));
        std::vector<float> prev;
        float worst = 0.0f;
        for (int f = 0; f < 130; ++f) {
            const float walked = -16.0f * jr::smootherstep01(std::clamp((f - 30) / 30.0f, 0.0f, 1.0f));
            game.sequence = (f >= 30 && f < 70) ? 5 : 1;
            game.cycle = (f >= 30 && f < 70) ? (f - 30) / 60.0f : 0.0f;
            game.origin[0] = f >= 70 ? -16.0f : 0.0f;
            std::vector<float> s;
            rig.body(JPH::Vec3(f >= 70 ? -16.0f : walked, 0.0f, 0.0f), 0.0f, 38.0f, 0.0f, s);
            world.on_client_bones(814, 70, reinterpret_cast<void*>(0x8104u), g_live_key, s.data(), rig.nb, 1.0 + f / 60.0);
            if (f > 66) worst = std::max(worst, rig.jump(prev, s));
            prev = s;
            world.step(1.0f / 60.0f, 1.0f);
        }
        std::printf("stumble that moves the entity as it ends: largest bone step %.2f in a frame\n", worst);
        CHECK(worst < 1.0f);
        world.shutdown();
    }
    { // The same stumble starting over is blended as well.
        std::vector<std::vector<float>> shown, anim;
        unsigned n = 0;
        run(true, false, shown, anim, &n, true);
        CHECK(n == 3);
    }
}

// A body that dies in the middle of a reaction starts from what was on screen.
void test_death_during_reaction() {
    Rig rig;
    jr::PhysicsWorld world;
    load_floor(world);
    world.register_model_for_test(g_live_key, rig.desc);
    void* ent = reinterpret_cast<void*>(0x8103u);
    std::vector<float> prev, shown;
    float before = 0.0f, at_death = 0.0f;
    for (int f = 0; f < 40; ++f) {
        const double now = 1.0 + f / 60.0;
        shown = standing(rig);
        if (f == 6) world.trigger_hit_flinch(shot_at(813, JPH::Vec3(5.0f, 0.0f, 55.0f)));
        if (f == 16) {
            jr::KillEvent k = shot_at(813, JPH::Vec3(5.0f, 0.0f, 55.0f));
            k.force[0] = 0.0f;
            world.queue_ragdoll(k);
        }
        world.on_client_bones(813, 70, ent, g_live_key, shown.data(), rig.nb, now);
        if (f == 15) before = rig.jump(prev, shown);
        if (f == 16) at_death = rig.jump(prev, shown);
        prev = shown;
        world.step(1.0f / 60.0f, 1.0f);
    }
    std::printf("killed mid-reaction: largest bone step before %.2f in, at the death frame %.2f in\n", before, at_death);
    CHECK(world.entity_ragdoll_mode(813) == jr::RagdollMode::Dead);
    CHECK(at_death < before + 0.6f);
    world.shutdown();
}

// One pistol shot at a part of a settled corpse, from above and to the side.
struct PartShot {
    bool ok = false;
    float moved = 0.0f; // the farthest the struck part got, inches
    float rise = 0.0f;  // the highest above where it lay, inches
    float speed = 0.0f; // its fastest, inches per second
};

// Shoots the part that simulates `bone` of the settled corpse 190 in `world`.
PartShot shoot_settled(jr::PhysicsWorld& world, int bone, jr::HitKind kind) {
    PartShot out;
    const int part = world.part_for_bone_for_test(190, bone);
    if (part < 0) return out;
    float at[3];
    world.ragdoll_part_position(190, part, at);
    // Try a few angles until the ray's first hit is the wanted part.
    for (int a = 0; a < 8 && !out.ok; ++a) {
        const float th = 0.785398f * static_cast<float>(a);
        jr::CorpseAttack shot;
        shot.kind = kind;
        shot.origin[0] = at[0] + 40.0f * std::cos(th);
        shot.origin[1] = at[1] + 40.0f * std::sin(th);
        shot.origin[2] = at[2] + 40.0f;
        for (int k = 0; k < 3; ++k) shot.dir[k] = at[k] - shot.origin[k];
        jr::CorpseTuning probe_only = world.tuning().corpse;
        jr::PhysicsTuning t = world.tuning();
        t.corpse.bullet_impulse = 0.0f;
        t.corpse.shotgun_impulse = 0.0f;
        world.apply_tuning(t);
        std::vector<jr::CorpseHit> hits;
        world.corpse_attack(shot, &hits);
        t.corpse = probe_only;
        world.apply_tuning(t);
        int on_part = 0;
        for (const auto& h : hits) on_part += h.part == part ? 1 : 0;
        if (on_part == 0 || (kind == jr::HitKind::Bullet && hits.size() != 1)) continue;
        world.corpse_attack(shot);
        out.ok = true;
    }
    float last[3] = {at[0], at[1], at[2]};
    for (int f = 0; f < 90 && out.ok; ++f) {
        world.step(1.0f / 60.0f, 1.0f);
        float p[3];
        world.ragdoll_part_position(190, part, p);
        out.moved = std::max(out.moved, std::sqrt((p[0] - at[0]) * (p[0] - at[0]) + (p[1] - at[1]) * (p[1] - at[1]) + (p[2] - at[2]) * (p[2] - at[2])));
        out.rise = std::max(out.rise, p[2] - at[2]);
        out.speed = std::max(out.speed, 60.0f * std::sqrt((p[0] - last[0]) * (p[0] - last[0]) + (p[1] - last[1]) * (p[1] - last[1]) +
                                                          (p[2] - last[2]) * (p[2] - last[2])));
        std::memcpy(last, p, sizeof(last));
    }
    return out;
}

PartShot shoot_part(int bone, jr::HitKind kind = jr::HitKind::Bullet) {
    g_rig_rest = true;
    Rig rig;
    g_rig_rest = false;
    jr::PhysicsWorld world;
    load_floor(world);
    PartShot out;
    if (settle_corpse(world, rig, 190, JPH::Vec3::sZero())) out = shoot_settled(world, bone, kind);
    world.shutdown();
    return out;
}

// The same on a real character lying on its back.
PartShot shoot_real(const v072::RealModel& m, const char* bone_name, jr::HitKind kind = jr::HitKind::Bullet) {
    PartShot out;
    int bone = -1;
    for (int b = 0; b < m.nb; ++b) {
        if (m.desc.bones[static_cast<std::size_t>(b)].name == bone_name) bone = b;
    }
    if (bone < 0) return out;
    const std::vector<float> lying = v072::pose(m, {}, JPH::Quat::sRotation(JPH::Vec3::sAxisY(), -1.5708f), JPH::Vec3(0.0f, 0.0f, 9.0f));
    jr::PhysicsWorld world;
    load_floor(world);
    jr::KillEvent ev;
    ev.entity_index = 190;
    if (world.spawn_ragdoll_for_test(190, reinterpret_cast<void*>(0x8190u), m.desc, lying.data(), ev, 1.0)) {
        jr::RagdollProbe p;
        for (int f = 0; f < 600; ++f) {
            world.step(1.0f / 60.0f, 1.0f);
            if (f > 60 && world.probe_ragdoll(190, p) && !p.awake) break;
        }
        out = shoot_settled(world, bone, kind);
    }
    world.shutdown();
    return out;
}

void test_corpse_shot_weight() {
    struct Part { const char* name; int bone; };
    const Part parts[] = {{"forearm", 6}, {"calf", 12}, {"head", 4}, {"thigh", 11}, {"chest", 3}, {"pelvis", 1}};
    PartShot r[6];
    for (int i = 0; i < 6; ++i) {
        r[i] = shoot_part(parts[i].bone);
        std::printf("pistol into a corpse's %-7s: hit %d, moved %.2f in, rose %.2f in, fastest %.0f in/s\n", parts[i].name, r[i].ok ? 1 : 0,
                    r[i].moved, r[i].rise, r[i].speed);
        CHECK(r[i].ok);
    }
    const PartShot &fore = r[0], &calf = r[1], &head = r[2], &chest = r[4], &pelvis = r[5];
    // Light parts jolt more than heavy ones (v0.8.0 had it the other way round).
    CHECK(fore.speed > 3.0f * chest.speed);
    CHECK(calf.speed > 1.8f * chest.speed);
    CHECK(head.speed > chest.speed);
    CHECK(fore.moved > 4.0f * chest.moved);
    CHECK(calf.moved > 2.0f * chest.moved);
    CHECK(fore.moved > 2.5f);
    CHECK(calf.moved > 1.0f);
    // And a trunk shot never makes the body jump.
    CHECK(chest.rise < 0.6f);
    CHECK(pelvis.rise < 0.6f);
    CHECK(chest.moved < 1.5f);
    CHECK(pelvis.moved < 1.5f);

    const PartShot sg_chest = shoot_part(3, jr::HitKind::Shotgun);
    std::printf("shotgun into a corpse: chest moved %.2f in, rose %.2f in\n", sg_chest.moved, sg_chest.rise);
    CHECK(sg_chest.ok && sg_chest.moved >= chest.moved);
    CHECK(sg_chest.rise < 4.0f);

    // The tremor: the same chest shot with and without it differs on screen, then not at all.
    g_rig_rest = true;
    Rig rig;
    g_rig_rest = false;
    jr::PhysicsWorld with, without;
    load_floor(with);
    load_floor(without);
    jr::PhysicsTuning t = without.tuning();
    t.corpse.shudder = 0.0f;
    without.apply_tuning(t);
    CHECK(settle_corpse(with, rig, 191, JPH::Vec3::sZero()));
    CHECK(settle_corpse(without, rig, 191, JPH::Vec3::sZero()));
    float chest_at[3];
    with.ragdoll_part_position(191, with.part_for_bone_for_test(191, 3), chest_at);
    jr::CorpseAttack shot;
    shot.kind = jr::HitKind::Bullet;
    shot.origin[0] = chest_at[0]; shot.origin[1] = chest_at[1] - 30.0f; shot.origin[2] = chest_at[2] + 45.0f;
    for (int k = 0; k < 3; ++k) shot.dir[k] = chest_at[k] - shot.origin[k];
    CHECK(with.corpse_attack(shot) == 1);
    CHECK(without.corpse_attack(shot) == 1);
    float peak = 0.0f, late = 0.0f, limb = 0.0f;
    for (int f = 0; f < 150; ++f) {
        const double now = 20.0 + f / 60.0;
        std::vector<float> a = standing(rig), b = a;
        with.on_client_bones(191, 0xFFFFFFFFu, reinterpret_cast<void*>(static_cast<std::uintptr_t>(0x1000u + 191)), nullptr, a.data(), rig.nb, now);
        without.on_client_bones(191, 0xFFFFFFFFu, reinterpret_cast<void*>(static_cast<std::uintptr_t>(0x1000u + 191)), nullptr, b.data(), rig.nb, now);
        const float d = rig.jump(a, b);
        peak = std::max(peak, d);
        if (f > 120) late = std::max(late, d);
        limb = std::max(limb, rig.limb_error(a) - rig.limb_error(b));
        with.step(1.0f / 60.0f, 1.0f);
        without.step(1.0f / 60.0f, 1.0f);
    }
    std::printf("corpse tremor after a chest shot: up to %.2f in on screen, %.3f in after 2 s, added limb error %.4f\n", peak, late, limb);
    CHECK(peak > 0.25f && peak < 4.0f);
    CHECK(late < 0.01f);
    CHECK(limb < 0.05f);
    with.shutdown();
    without.shutdown();
}

// On the game's own guard (hands are simulated there).
void test_real_corpse_shots(const v072::RealModel& m) {
    const char* const names[] = {"Bip01 L Hand", "Bip01 R Forearm", "Bip01 L Calf", "Bip01 Head", "Bip01 Spine2", "Bip01 Pelvis"};
    PartShot r[6];
    for (int i = 0; i < 6; ++i) {
        r[i] = shoot_real(m, names[i]);
        std::printf("pistol into the dead guard's %-16s: hit %d, moved %.2f in, rose %.2f in, fastest %.0f in/s\n", names[i],
                    r[i].ok ? 1 : 0, r[i].moved, r[i].rise, r[i].speed);
    }
    const PartShot &hand = r[0], &chest = r[4], &pelvis = r[5];
    CHECK(hand.ok && chest.ok);
    CHECK(hand.speed > 4.0f * chest.speed);
    CHECK(hand.moved > 4.0f * chest.moved);
    CHECK(hand.moved > 3.0f);
    CHECK(chest.rise < 0.6f);
    CHECK(!pelvis.ok || pelvis.rise < 0.6f);
}

void test_v081() {
    test_zones();
    test_hit_reactions();
    test_bone_passes();
    test_bump_reaction();
    test_stumble_transitions();
    test_death_during_reaction();
    test_corpse_shot_weight();
    if (!v070::kGame[0]) {
        std::printf("v0.8.1: game dir not set: real corpse shots skipped\n");
        return;
    }
    jr::DiskGameFiles files(v070::kGame, {"Unofficial_Patch", "Vampire"});
    v072::RealModel guard;
    if (v072::load_real(files, "models/character/npc/common/security_guard/security_guard.mdl", guard)) {
        test_real_corpse_shots(guard);
    } else {
        std::printf("v0.8.1: the game's guard model was not found: real corpse shots skipped\n");
    }
}

} // namespace v081

// ---- v0.8.2: living hit reactions through a Jolt active ragdoll; the game's flinch never shows; smooth front pushes ----
namespace v082 {

using v081::g_live_key;
using v081::shot_at;
using v081::standing;

// One run of a living body with what the reaction looked like every frame.
struct PhysRun {
    std::vector<std::vector<float>> shown, anim;
    std::vector<float> tone_struck, tone_near, tone_far; // muscle tone of three joints (1: full)
    std::vector<std::uint8_t> physical;                  // the active ragdoll exists this frame
    int hit_frame = 6;
    float fps = 60.0f;
    bool ended = false;                                  // the reaction (and its ragdoll) is over at the end
    std::size_t ragdolls = 0;
    JPH::Vec3 off(const Rig& rig, int bone, std::size_t f) const { return rig.pos(shown[f], bone) - rig.pos(anim[f], bone); }
    float peak(const Rig& rig, int bone, float* when = nullptr) const {
        float best = 0.0f;
        for (std::size_t f = 0; f < shown.size(); ++f) {
            const float d = off(rig, bone, f).Length();
            if (d > best) { best = d; if (when) *when = (static_cast<int>(f) - hit_frame) / fps; }
        }
        return best;
    }
    std::size_t at(float seconds) const {
        return std::min(shown.size() - 1, static_cast<std::size_t>(hit_frame + static_cast<int>(seconds * fps + 0.5f)));
    }
    float back_after(const Rig& rig) const {
        for (std::size_t f = shown.size(); f > 0; --f) {
            if (rig.pose_diff(shown[f - 1], anim[f - 1]) > 0.02f) return (static_cast<int>(f) - hit_frame) / fps;
        }
        return 0.0f;
    }
};

PhysRun phys_run(const Rig& rig, const std::vector<std::pair<int, jr::KillEvent>>& hits, int struck, int near_joint, int far_joint,
                 float seconds = 3.0f, bool running = false, bool physics = true, float fps = 60.0f) {
    PhysRun out;
    out.fps = fps;
    out.hit_frame = hits.empty() ? 0 : hits.front().first;
    jr::PhysicsWorld world;
    load_floor(world);
    jr::PhysicsTuning t = world.tuning();
    t.physical_hits = physics;
    world.apply_tuning(t);
    world.register_model_for_test(g_live_key, rig.desc);
    void* ent = reinterpret_cast<void*>(0x8200u);
    const int frames = static_cast<int>(seconds * fps);
    for (int f = 0; f < frames; ++f) {
        const double now = 1.0 + f / static_cast<double>(fps);
        std::vector<float> a;
        if (running) rig.run(now, JPH::Vec3::sZero(), a); else a = standing(rig);
        std::vector<float> s = a;
        for (const auto& h : hits) {
            if (h.first == f) world.trigger_hit_flinch(h.second);
        }
        world.on_client_bones(820, 70, ent, g_live_key, s.data(), rig.nb, now);
        const jr::HitReaction* r = world.live().reaction_of(820);
        const jr::HitRig* p = r ? r->physics_rig() : nullptr;
        out.physical.push_back(p && p->built() ? 1 : 0);
        out.tone_struck.push_back(p ? p->tone_of(struck) : 1.0f);
        out.tone_near.push_back(p ? p->tone_of(near_joint) : 1.0f);
        out.tone_far.push_back(p ? p->tone_of(far_joint) : 1.0f);
        out.anim.push_back(std::move(a));
        out.shown.push_back(std::move(s));
        world.step(1.0f / fps, 1.0f);
    }
    const jr::HitReaction* r = world.live().reaction_of(820);
    out.ended = !r || (!r->active() && r->physics_rig() == nullptr);
    out.ragdolls = world.active_ragdoll_count();
    world.shutdown();
    return out;
}

void test_physical_hits() {
    Rig rig;
    // The synthetic rig: 1 pelvis, 2 spine, 3 chest (Spine2), 4 head, 5/6/7 left arm, 8/9/10 right arm, 13/16 feet.
    const JPH::Vec3 chest(5.0f, 0.0f, 55.0f), head(4.0f, 0.0f, 67.0f), hand_l(1.5f, 10.5f, 34.0f), shoulder_r(3.0f, -9.0f, 55.0f);
    const PhysRun c = phys_run(rig, {{6, shot_at(820, chest)}}, jr::kJointSpine2, jr::kJointSpine, jr::kJointHandL);
    float chest_when = 0.0f, head_when = 0.0f;
    const float chest_peak = c.peak(rig, 3, &chest_when), head_peak = c.peak(rig, 4, &head_when);
    // The way the bullet went (-x): how far the chest is pushed that way, and the most it ever swings back past its place.
    float along_peak = 0.0f, overshoot = 0.0f, at_peak = 0.0f;
    std::size_t peak_f = 0;
    for (std::size_t f = 6; f < c.shown.size(); ++f) {
        const float x = -(c.off(rig, 4, f).GetX() - c.off(rig, 1, f).GetX()); // the head against the pelvis: the trunk's own lean
        if (x > along_peak) { along_peak = x; peak_f = f; }
    }
    for (std::size_t f = peak_f; f < c.shown.size(); ++f) {
        overshoot = std::max(overshoot, c.off(rig, 4, f).GetX() - c.off(rig, 1, f).GetX()); // past its place, towards the shooter
    }
    at_peak = (static_cast<int>(peak_f) - 6) / 60.0f;
    const float lean_03 = -(c.off(rig, 4, c.at(0.30f)).GetX() - c.off(rig, 1, c.at(0.30f)).GetX());
    const float first_step = c.off(rig, 3, c.at(1.0f / 60.0f)).Length();
    std::printf("v0.8.2 chest shot: chest %.2f in at %.2f s, head %.2f in at %.2f s; trunk lean %.2f in at %.2f s (%.2f at 0.3 s), "
                "swings back past %.2f in; first frame %.3f in; tone struck %.2f / near %.2f / far %.2f at 0.05 s; back after %.2f s, "
                "ended %d\n", chest_peak, chest_when, head_peak, head_when, along_peak, at_peak, lean_03, overshoot, first_step,
                c.tone_struck[c.at(0.05f)], c.tone_near[c.at(0.05f)], c.tone_far[c.at(0.05f)], c.back_after(rig), c.ended ? 1 : 0);
    CHECK(c.ragdolls == 0);                                    // never a ragdoll of the main world
    CHECK(c.physical[c.at(0.05f)] == 1);                       // the active ragdoll carries it
    CHECK(rig.pose_diff(c.shown[6], c.anim[6]) < 0.02f);       // starts from the animation
    CHECK(first_step < 0.6f);                                  // no one-frame jolt: the blow builds up
    CHECK(along_peak > 1.5f && along_peak < 10.0f);            // the trunk is knocked back, the way the bullet went
    CHECK(at_peak > 0.12f && at_peak < 0.6f);                  // ... over a good part of a second, not a split second
    CHECK(lean_03 > 0.45f * along_peak);                       // weight: it is still well back after 0.3 s
    CHECK(overshoot < 0.25f * along_peak);                     // and comes back without bouncing through
    CHECK(c.tone_struck[c.at(0.05f)] < 0.75f);                 // the struck part goes loose ...
    CHECK(c.tone_near[c.at(0.05f)] > c.tone_struck[c.at(0.05f)]); // ... its neighbour less, a far limb hardly
    CHECK(c.tone_far[c.at(0.05f)] > c.tone_near[c.at(0.05f)] - 1e-3f);
    CHECK(c.tone_struck[c.at(1.2f)] > 0.999f);                 // and the muscles have their tone back
    CHECK(c.back_after(rig) > 0.5f && c.back_after(rig) < 2.0f);
    CHECK(c.ended);                                            // the active ragdoll is gone again
    CHECK(rig.pose_diff(c.shown.back(), c.anim.back()) == 0.0f);

    // Localised: a hand shot flings that hand; the trunk and the other hand hardly move.
    const PhysRun h = phys_run(rig, {{6, shot_at(820, hand_l)}}, jr::kJointHandL, jr::kJointForearmL, jr::kJointHandR);
    const float hand = h.peak(rig, 7), other = h.peak(rig, 10), hd = h.peak(rig, 4);
    std::printf("v0.8.2 left hand shot: hand %.2f in, other hand %.2f, head %.2f; tone hand %.2f forearm %.2f other hand %.2f\n", hand,
                other, hd, h.tone_struck[h.at(0.05f)], h.tone_near[h.at(0.05f)], h.tone_far[h.at(0.05f)]);
    CHECK(hand > 3.0f && hand < 16.0f);
    CHECK(hand > 4.0f * other);
    CHECK(hand > 4.0f * hd);
    CHECK(h.tone_struck[h.at(0.05f)] < h.tone_near[h.at(0.05f)]);
    CHECK(h.tone_far[h.at(0.05f)] > 0.99f);                    // the other arm keeps its tone
    CHECK(h.ended);

    // A head shot: the head goes, the chest follows less.
    const PhysRun hs = phys_run(rig, {{6, shot_at(820, head)}}, jr::kJointHead, jr::kJointSpine2, jr::kJointHandL);
    std::printf("v0.8.2 head shot: head %.2f in, chest %.2f in\n", hs.peak(rig, 4), hs.peak(rig, 3));
    CHECK(hs.peak(rig, 4) > 2.0f);
    CHECK(hs.peak(rig, 4) > 1.2f * hs.peak(rig, 3));
    CHECK(hs.off(rig, 4, hs.at(0.15f)).GetX() < -1.0f);

    // The right shoulder: that arm and shoulder go back, the trunk turns with it.
    const PhysRun sr = phys_run(rig, {{6, shot_at(820, shoulder_r)}}, jr::kJointUpperArmR, jr::kJointSpine2, jr::kJointHandL);
    std::printf("v0.8.2 right shoulder shot: right elbow %.2f in back, left elbow %.2f in\n", -sr.off(rig, 9, sr.at(0.2f)).GetX(),
                -sr.off(rig, 6, sr.at(0.2f)).GetX());
    CHECK(sr.off(rig, 9, sr.at(0.2f)).GetX() < sr.off(rig, 6, sr.at(0.2f)).GetX() - 0.3f);

    // From the side (the bullet travels towards -y): the body goes to -y.
    const PhysRun side = phys_run(rig, {{6, shot_at(820, JPH::Vec3(0.0f, 5.0f, 55.0f), JPH::Vec3(0.0f, -1.0f, 0.0f))}},
                                  jr::kJointSpine2, jr::kJointSpine, jr::kJointHandL);
    CHECK(side.off(rig, 3, side.at(0.2f)).GetY() < -0.5f);

    // Shotgun and melee move a body more than a pistol; the switch off falls back to v0.8.1's springs.
    jr::KillEvent sg = shot_at(820, chest);
    sg.hit_kind = static_cast<std::uint8_t>(jr::HitKind::Shotgun);
    sg.damage = 60.0f;
    jr::KillEvent melee = shot_at(820, chest);
    melee.hit_kind = static_cast<std::uint8_t>(jr::HitKind::Melee);
    melee.damage = 30.0f;
    const PhysRun s = phys_run(rig, {{6, sg}}, jr::kJointSpine2, jr::kJointSpine, jr::kJointHandL);
    const PhysRun m = phys_run(rig, {{6, melee}}, jr::kJointSpine2, jr::kJointSpine, jr::kJointHandL);
    const PhysRun springs = phys_run(rig, {{6, shot_at(820, chest)}}, jr::kJointSpine2, jr::kJointSpine, jr::kJointHandL, 3.0f, false, false);
    std::printf("v0.8.2 chest: pistol %.2f in, shotgun %.2f, melee %.2f; with hit_physics=0 %.2f (springs)\n", chest_peak, s.peak(rig, 3),
                m.peak(rig, 3), springs.peak(rig, 3));
    CHECK(s.peak(rig, 3) > 1.3f * chest_peak);
    CHECK(m.peak(rig, 3) > chest_peak);
    CHECK(springs.peak(rig, 3) > 1.5f);
    CHECK(springs.physical[springs.at(0.05f)] == 0);
    CHECK(springs.ended);

    // Automatic fire: a hit every 0.07 s for 0.84 s. It adds up smoothly, stays within a body's reach and ends.
    std::vector<std::pair<int, jr::KillEvent>> burst;
    for (int k = 0; k < 13; ++k) burst.push_back({6 + (k * 42) / 10, shot_at(820, (k % 3) == 2 ? hand_l : chest)});
    const PhysRun b = phys_run(rig, burst, jr::kJointSpine2, jr::kJointSpine, jr::kJointHandL, 4.0f);
    float worst_step = 0.0f, limb = 0.0f;
    bool finite = true;
    for (std::size_t f = 1; f < b.shown.size(); ++f) {
        worst_step = std::max(worst_step, (b.off(rig, 3, f) - b.off(rig, 3, f - 1)).Length());
        worst_step = std::max(worst_step, (b.off(rig, 4, f) - b.off(rig, 4, f - 1)).Length());
        limb = std::max(limb, rig.limb_error(b.shown[f]));
        for (float v : b.shown[f]) finite = finite && std::isfinite(v);
    }
    std::printf("v0.8.2 SMG burst: chest %.2f in, head %.2f, largest step %.2f in/frame, limb err %.4f, back after %.2f s\n", b.peak(rig, 3),
                b.peak(rig, 4), worst_step, limb, b.back_after(rig));
    CHECK(finite);
    CHECK(b.peak(rig, 3) < 12.0f && b.peak(rig, 4) < 17.0f);
    CHECK(worst_step < 2.1f);
    CHECK(limb < 0.05f);
    CHECK(b.ended);

    // Running: the feet keep running where the animation has them; the chest still reacts.
    const PhysRun run = phys_run(rig, {{20, shot_at(820, chest)}}, jr::kJointSpine2, jr::kJointSpine, jr::kJointHandL, 2.5f, true);
    const float feet = std::max(run.peak(rig, 13), run.peak(rig, 16));
    std::printf("v0.8.2 shot while running: feet %.3f in off the animation, chest %.2f\n", feet, run.peak(rig, 3));
    CHECK(feet < 0.6f);
    CHECK(run.peak(rig, 3) > 1.5f);

    // The same motion at 30 and 144 frames a second.
    const PhysRun slow = phys_run(rig, {{3, shot_at(820, chest)}}, jr::kJointSpine2, jr::kJointSpine, jr::kJointHandL, 3.0f, false, true, 30.0f);
    const PhysRun fast = phys_run(rig, {{14, shot_at(820, chest)}}, jr::kJointSpine2, jr::kJointSpine, jr::kJointHandL, 3.0f, false, true, 144.0f);
    std::printf("v0.8.2 frame rates: chest %.2f in at 30 fps, %.2f at 144 fps\n", slow.peak(rig, 3), fast.peak(rig, 3));
    CHECK(std::fabs(slow.peak(rig, 3) - fast.peak(rig, 3)) < 0.12f * fast.peak(rig, 3));
}

// The body dies at the height of the active ragdoll's swing: the corpse (a real one, from the guard's own model) starts from
// exactly what was on screen, and its first frames move no more than those of a body that died standing still.
void test_death_at_peak(const v072::RealModel& m) {
    const std::vector<float> stand = v072::pose(m, {}, JPH::Quat::sIdentity(), JPH::Vec3::sZero());
    const int chest = m.bone("Bip01 Spine2");
    if (chest < 0) { CHECK(false); return; }
    const JPH::Vec3 at(stand[chest * 12 + 3] + 6.0f, stand[chest * 12 + 7], stand[chest * 12 + 11] + 2.0f);
    auto jump = [&](const std::vector<float>& a, const std::vector<float>& b) {
        float worst = 0.0f;
        for (int i = 0; i < m.nb; ++i) {
            const JPH::Vec3 pa(a[i * 12 + 3], a[i * 12 + 7], a[i * 12 + 11]), pb(b[i * 12 + 3], b[i * 12 + 7], b[i * 12 + 11]);
            worst = std::max(worst, (pa - pb).Length());
        }
        return worst;
    };
    auto run = [&](bool reacting, float& before, float& at_death, float& after, std::size_t& corpses) {
        jr::PhysicsWorld world;
        load_floor(world);
        const void* hdr = m.buf.data(); // the model's own header: the corpse's template is built from it
        world.register_model_for_test(hdr, m.desc);
        void* ent = reinterpret_cast<void*>(0x8201u);
        std::vector<float> prev, shown;
        before = at_death = after = 0.0f;
        for (int f = 0; f < 26; ++f) {
            shown = stand;
            if (f == 6 && reacting) world.trigger_hit_flinch(shot_at(821, at));
            if (f == 18) {
                jr::KillEvent k = shot_at(821, at);
                k.force[0] = 0.0f; // (only the reaction's own motion: no killing blow on top)
                world.queue_ragdoll(k);
            }
            world.on_client_bones(821, 70, ent, hdr, shown.data(), m.nb, 1.0 + f / 60.0);
            if (f == 17) before = jump(prev, shown);
            if (f == 18) at_death = jump(prev, shown);
            if (f > 18 && f < 24) after = std::max(after, jump(prev, shown));
            prev = shown;
            world.step(1.0f / 60.0f, 1.0f);
        }
        corpses = world.active_ragdoll_count();
        world.shutdown();
    };
    float before, at_death, after, still_before, still_at, still_after;
    std::size_t corpses = 0, still_corpses = 0;
    run(true, before, at_death, after, corpses);
    run(false, still_before, still_at, still_after, still_corpses);
    std::printf("v0.8.2 guard killed at the swing's height: bone step before %.2f in, at death %.2f, the next frames %.2f (died "
                "standing still: %.2f at death, %.2f after)\n", before, at_death, after, still_at, still_after);
    CHECK(corpses == 1 && still_corpses == 1);
    CHECK(at_death < before + 0.6f);
    CHECK(after < still_after + 1.0f);
}

// The game's flinch (client pulse layers) is blended BEFORE the bone callback; OnDataChanged stamps its start with the engine's
// frame time, so on the frame its network update arrives its weight is 0. Emulated here: whatever the timing of our own hit,
// not one drawn frame may show it.
void test_game_flinch_never_shows() {
    Rig rig;
    struct Case { const char* name; int our_hit; bool humanoid; };
    const Case cases[] = {{"hit with it", 10, true}, {"our hit 3 frames late (split)", 13, true}, {"our hit dropped", -1, true},
                          {"a model without legs", 10, false}};
    for (const Case& cs : cases) {
        jr::PhysicsWorld world;
        load_floor(world);
        jr::StudioModelDesc desc = rig.desc;
        if (!cs.humanoid) desc.bones.resize(11); // no legs: no reactions, the game keeps its own flinch
        static char key_h[512], key_n[512];
        void* key = cs.humanoid ? static_cast<void*>(key_h) : static_cast<void*>(key_n);
        world.register_model_for_test(key, desc);
        double start = -1.0; // the client layer's start time (-1: off)
        jr::LiveHooks hooks;
        hooks.cancel_game_flinch = [&start](void*) { start = -1.0; };
        world.set_live_hooks(std::move(hooks));
        float shown_weight = 0.0f;
        for (int f = 0; f < 60; ++f) {
            const double now = 1.0 + f / 60.0;
            if (f == 10) start = now;                     // the network update: OnDataChanged
            const float w = start >= 0.0 && now >= start ? static_cast<float>(std::min(1.0, (now - start) / 0.1)) : 0.0f;
            if (start >= 0.0 && now - start > 0.4) start = -1.0; // (0.1 s in, 0.3 s out)
            shown_weight = std::max(shown_weight, w);     // StandardBlendingRules, before the bone callback
            if (f == cs.our_hit) world.trigger_hit_flinch(shot_at(822, JPH::Vec3(5.0f, 0.0f, 55.0f)));
            std::vector<float> s;
            rig.body(JPH::Vec3::sZero(), 0.0f, 38.0f, 0.0f, s);
            s.resize(desc.bones.size() * 12);
            world.on_client_bones(822, 70, reinterpret_cast<void*>(0x8202u), key, s.data(), static_cast<int>(desc.bones.size()), now);
            world.step(1.0f / 60.0f, 1.0f);
        }
        std::printf("v0.8.2 game flinch, %s: largest weight on screen %.2f (%u cancels)\n", cs.name, shown_weight,
                    world.live().flinch_cancels());
        if (cs.humanoid) CHECK(shown_weight == 0.0f);
        else CHECK(shown_weight > 0.9f && world.live().flinch_cancels() == 0);
        world.shutdown();
    }
}

// Every push angle: which game stumble plays. A small stumble from the front never gets the 0.5 s straight-back clip.
void test_push_angles() {
    jr::NpcBumpConfig c;
    jr::clamp_bump_config(c);
    int straight_back = 0, cases = 0;
    // The player runs along +x at 220 in/s (a small stumble) into an NPC that faces it (yaw 180: its right is +y).
    for (float offset : {-16.0f, -10.0f, -5.0f, -1.0f, 0.0f, 1.0f, 5.0f, 10.0f, 16.0f}) {
        jr::BumpInput in;
        in.player_vel[0] = 220.0f;
        in.npc_pos[0] = 30.0f;
        in.npc_pos[1] = -offset; // offset > 0: the player meets the NPC's right shoulder (on the player's left)
        in.npc_yaw = 180.0f;
        const jr::BumpDecision d = jr::decide_bump(c, in);
        if (d.reaction != jr::BumpReaction::Stumble) continue;
        ++cases;
        const jr::BumpDir clip = jr::stumble_direction(d, in.npc_yaw, in.npc_pos, false, c.side_back_stumbles);
        if (clip == jr::BumpDir::Back) ++straight_back;
        CHECK(d.dir == jr::BumpDir::Back); // the game's own choice for all of these: the short straight-back clip
        if (offset >= 5.0f) CHECK(clip == jr::BumpDir::Left);   // into the right shoulder: the middle goes back-left
        if (offset <= -5.0f) CHECK(clip == jr::BumpDir::Right);
        CHECK(jr::stumble_direction(d, in.npc_yaw, in.npc_pos, false, false) == jr::BumpDir::Back); // the switch off: as before
        CHECK(jr::stumble_direction(d, in.npc_yaw, in.npc_pos, true, true) == jr::BumpDir::Back);   // a heavy stagger: as before
    }
    std::printf("v0.8.2 front pushes: %d small stumbles, %d of them the straight-back clip\n", cases, straight_back);
    CHECK(cases >= 7);
    CHECK(straight_back == 0);
    // Exactly straight on: the two sides take turns.
    jr::BumpInput in;
    in.player_vel[0] = 220.0f;
    in.npc_pos[0] = 30.0f;
    in.npc_yaw = 180.0f;
    const jr::BumpDecision d = jr::decide_bump(c, in);
    CHECK(jr::stumble_direction(d, in.npc_yaw, in.npc_pos, false, true, true) == jr::BumpDir::Left);
    CHECK(jr::stumble_direction(d, in.npc_yaw, in.npc_pos, false, true, false) == jr::BumpDir::Right);
    // From behind and from the sides the game's choice stays.
    in.npc_yaw = 0.0f; // facing away: pushed forward
    CHECK(jr::stumble_direction(jr::decide_bump(c, in), in.npc_yaw, in.npc_pos, false, true) == jr::BumpDir::Forward);
    in.npc_yaw = 90.0f; // facing +y, the player comes from its left: pushed to its right
    CHECK(jr::decide_bump(c, in).dir == jr::BumpDir::Right);
    CHECK(jr::stumble_direction(jr::decide_bump(c, in), in.npc_yaw, in.npc_pos, false, true) == jr::BumpDir::Right);
    in.npc_yaw = -90.0f;
    CHECK(jr::stumble_direction(jr::decide_bump(c, in), in.npc_yaw, in.npc_pos, false, true) == jr::BumpDir::Left);
}

// The facts the choice above rests on, read from the game's own models.
struct SeqFacts {
    bool found = false;
    int frames = 0;
    float fps = 0.0f;
    int flags = 0;
    float root_at_frame2 = 0.0f; // inches the extracted root motion has moved along x by frame 2
    float duration() const { return fps > 0.0f ? (frames - 1) / fps : 0.0f; }
};

bool read_sequence_facts(const std::vector<std::uint8_t>& f, const char* label, SeqFacts& out) {
    auto i32 = [&](std::size_t o) { int v = 0; if (o + 4 <= f.size()) std::memcpy(&v, f.data() + o, 4); return v; };
    auto f32 = [&](std::size_t o) { float v = 0.0f; if (o + 4 <= f.size()) std::memcpy(&v, f.data() + o, 4); return v; };
    if (f.size() < 0x19c || i32(4) != 2531) return false;
    const int n = i32(0x110), at = i32(0x114), anims = i32(0x10C);
    for (int k = 0; k < n && k < 4096; ++k) {
        const std::size_t d = static_cast<std::size_t>(at) + static_cast<std::size_t>(k) * 0x2fc;
        if (d + 0x2fc > f.size()) return false;
        const std::size_t name = d + static_cast<std::size_t>(i32(d));
        if (name >= f.size() || std::strcmp(reinterpret_cast<const char*>(f.data() + name), label) != 0) continue;
        std::int16_t anim = 0;
        std::memcpy(&anim, f.data() + d + 56, 2); // the sequence's first animation (client.dll 0x1008C060)
        const std::size_t a = static_cast<std::size_t>(anims) + static_cast<std::size_t>(anim) * 72; // mstudioanimdesc_t
        out.found = true;
        out.flags = i32(d + 8);
        out.fps = f32(a + 4);
        out.frames = i32(a + 12);
        const int moves = i32(a + 16), move_at = i32(a + 20);
        if (moves > 0) out.root_at_frame2 = f32(a + static_cast<std::size_t>(move_at) + 32); // first movement: ends at frame 2
        return true;
    }
    return false;
}

void test_stumble_clip_facts() {
    if (!v070::kGame[0]) {
        std::printf("v0.8.2: game dir not set: stumble clip facts skipped\n");
        return;
    }
    jr::DiskGameFiles files(v070::kGame, {"Unofficial_Patch", "Vampire"});
    for (const char* sex : {"male", "female"}) {
        std::vector<std::uint8_t> f;
        const std::string path = std::string("models/character/shared/") + sex + "/meleeshared_onehand.mdl";
        if (!files.read(path, f)) {
            std::printf("v0.8.2: %s not found: stumble clip facts skipped\n", path.c_str());
            continue;
        }
        SeqFacts back, left, right;
        CHECK(read_sequence_facts(f, "knockback_small_high_back", back));
        CHECK(read_sequence_facts(f, "knockback_small_high_left", left));
        CHECK(read_sequence_facts(f, "knockback_small_high_right", right));
        std::printf("v0.8.2 %s stumbles: back %d frames %.2f s (root %.1f in by frame 2, flags %d), left %.2f s, right %.2f s\n", sex,
                    back.frames, back.duration(), back.root_at_frame2, back.flags, left.duration(), right.duration());
        CHECK(back.duration() < 0.6f);                     // the short one ...
        CHECK(back.root_at_frame2 < -15.0f);               // ... that throws the root back in two frames
        CHECK(left.duration() > 1.0f && right.duration() > 1.0f);
        CHECK((back.flags & 2) && (left.flags & 2) && (right.flags & 2)); // STUDIO_SNAP: the game never blends into them
    }
}

// A stumble whose extracted root motion jerks the entity itself 20 in back within two frames (knockback_small_high_back at
// 30 fps), ending after 0.5 s: the shown body must not ride that jerk.
void test_stumble_root_jerk() {
    Rig rig;
    auto run = [&](bool smooth, float& worst_in, float& worst_out, float& limb) {
        jr::PhysicsWorld world;
        load_floor(world);
        jr::PhysicsTuning t = world.tuning();
        t.smooth_stumbles = smooth;
        world.apply_tuning(t);
        world.register_model_for_test(g_live_key, rig.desc);
        int sequence = 1;
        float cycle = 0.0f, origin_x = 0.0f;
        jr::LiveHooks hooks;
        hooks.read_state = [&](const void*, jr::LiveAnimState& o) {
            o.sequence = sequence;
            o.cycle = cycle;
            o.origin[0] = origin_x; o.origin[1] = 0.0f; o.origin[2] = 0.0f;
            o.yaw = 0.0f;
            return true;
        };
        hooks.read_sequence = [](const void*, int s, jr::LiveSequenceInfo& o) {
            o.name = s == 5 ? "knockback_smallhigh" : "idle01";
            o.activity = s == 5 ? "ACT_KNOCKBACK_SMALL_HIGH_BACK" : "ACT_IDLE";
            return true;
        };
        world.set_live_hooks(std::move(hooks));
        // The clip's root (frames at 30 fps): 0, -19.8 by frame 2, -26.1 (4), -31.4 (6), -36.3 (8), -39.0 (10), -36.7 (12), -32.7.
        const float keys[] = {0.0f, -9.9f, -19.8f, -23.0f, -26.1f, -28.7f, -31.4f, -33.9f, -36.3f, -37.7f, -39.0f, -37.9f, -36.7f,
                              -34.7f, -32.7f, -32.7f};
        std::vector<float> prev;
        worst_in = worst_out = limb = 0.0f;
        for (int f = 0; f < 120; ++f) {
            const double now = 1.0 + f / 60.0;
            const int k = f - 30; // the stumble runs frames 30..59 (0.5 s)
            sequence = (k >= 0 && k < 30) ? 5 : 1;
            cycle = sequence == 5 ? k / 30.0f : 0.0f;
            if (k >= 0) origin_x = k < 30 ? keys[std::min(15, k / 2)] + (k % 2 ? 0.5f * (keys[std::min(15, k / 2 + 1)] - keys[std::min(15, k / 2)]) : 0.0f) : -32.7f;
            std::vector<float> s;
            rig.body(JPH::Vec3(origin_x, 0.0f, 0.0f), sequence == 5 ? 0.25f : 0.0f, sequence == 5 ? 35.0f : 38.0f, sequence == 5 ? 0.25f : 0.0f, s);
            world.on_client_bones(823, 70, reinterpret_cast<void*>(0x8203u), g_live_key, s.data(), rig.nb, now);
            if (!prev.empty()) {
                const float step = rig.jump(prev, s);
                if (k >= 0 && k < 30) worst_in = std::max(worst_in, step);
                if (k >= 30) worst_out = std::max(worst_out, step);
            }
            limb = std::max(limb, rig.limb_error(s));
            prev = s;
            world.step(1.0f / 60.0f, 1.0f);
        }
        world.shutdown();
    };
    float raw_in, raw_out, raw_limb, in, out, limb;
    run(false, raw_in, raw_out, raw_limb);
    run(true, in, out, limb);
    std::printf("v0.8.2 front-push stumble (root jerks 20 in in two frames): largest bone step into it %.2f in a frame (game %.2f), out "
                "of it %.2f (game %.2f), limb err %.3f\n", in, raw_in, out, raw_out, limb);
    CHECK(raw_in > 8.0f);
    CHECK(in < 0.55f * raw_in);
    CHECK(out < 0.5f * raw_out + 0.5f);
    CHECK(limb < 0.75f);
    // Same-frame entity root-motion jump on the exact frame the sequence changes (network snapshot coalescing):
    // start_fade must hold the previous world root rather than snapping along with entity.origin.
    {
        jr::PhysicsWorld world;
        load_floor(world);
        world.register_model_for_test(g_live_key, rig.desc);
        int sequence = 1;
        float origin_x = 0.0f;
        jr::LiveHooks hooks;
        hooks.read_state = [&](const void*, jr::LiveAnimState& o) {
            o.sequence = sequence;
            o.cycle = 0.0f;
            o.origin[0] = origin_x; o.origin[1] = 0.0f; o.origin[2] = 0.0f;
            o.yaw = 0.0f;
            return true;
        };
        hooks.read_sequence = [](const void*, int s, jr::LiveSequenceInfo& o) {
            o.name = s == 5 ? "knockback_small_high_left" : "idle01";
            o.activity = s == 5 ? "ACT_KNOCKBACK_SMALL_HIGH_LEFT" : "ACT_IDLE";
            return true;
        };
        world.set_live_hooks(std::move(hooks));
        std::vector<float> prev;
        float frame0_jump = 0.0f;
        for (int f = 0; f < 35; ++f) {
            sequence = (f >= 20) ? 5 : 1;
            origin_x = (f >= 20) ? -12.0f : 0.0f; // entity jumps -12 in on the exact sequence-change frame
            std::vector<float> s;
            rig.body(JPH::Vec3(origin_x, 0.0f, 0.0f), sequence == 5 ? 0.25f : 0.0f, sequence == 5 ? 35.0f : 38.0f, 0.0f, s);
            world.on_client_bones(825, 70, reinterpret_cast<void*>(0x8205u), g_live_key, s.data(), rig.nb, 1.0 + f / 60.0);
            if (f == 20) frame0_jump = rig.jump(prev, s);
            prev = s;
            world.step(1.0f / 60.0f, 1.0f);
        }
        std::printf("v0.8.2 same-frame root jump (-12 in on seq switch): frame-0 bone step %.2f in\n", frame0_jump);
        CHECK(frame0_jump < 1.0f);
        world.shutdown();
    }
}

// On the game's own guard (spine, spine1, spine2, neck, clavicles, hands): every zone, every part stays its length.
void test_real_guard(const v072::RealModel& m) {
    const std::vector<float> stand = v072::pose(m, {}, JPH::Quat::sIdentity(), JPH::Vec3::sZero());
    const int chest = m.bone("Bip01 Spine2"), head = m.bone("Bip01 Head"), lhand = m.bone("Bip01 L Hand"), pelvis = m.bone("Bip01 Pelvis");
    if (chest < 0 || head < 0 || lhand < 0 || pelvis < 0) { CHECK(false); return; }
    auto at = [&](int b) { return JPH::Vec3(stand[b * 12 + 3], stand[b * 12 + 7], stand[b * 12 + 11]); };
    struct Zone { const char* name; JPH::Vec3 where; int watch; };
    const Zone zones[] = {{"chest", at(chest) + JPH::Vec3(6, 0, 2), chest}, {"head", at(head) + JPH::Vec3(4, 0, 3), head},
                          {"left hand", at(lhand), lhand}};
    for (const Zone& z : zones) {
        jr::PhysicsWorld world;
        load_floor(world);
        static char key[512];
        world.register_model_for_test(key, m.desc);
        float peak = 0.0f, stretch = 0.0f, step = 0.0f;
        int worst_bone = 0;
        bool finite = true, physical = false;
        std::vector<float> prev = stand;
        for (int f = 0; f < 150; ++f) {
            std::vector<float> d = stand;
            if (f == 5) {
                jr::KillEvent ev = shot_at(824, z.where);
                world.trigger_hit_flinch(ev);
            }
            world.on_client_bones(824, 70, reinterpret_cast<void*>(0x8204u), key, d.data(), m.nb, 1.0 + f / 60.0);
            const jr::HitReaction* r = world.live().reaction_of(824);
            physical = physical || (r && r->physical());
            for (float v : d) finite = finite && std::isfinite(v);
            for (int b = 0; b < m.nb; ++b) {
                const int p = m.desc.bones[static_cast<std::size_t>(b)].parent;
                const JPH::Vec3 db(d[b * 12 + 3], d[b * 12 + 7], d[b * 12 + 11]);
                if (b == z.watch) peak = std::max(peak, (db - at(b)).Length());
                step = std::max(step, (db - JPH::Vec3(prev[b * 12 + 3], prev[b * 12 + 7], prev[b * 12 + 11])).Length());
                if (p < 0 || b == pelvis) continue; // (the hips shift against the skinless Bip01 root by design)
                const JPH::Vec3 dp(d[p * 12 + 3], d[p * 12 + 7], d[p * 12 + 11]);
                const float st = std::fabs((db - dp).Length() - (at(b) - at(p)).Length());
                if (st > stretch) { stretch = st; worst_bone = b; }
            }
            prev = d;
            world.step(1.0f / 60.0f, 1.0f);
        }
        const jr::HitReaction* r = world.live().reaction_of(824);
        std::printf("v0.8.2 real guard, %s shot: active ragdoll %d, struck part %.2f in, largest step %.2f in/frame, bones stretch "
                    "%.4f in (%s), over %d\n", z.name, physical ? 1 : 0, peak, step, stretch,
                    m.desc.bones[static_cast<std::size_t>(worst_bone)].name.c_str(), (!r || !r->active()) ? 1 : 0);
        CHECK(finite && physical);
        CHECK(peak > 1.0f && peak < 16.0f);
        CHECK(step < 2.6f);
        CHECK(stretch < 0.02f);
        CHECK(!r || !r->active());
        CHECK(world.active_ragdoll_count() == 0);
        world.shutdown();
    }
}

void test_v082() {
    test_physical_hits();
    test_game_flinch_never_shows();
    test_push_angles();
    test_stumble_clip_facts();
    test_stumble_root_jerk();
    if (!v070::kGame[0]) {
        std::printf("v0.8.2: game dir not set: real hit reactions skipped\n");
        return;
    }
    jr::DiskGameFiles files(v070::kGame, {"Unofficial_Patch", "Vampire"});
    v072::RealModel guard;
    if (v072::load_real(files, "models/character/npc/common/security_guard/security_guard.mdl", guard)) {
        test_death_at_peak(guard);
        test_real_guard(guard);
    } else {
        std::printf("v0.8.2: the game's guard model was not found: real hit reactions skipped\n");
    }
}

} // namespace v082

// ---- v0.8.3: active death (dying collapse motor decay) ----
namespace v083 {

void test_death_collapse() {
    if (!v070::kGame[0]) {
        std::printf("v0.8.3: game dir not set: death collapse test skipped\n");
        return;
    }
    jr::DiskGameFiles files(v070::kGame, {"Unofficial_Patch", "Vampire"});
    v072::RealModel guard;
    if (!v072::load_real(files, "models/character/npc/common/security_guard/security_guard.mdl", guard)) {
        std::printf("v0.8.3: guard model not found: death collapse test skipped\n");
        return;
    }
    const int head_b = guard.bone("Bip01 Head"), pelvis_b = guard.bone("Bip01 Pelvis");
    if (head_b < 0 || pelvis_b < 0) { CHECK(false); return; }

    auto run_kill = [&](bool collapse_on, bool prone, jr::HitKind hk, float& head_z_025, float& head_z_end, float& min_z,
                        bool& active_start, bool& active_end) {
        jr::PhysicsWorld world;
        load_floor(world);
        jr::PhysicsTuning t = world.tuning();
        t.death_collapse = collapse_on;
        world.apply_tuning(t);
        const JPH::Quat rot = prone ? JPH::Quat::sRotation(JPH::Vec3::sAxisX(), 90.0f * v072::kRad) : JPH::Quat::sIdentity();
        const std::vector<float> start = v072::pose(guard, {}, rot, JPH::Vec3(0.0f, 0.0f, prone ? 10.0f : 3.0f));
        jr::KillEvent ev;
        ev.entity_index = 830;
        ev.entity_handle = 830;
        ev.force[0] = (hk == jr::HitKind::Blast) ? -14000.0f : -2200.0f;
        ev.damage = (hk == jr::HitKind::Blast) ? 90.0f : 25.0f;
        ev.hit_kind = static_cast<std::uint8_t>(hk);
        CHECK(world.spawn_ragdoll_for_test(830, reinterpret_cast<void*>(0x8300u), guard.desc, start.data(), ev, 1.0));
        active_start = world.entity_collapse_active(830);
        head_z_025 = head_z_end = 0.0f;
        min_z = 1e9f;
        double now = 1.0;
        for (int f = 0; f < 150; ++f) {
            world.step(1.0f / 60.0f, 1.0f);
            now += 1.0 / 60.0;
            if (f == 14 || f == 149) {
                const std::vector<float> d = v072::draw(world, 830, start, guard.nb, now);
                const float hz = d[head_b * 12 + 11];
                if (f == 14) head_z_025 = hz;
                if (f == 149) {
                    head_z_end = hz;
                    for (const char* bn : {"Bip01 Pelvis", "Bip01 Spine2", "Bip01 Head", "Bip01 L Forearm", "Bip01 R Forearm",
                                           "Bip01 L Hand", "Bip01 R Hand", "Bip01 L Calf", "Bip01 R Calf"}) {
                        const int bi = guard.bone(bn);
                        if (bi >= 0) min_z = std::min(min_z, d[bi * 12 + 11]);
                    }
                }
            }
        }
        active_end = world.entity_collapse_active(830);
        world.shutdown();
    };

    float hz_c, hend_c, minz_c, hz_l, hend_l, minz_l;
    bool act_s_c, act_e_c, act_s_l, act_e_l;
    run_kill(true, false, jr::HitKind::Bullet, hz_c, hend_c, minz_c, act_s_c, act_e_c);
    run_kill(false, false, jr::HitKind::Bullet, hz_l, hend_l, minz_l, act_s_l, act_e_l);
    std::printf("v0.8.3 death collapse (standing pistol): active %d->%d (limp %d->%d), head z at 0.25s %.1f in (limp %.1f), "
                "settled head %.1f in (limp %.1f), min_z %.2f in\n",
                act_s_c ? 1 : 0, act_e_c ? 1 : 0, act_s_l ? 1 : 0, act_e_l ? 1 : 0, hz_c, hz_l, hend_c, hend_l, minz_c);
    CHECK(act_s_c && !act_e_c);    // starts active on upright kill, finishes cleanly
    CHECK(!act_s_l && !act_e_l);   // off when death_collapse = 0
    CHECK(hend_c < 20.0f);         // collapses fully to the floor (does not stay propped up)
    CHECK(minz_c > -1.5f);         // no floor tunneling

    // Already-prone NPC skips collapse immediately.
    float hz_p, hend_p, minz_p;
    bool act_s_p, act_e_p;
    run_kill(true, true, jr::HitKind::Bullet, hz_p, hend_p, minz_p, act_s_p, act_e_p);
    CHECK(!act_s_p && !act_e_p);

    // Blast kill still launches and finishes collapse cleanly.
    float hz_b, hend_b, minz_b;
    bool act_s_b, act_e_b;
    run_kill(true, false, jr::HitKind::Blast, hz_b, hend_b, minz_b, act_s_b, act_e_b);
    std::printf("v0.8.3 death collapse (blast): active %d->%d, settled head %.1f in, min_z %.2f in\n",
                act_s_b ? 1 : 0, act_e_b ? 1 : 0, hend_b, minz_b);
    CHECK(act_s_b && !act_e_b);
    CHECK(hend_b < 20.0f && minz_b > -1.5f);
}

} // namespace v083

namespace v084 {

// v0.8.4: Euphoria-inspired loose airborne reactions (shock delay -> Windmill/Pedal -> CatchFall -> limp impact),
// randomized shockSpin launch diversity, and mid-air end_knockback guard.
void test_airborne_reactions() {
    if (!v070::kGame[0]) {
        std::printf("v0.8.4: game dir not set: airborne test skipped\n");
        return;
    }
    jr::DiskGameFiles files(v070::kGame, {"Unofficial_Patch", "Vampire"});
    v072::RealModel guard;
    if (!v072::load_real(files, "models/character/npc/common/security_guard/security_guard.mdl", guard)) {
        std::printf("v0.8.4: guard model not found: airborne test skipped\n");
        return;
    }

    auto run_drop = [&](bool enabled, float start_z_in, float vx_force, bool& saw_windmill, bool& saw_catch,
                        int& end_phase, float& min_z_in) {
        jr::PhysicsWorld world;
        load_floor(world);
        jr::PhysicsTuning t = world.tuning();
        t.airborne_reactions = enabled;
        t.airborne_on_death = true;
        t.death_collapse = true;
        world.apply_tuning(t);

        const std::vector<float> start = v072::pose(guard, {}, JPH::Quat::sIdentity(), JPH::Vec3(0.0f, 0.0f, start_z_in));
        jr::KillEvent ev;
        ev.entity_index = 840;
        ev.entity_handle = 840u;
        ev.damage = 50.0f;
        ev.hit_kind = static_cast<std::uint8_t>(jr::HitKind::Blast);
        ev.force[0] = vx_force;
        ev.force[2] = 500.0f;
        CHECK(world.spawn_ragdoll_for_test(840, nullptr, guard.desc, start.data(), ev, 1.0, jr::RagdollMode::Dead));

        saw_windmill = saw_catch = false;
        min_z_in = 1e9f;
        double now = 1.0;
        for (int f = 0; f < 210; ++f) {
            world.step(1.0f / 60.0f, 1.0f);
            now += 1.0 / 60.0;
            const int ph = world.entity_airborne_phase(840);
            if (f < 8) CHECK(ph == 0); // shock delay: 100% limp on launch
            if (ph == 1) saw_windmill = true;
            if (ph == 2) saw_catch = true;
            if (f == 209) {
                const std::vector<float> d = v072::draw(world, 840, start, guard.nb, now);
                for (const char* bn : {"Bip01 Pelvis", "Bip01 Spine2", "Bip01 Head", "Bip01 L Forearm", "Bip01 R Forearm",
                                       "Bip01 L Hand", "Bip01 R Hand", "Bip01 L Calf", "Bip01 R Calf"}) {
                    const int bi = guard.bone(bn);
                    if (bi >= 0) min_z_in = std::min(min_z_in, d[bi * 12 + 11]);
                }
            }
        }
        end_phase = world.entity_airborne_phase(840);
        world.shutdown();
    };

    // 1. High elevated blast fall (140 in = ~3.5 m up): shock delay -> Windmill -> CatchFall -> limp touchdown (0).
    bool w1, c1;
    int end1 = -1;
    float minz1 = 0.0f;
    run_drop(true, 140.0f, 6000.0f, w1, c1, end1, minz1);
    std::printf("v0.8.4 airborne high fall: windmill=%d catchfall=%d end_phase=%d min_z=%.2f in\n",
                w1 ? 1 : 0, c1 ? 1 : 0, end1, minz1);
    CHECK(w1 && c1);
    CHECK(end1 == 0);
    CHECK(minz1 > -1.5f);

    // 2. Normal standing floor kill (z = 3 in, low velocity): MUST NOT trigger airborne reactions.
    bool w2, c2;
    int end2 = -1;
    float minz2 = 0.0f;
    run_drop(true, 3.0f, 800.0f, w2, c2, end2, minz2);
    CHECK(!w2 && !c2);

    // 3. Toggle airborne_reactions = 0 disables all phases completely.
    bool w3, c3;
    int end3 = -1;
    float minz3 = 0.0f;
    run_drop(false, 140.0f, 6000.0f, w3, c3, end3, minz3);
    CHECK(!w3 && !c3 && end3 == 0);

    // 4. Two side-by-side NPCs hit by the exact same punch diverge into distinct poses (shockSpin + jitter).
    {
        jr::PhysicsWorld world;
        load_floor(world);
        const std::vector<float> sA = v072::pose(guard, {}, JPH::Quat::sIdentity(), JPH::Vec3(0.0f, -40.0f, 3.0f));
        const std::vector<float> sB = v072::pose(guard, {}, JPH::Quat::sIdentity(), JPH::Vec3(0.0f,  40.0f, 3.0f));
        jr::KillEvent evA, evB;
        evA.entity_index = 841; evA.entity_handle = 841u; evA.damage = 45.0f; evA.hit_kind = static_cast<std::uint8_t>(jr::HitKind::Potence);
        evA.force[0] = 4500.0f; evA.force[2] = 1200.0f;
        evB = evA; evB.entity_index = 842; evB.entity_handle = 842u;
        CHECK(world.spawn_ragdoll_for_test(841, nullptr, guard.desc, sA.data(), evA, 1.0, jr::RagdollMode::Knockback));
        CHECK(world.spawn_ragdoll_for_test(842, nullptr, guard.desc, sB.data(), evB, 1.0, jr::RagdollMode::Knockback));
        double now = 1.0;
        for (int f = 0; f < 24; ++f) { world.step(1.0f / 60.0f, 1.0f); now += 1.0 / 60.0; }
        const std::vector<float> dA = v072::draw(world, 841, sA, guard.nb, now);
        const std::vector<float> dB = v072::draw(world, 842, sB, guard.nb, now);
        // Compare pelvis-relative bone positions (removes the 80-in Y offset): limbs must diverge visibly!
        const int pb = guard.bone("Bip01 Pelvis");
        float max_diff = 0.0f;
        for (const char* bn : {"Bip01 Head", "Bip01 L Hand", "Bip01 R Hand", "Bip01 L Calf", "Bip01 R Calf"}) {
            const int bi = guard.bone(bn);
            if (bi < 0) continue;
            const float dx = (dA[bi * 12 + 3] - dA[pb * 12 + 3]) - (dB[bi * 12 + 3] - dB[pb * 12 + 3]);
            const float dy = (dA[bi * 12 + 7] - dA[pb * 12 + 7]) - (dB[bi * 12 + 7] - dB[pb * 12 + 7]);
            const float dz = (dA[bi * 12 + 11] - dA[pb * 12 + 11]) - (dB[bi * 12 + 11] - dB[pb * 12 + 11]);
            max_diff = std::max(max_diff, std::sqrt(dx * dx + dy * dy + dz * dz));
        }
        std::printf("v0.8.4 twin punch diversity: max pelvis-relative limb divergence %.2f in\n", max_diff);
        CHECK(max_diff > 4.0f);
        world.shutdown();
    }

    // 5. Mid-air end_knockback guard: premature end_knockback while high in midair does NOT snap into Recovering!
    {
        jr::PhysicsWorld world;
        load_floor(world);
        const std::vector<float> start = v072::pose(guard, {}, JPH::Quat::sIdentity(), JPH::Vec3(0.0f, 0.0f, 160.0f));
        jr::KillEvent ev;
        ev.entity_index = 843; ev.entity_handle = 843u; ev.damage = 40.0f; ev.hit_kind = static_cast<std::uint8_t>(jr::HitKind::Potence);
        ev.force[0] = 2000.0f; ev.force[2] = 2000.0f;
        CHECK(world.spawn_ragdoll_for_test(843, nullptr, guard.desc, start.data(), ev, 1.0, jr::RagdollMode::Knockback));
        double now = 1.0;
        for (int f = 0; f < 30; ++f) { // 0.50 s > knockback_min_time (0.45 s), still well above floor!
            world.step(1.0f / 60.0f, 1.0f);
            now += 1.0 / 60.0;
            if (f == 15) world.end_knockback(843);
            std::vector<float> b = start;
            world.on_client_bones(843, 843u, nullptr, nullptr, b.data(), guard.nb, now);
        }
        const jr::RagdollMode mid_mode = world.entity_ragdoll_mode(843);
        std::printf("v0.8.4 mid-air end_knockback guard: mode at 0.50s while airborne = %d (expected Knockback=1)\n", static_cast<int>(mid_mode));
        CHECK(mid_mode == jr::RagdollMode::Knockback);
        world.shutdown();
    }
}

} // namespace v084

// ---- v0.8.5: limb floor-phasing rescue ----
namespace v085 {

void test_v085() {
    if (!v070::kGame[0]) {
        std::printf("v0.8.5: game dir not set: skipped\n");
        return;
    }
    jr::DiskGameFiles files(v070::kGame, {"Unofficial_Patch", "Vampire"});
    v072::RealModel guard;
    if (!v072::load_real(files, "models/character/npc/common/security_guard/security_guard.mdl", guard)) {
        std::printf("v0.8.5: guard model not found: skipped\n");
        return;
    }
    const int lfore_b = guard.bone("Bip01 L Forearm");
    const int lcalf_b = guard.bone("Bip01 L Calf");
    if (lfore_b < 0 || lcalf_b < 0) { CHECK(false); return; }

    // Floor-phasing rescue: drive a prone corpse's forearm and calf straight down into the single-sided floor slab
    // (right inside the old 1.8..2.4 in blind spot) and verify rescue_tunneled_limbs lifts both cleanly back above z=0.
    {
        jr::PhysicsWorld world;
        load_floor(world);
        const JPH::Quat prone = JPH::Quat::sRotation(JPH::Vec3::sAxisX(), 90.0f * v072::kRad);
        const std::vector<float> start = v072::pose(guard, {}, prone, JPH::Vec3(0.0f, 0.0f, 8.0f));
        jr::KillEvent ev;
        ev.entity_index = 856;
        ev.entity_handle = 856u;
        CHECK(world.spawn_ragdoll_for_test(856, reinterpret_cast<void*>(0x8560u), guard.desc, start.data(), ev, 1.0));
        double now = 1.0;
        for (int f = 0; f < 45; ++f) { world.step(1.0f / 60.0f, 1.0f); now += 1.0 / 60.0; }
        const int fpart = world.part_for_bone_for_test(856, lfore_b);
        const int cpart = world.part_for_bone_for_test(856, lcalf_b);
        CHECK(fpart >= 0 && cpart >= 0);
        // Slam forearm and calf downward hard toward the single-sided floor.
        const float slam[3] = {0.0f, 0.0f, -45.0f};
        world.push_part_for_test(856, fpart, slam);
        world.push_part_for_test(856, cpart, slam);
        for (int f = 0; f < 90; ++f) { world.step(1.0f / 60.0f, 1.0f); now += 1.0 / 60.0; }
        const std::vector<float> d = v072::draw(world, 856, start, guard.nb, now);
        const float fz = d[lfore_b * 12 + 11];
        const float cz = d[lcalf_b * 12 + 11];
        std::printf("v0.8.5 floor-slam rescue: settled forearm_z %.2f in, calf_z %.2f in\n", fz, cz);
        CHECK(fz > -0.8f);
        CHECK(cz > -0.8f);
        world.shutdown();
    }
}

} // namespace v085

// ---- v0.8.6: smart corpse cleanup persistence & Skyrim-style hold-E body dragging ----
namespace v086 {

void test_corpse_cleanup() {
    // 1. Exterior vs interior map classification.
    CHECK(jr::is_exterior_map("sm_hub_1"));
    CHECK(jr::is_exterior_map("LA_HUB_1"));
    CHECK(jr::is_exterior_map("hw_hub_1"));
    CHECK(jr::is_exterior_map("ch_hub_1"));
    CHECK(jr::is_exterior_map("sm_pier_1"));
    CHECK(jr::is_exterior_map("hw_cemetery_1"));
    CHECK(!jr::is_exterior_map("sm_medical_1"));
    CHECK(!jr::is_exterior_map("sm_asylum_1"));
    CHECK(!jr::is_exterior_map("la_empire_1"));
    CHECK(!jr::is_exterior_map("la_ventruetower_1"));

    // 2. Config clamping.
    jr::CorpseCleanupConfig cfg;
    cfg.vicinity_radius = std::nanf("");
    cfg.cleanup_delay = -10.0f;
    cfg.interior_leave_delay = 999999.0f;
    jr::clamp_cleanup_config(cfg);
    CHECK(cfg.vicinity_radius == 750.0f);
    CHECK(cfg.cleanup_delay == 5.0f);
    CHECK(cfg.interior_leave_delay == 7200.0f);

    // 3. Exterior vicinity keep, away countdown, return reset, expiration, and dragging protection.
    cfg = jr::CorpseCleanupConfig{};
    jr::CorpseCleanupTracker tr;
    tr.on_enter_map("sm_hub_1", cfg);
    CHECK(!tr.current_is_interior());
    const float cpos[3] = {0.0f, 0.0f, 0.0f};
    const float near_p[3] = {300.0f, 0.0f, 0.0f};
    const float far_p[3] = {1200.0f, 0.0f, 0.0f};
    tr.register_corpse(101u, cpos);
    for (int i = 0; i < 200; ++i) tr.tick(1.0f, near_p, cfg);
    CHECK(tr.should_keep(101u, cfg));
    CHECK(tr.counting_down_count() == 0);

    // Move away for 30 s (< 60 s delay): still kept, countdown active.
    for (int i = 0; i < 30; ++i) tr.tick(1.0f, far_p, cfg);
    CHECK(tr.should_keep(101u, cfg));
    CHECK(tr.counting_down_count() == 1);

    // Return within vicinity: countdown resets.
    tr.tick(1.0f, near_p, cfg);
    CHECK(tr.should_keep(101u, cfg));
    CHECK(tr.counting_down_count() == 0);

    // Move away for 65 s (>= 60 s delay): allowed to vanish.
    for (int i = 0; i < 65; ++i) tr.tick(1.0f, far_p, cfg);
    CHECK(!tr.should_keep(101u, cfg));

    // Dragging a corpse protects it immediately and updates its position.
    const float dragged_pos[3] = {1150.0f, 0.0f, 0.0f};
    tr.update_corpse_position(101u, dragged_pos, true);
    CHECK(tr.should_keep(101u, cfg));
    tr.update_corpse_position(101u, dragged_pos, false);
    tr.tick(1.0f, far_p, cfg); // now player is only 50 in from dragged_pos -> still kept!
    CHECK(tr.should_keep(101u, cfg));

    // 4. Interior indefinite stay, early return (kept), late return (expired), and save/load roundtrip.
    tr.on_leave_map();
    tr.on_enter_map("sm_medical_1", cfg);
    CHECK(tr.current_is_interior());
    tr.register_corpse(202u, cpos);
    const float very_far[3] = {4000.0f, 0.0f, 0.0f};
    for (int i = 0; i < 600; ++i) tr.tick(1.0f, very_far, cfg);
    CHECK(tr.should_keep(202u, cfg)); // never disappears while inside the same interior!

    // Leave interior, spend 50 s (< 120 s) on hub, save/load, return -> still kept.
    tr.on_leave_map();
    tr.on_enter_map("sm_hub_1", cfg);
    for (int i = 0; i < 50; ++i) tr.tick(1.0f, near_p, cfg);
    const std::string saved_early = tr.serialize();
    jr::CorpseCleanupTracker loaded_early;
    CHECK(loaded_early.deserialize(saved_early));
    loaded_early.on_enter_map("sm_medical_1", cfg);
    CHECK(loaded_early.should_keep(202u, cfg));

    // Leave interior again, spend 150 s (>= 120 s) on hub, save/load, return -> expired!
    loaded_early.on_leave_map();
    loaded_early.on_enter_map("sm_hub_1", cfg);
    for (int i = 0; i < 150; ++i) loaded_early.tick(1.0f, near_p, cfg);
    const std::string saved_late = loaded_early.serialize();
    jr::CorpseCleanupTracker loaded_late;
    CHECK(loaded_late.deserialize(saved_late));
    loaded_late.on_enter_map("sm_medical_1", cfg);
    CHECK(!loaded_late.should_keep(202u, cfg));

    std::printf("v0.8.6 corpse cleanup: exterior/interior/save-load checks passed\n");
}

void test_corpse_dragging() {
    if (!v070::kGame[0]) {
        std::printf("v0.8.6 drag: game dir not set: skipped\n");
        return;
    }
    jr::DiskGameFiles files(v070::kGame, {"Unofficial_Patch", "Vampire"});
    v072::RealModel guard;
    if (!v072::load_real(files, "models/character/npc/common/security_guard/security_guard.mdl", guard)) {
        std::printf("v0.8.6 drag: guard model not found: skipped\n");
        return;
    }

    // Build a flat floor at z=0 plus a solid wall at x=180 in.
    auto load_floor_and_wall = [](jr::PhysicsWorld& w) {
        std::string err;
        CHECK(w.init(err));
        JPH::TriangleList tris;
        const float s = 20.0f; // 20 m (~787 in)
        tris.push_back(JPH::Triangle(JPH::Float3(-s, -s, 0.0f), JPH::Float3(s, -s, 0.0f), JPH::Float3(s, s, 0.0f)));
        tris.push_back(JPH::Triangle(JPH::Float3(-s, -s, 0.0f), JPH::Float3(s, s, 0.0f), JPH::Float3(-s, s, 0.0f)));
        const float wx = 180.0f * jr::kSourceToJolt;
        const float wh = 5.0f;
        // Front face facing -X
        tris.push_back(JPH::Triangle(JPH::Float3(wx, -s, 0.0f), JPH::Float3(wx, -s, wh), JPH::Float3(wx, s, wh)));
        tris.push_back(JPH::Triangle(JPH::Float3(wx, -s, 0.0f), JPH::Float3(wx, s, wh), JPH::Float3(wx, s, 0.0f)));
        CHECK(w.load_world_from_triangles(tris));
    };

    jr::PhysicsWorld world;
    load_floor_and_wall(world);
    const JPH::Quat supine = JPH::Quat::sRotation(JPH::Vec3::sAxisX(), -90.0f * v072::kRad);
    const std::vector<float> start = v072::pose(guard, {}, supine, JPH::Vec3(0.0f, 0.0f, 10.0f));
    jr::KillEvent ev;
    ev.entity_index = 861;
    ev.entity_handle = 861u;
    CHECK(world.spawn_ragdoll_for_test(861, reinterpret_cast<void*>(0x8610u), guard.desc, start.data(), ev, 1.0));
    double now = 1.0;
    for (int f = 0; f < 60; ++f) { world.step(1.0f / 60.0f, 1.0f); now += 1.0 / 60.0; }

    jr::RagdollProbe p0;
    CHECK(world.probe_ragdoll(861, p0));

    // Aim at the settled corpse's pelvis/torso from (-45, 0, 56).
    float eye[3] = {p0.center[0] - 42.0f, p0.center[1], 54.0f};
    float feet[3] = {eye[0], eye[1], 0.0f};
    float dir[3] = {p0.center[0] - eye[0], p0.center[1] - eye[1], p0.center[2] - eye[2]};
    jr::DragTargetInfo info;
    CHECK(world.start_drag_corpse(eye, dir, feet, &info));
    CHECK(world.is_dragging_corpse());
    CHECK(info.entity_index == 861);
    CHECK(!world.player_can_push(861)); // player capsule does not kick the carried body

    // Drag the corpse +95 in along +X and +20 in along +Y while holding it slightly lifted.
    float max_drag_spd = 0.0f;
    float min_drag_z = 1e9f;
    for (int f = 0; f < 120; ++f) {
        const float u = static_cast<float>(f + 1) / 120.0f;
        eye[0] = (p0.center[0] - 42.0f) + 95.0f * u;
        eye[1] = p0.center[1] + 20.0f * u;
        eye[2] = 56.0f;
        feet[0] = eye[0]; feet[1] = eye[1]; feet[2] = 0.0f;
        const float aim[3] = {0.92f, 0.15f, -0.35f};
        CHECK(world.update_drag_corpse(eye, aim, feet, &info));
        world.step(1.0f / 60.0f, 1.0f);
        now += 1.0 / 60.0;
        jr::RagdollProbe pr;
        if (world.probe_ragdoll(861, pr)) {
            max_drag_spd = std::max(max_drag_spd, pr.max_speed);
            min_drag_z = std::min(min_drag_z, pr.min_z);
        }
    }
    jr::RagdollProbe p1;
    CHECK(world.probe_ragdoll(861, p1));
    const float moved = std::hypot(p1.center[0] - p0.center[0], p1.center[1] - p0.center[1]);
    std::printf("v0.8.6 drag: moved %.1f in, max_speed %.2f m/s, min_z %.2f in\n", moved, max_drag_spd, min_drag_z);
    CHECK(moved > 55.0f);
    CHECK(max_drag_spd <= world.tuning().corpse.drag_max_speed + 0.5f);
    CHECK(min_drag_z > -3.0f && p1.min_z > -1.5f);

    // Push aim into the wall at x=180 in: body must stay in front of wall (no tunneling behind x=180).
    for (int f = 0; f < 45; ++f) {
        eye[0] = 152.0f; eye[1] = p1.center[1]; eye[2] = 54.0f;
        feet[0] = eye[0]; feet[1] = eye[1]; feet[2] = 0.0f;
        const float wall_aim[3] = {1.0f, 0.0f, -0.1f};
        world.update_drag_corpse(eye, wall_aim, feet, &info);
        world.step(1.0f / 60.0f, 1.0f);
    }
    jr::RagdollProbe pw;
    CHECK(world.probe_ragdoll(861, pw));
    CHECK(pw.center[0] < 180.0f);

    // Snag auto-release: jump player 220 in away (> 115 in break distance).
    const float far_eye[3] = {pw.center[0] - 220.0f, pw.center[1], 56.0f};
    const float far_feet[3] = {far_eye[0], far_eye[1], 0.0f};
    const float far_aim[3] = {-1.0f, 0.0f, 0.0f};
    CHECK(!world.update_drag_corpse(far_eye, far_aim, far_feet, &info));
    CHECK(!world.is_dragging_corpse());
    CHECK(world.player_can_push(861)); // nudge re-enabled after release

    // Settle after drop: verify calm, motionless rest (no post-drag twitching or contorting).
    float post_drag_late_max_spd = 0.0f;
    for (int f = 0; f < 120; ++f) {
        world.step(1.0f / 60.0f, 1.0f);
        if (f >= 60) { // 1.0..2.0 s after drop: body should be completely calm/settled
            jr::RagdollProbe ps;
            if (world.probe_ragdoll(861, ps)) post_drag_late_max_spd = std::max(post_drag_late_max_spd, ps.max_speed);
        }
    }
    jr::RagdollProbe p_end;
    CHECK(world.probe_ragdoll(861, p_end));
    std::printf("v0.8.6 post-drag settle: 1-2s max_speed %.3f m/s, center_z %.2f in, min_z %.2f in\n",
                post_drag_late_max_spd, p_end.center[2], p_end.min_z);
    CHECK(post_drag_late_max_spd < 0.20f);
    CHECK(p_end.center[2] < 24.0f && p_end.min_z > -2.0f);

    // Hand-grab promotion: aiming directly at Bip01 L Hand promotes to Forearm (not Hand).
    const int lhand_b = guard.bone("Bip01 L Hand");
    const int lfore_b = guard.bone("Bip01 L Forearm");
    if (lhand_b >= 0 && lfore_b >= 0) {
        const int hpart = world.part_for_bone_for_test(861, lhand_b);
        const int fpart = world.part_for_bone_for_test(861, lfore_b);
        float hpos[3] = {};
        if (hpart >= 0 && fpart >= 0 && hpart != fpart && world.ragdoll_part_position(861, hpart, hpos)) {
            const float heye[3] = {hpos[0], hpos[1], hpos[2] + 30.0f};
            const float hfeet[3] = {hpos[0], hpos[1], 0.0f};
            const float hdir[3] = {0.0f, 0.0f, -1.0f};
            jr::DragTargetInfo hinfo;
            if (world.start_drag_corpse(heye, hdir, hfeet, &hinfo)) {
                CHECK(hinfo.part != hpart);
                world.stop_drag_corpse();
            }
        }
    }

    world.shutdown();
}

void test_no_kneeling_death() {
    if (!v070::kGame[0]) {
        std::printf("v0.8.6 no-kneeling: game dir not set: skipped\n");
        return;
    }
    jr::DiskGameFiles files(v070::kGame, {"Unofficial_Patch", "Vampire"});
    v072::RealModel guard;
    if (!v072::load_real(files, "models/character/npc/common/security_guard/security_guard.mdl", guard)) {
        std::printf("v0.8.6 no-kneeling: guard model not found: skipped\n");
        return;
    }
    const int head_b = guard.bone("Bip01 Head");
    const int pelvis_b = guard.bone("Bip01 Pelvis");
    if (head_b < 0 || pelvis_b < 0) { CHECK(false); return; }

    struct Case {
        const char* name;
        bool collapse;
        float fx, fy, fz;
    };
    const Case cases[] = {
        {"zero-force collapse=1", true,   0.0f,   0.0f,    0.0f},
        {"zero-force collapse=0", false,  0.0f,   0.0f,    0.0f},
        {"light front pistol",    true, -400.0f,  0.0f,    0.0f},
        {"light side pistol",     true,   0.0f, 400.0f,    0.0f},
        {"light downward shot",   true,  100.0f,  0.0f, -400.0f},
    };
    for (int ci = 0; ci < 5; ++ci) {
        jr::PhysicsWorld world;
        load_floor(world);
        jr::PhysicsTuning t = world.tuning();
        t.death_collapse = cases[ci].collapse;
        world.apply_tuning(t);
        const std::vector<float> start = v072::pose(guard, {}, JPH::Quat::sIdentity(), JPH::Vec3(0.0f, 0.0f, 3.0f));
        jr::KillEvent ev;
        ev.entity_index = 870 + ci;
        ev.entity_handle = static_cast<std::uint32_t>(870 + ci);
        ev.damage = 25.0f;
        ev.hit_kind = static_cast<std::uint8_t>(jr::HitKind::Bullet);
        ev.force[0] = cases[ci].fx; ev.force[1] = cases[ci].fy; ev.force[2] = cases[ci].fz;
        CHECK(world.spawn_ragdoll_for_test(ev.entity_index, nullptr, guard.desc, start.data(), ev, 1.0, jr::RagdollMode::Dead));
        double now = 1.0;
        for (int f = 0; f < 180; ++f) { world.step(1.0f / 60.0f, 1.0f); now += 1.0 / 60.0; }
        const std::vector<float> d = v072::draw(world, ev.entity_index, start, guard.nb, now);
        const float hz = d[head_b * 12 + 11];
        const float pz = d[pelvis_b * 12 + 11];
        jr::RagdollProbe pr;
        CHECK(world.probe_ragdoll(ev.entity_index, pr));
        std::printf("v0.8.6 standing kill (%s): settled head_z %.1f in, pelvis_z %.1f in, min_z %.2f in\n",
                    cases[ci].name, hz, pz, pr.min_z);
        CHECK(hz < 20.0f); // tipped completely onto the floor (never kneeling upright at ~35-40 in!)
        CHECK(pz < 20.0f);
        CHECK(pr.min_z > -1.5f);
        world.shutdown();
    }

    // 6. Worst-case crouched/hunched combat idle guard (pre-bent knees & forward torso lean, like the screenshot!):
    // even starting ALREADY half-kneeling with arms down and zero kill force, must roll sideways onto the floor!
    {
        const int sp_b = guard.bone("Bip01 Spine");
        const int sp2_b = guard.bone("Bip01 Spine2");
        const int lt_b = guard.bone("Bip01 L Thigh"), rt_b = guard.bone("Bip01 R Thigh");
        const int lc_b = guard.bone("Bip01 L Calf"), rc_b = guard.bone("Bip01 R Calf");
        const int hd_b = guard.bone("Bip01 Head");
        std::vector<std::pair<int, JPH::Quat>> crouch_bend;
        if (sp_b >= 0)  crouch_bend.push_back({sp_b,  JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), -25.0f * v072::kRad)});
        if (sp2_b >= 0) crouch_bend.push_back({sp2_b, JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), -20.0f * v072::kRad)});
        if (hd_b >= 0)  crouch_bend.push_back({hd_b,  JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), -35.0f * v072::kRad)});
        if (lt_b >= 0)  crouch_bend.push_back({lt_b,  JPH::Quat::sRotation(JPH::Vec3::sAxisZ(),  45.0f * v072::kRad)});
        if (rt_b >= 0)  crouch_bend.push_back({rt_b,  JPH::Quat::sRotation(JPH::Vec3::sAxisZ(),  45.0f * v072::kRad)});
        if (lc_b >= 0)  crouch_bend.push_back({lc_b,  JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), -85.0f * v072::kRad)});
        if (rc_b >= 0)  crouch_bend.push_back({rc_b,  JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), -85.0f * v072::kRad)});
        const std::vector<float> pre_kneel0 = v072::pose(guard, crouch_bend, JPH::Quat::sIdentity(), JPH::Vec3::sZero());
        float lo = 1e9f;
        for (int b = 0; b < guard.nb; ++b) lo = std::min(lo, pre_kneel0[static_cast<std::size_t>(b) * 12 + 11]);
        const std::vector<float> pre_kneel = v072::pose(guard, crouch_bend, JPH::Quat::sIdentity(), JPH::Vec3(0.0f, 0.0f, 4.0f - lo));

        jr::PhysicsWorld world;
        load_floor(world);
        jr::KillEvent ev;
        ev.entity_index = 876;
        ev.entity_handle = 876u;
        ev.damage = 20.0f;
        CHECK(world.spawn_ragdoll_for_test(876, nullptr, guard.desc, pre_kneel.data(), ev, 1.0, jr::RagdollMode::Dead));
        double now = 1.0;
        for (int f = 0; f < 180; ++f) { world.step(1.0f / 60.0f, 1.0f); now += 1.0 / 60.0; }
        const std::vector<float> d = v072::draw(world, 876, pre_kneel, guard.nb, now);
        const float hz = d[head_b * 12 + 11];
        const float cz = (sp2_b >= 0) ? d[sp2_b * 12 + 11] : hz;
        const float pz = d[pelvis_b * 12 + 11];
        std::printf("v0.8.6 hunched pre-kneeling kill: settled head_z %.1f in, chest_z %.1f in, pelvis_z %.1f in\n", hz, cz, pz);
        CHECK(hz < 18.0f && cz < 18.0f);
        world.shutdown();
    }

    // 7. Death pose diversity: 6 identical standing guards killed with the exact same pistol shot must settle into
    // genuinely distinct poses (toppling back, twisting sideways, folding forward, sprawling) instead of clones!
    {
        jr::PhysicsWorld world;
        load_floor(world);
        std::vector<std::vector<float>> settled_poses;
        const std::vector<float> base_stand = v072::pose(guard, {}, JPH::Quat::sIdentity(), JPH::Vec3(0.0f, 0.0f, 3.0f));
        for (int k = 0; k < 6; ++k) {
            const float yoff = static_cast<float>(k) * 160.0f;
            const std::vector<float> s = v072::pose(guard, {}, JPH::Quat::sIdentity(), JPH::Vec3(0.0f, yoff, 3.0f));
            jr::KillEvent ev;
            ev.entity_index = 880 + k;
            ev.entity_handle = static_cast<std::uint32_t>(880 + k);
            ev.damage = 25.0f;
            ev.hit_kind = static_cast<std::uint8_t>(jr::HitKind::Bullet);
            ev.force[0] = -1600.0f;
            CHECK(world.spawn_ragdoll_for_test(ev.entity_index, nullptr, guard.desc, s.data(), ev, 1.0, jr::RagdollMode::Dead));
        }
        double now = 1.0;
        for (int f = 0; f < 180; ++f) { world.step(1.0f / 60.0f, 1.0f); now += 1.0 / 60.0; }
        for (int k = 0; k < 6; ++k) {
            const std::vector<float> d = v072::draw(world, 880 + k, base_stand, guard.nb, now);
            CHECK(d[head_b * 12 + 11] < 20.0f); // every single one flat on the floor
            settled_poses.push_back(d);
        }
        // Measure pelvis-relative head/limb spread across the 6 guards.
        float max_pair_diff = 0.0f;
        int distinct_pairs = 0;
        for (int a = 0; a < 6; ++a) {
            for (int b = a + 1; b < 6; ++b) {
                float pair_max = 0.0f;
                for (const char* bn : {"Bip01 Head", "Bip01 L Hand", "Bip01 R Hand", "Bip01 L Calf", "Bip01 R Calf"}) {
                    const int bi = guard.bone(bn);
                    if (bi < 0) continue;
                    const float dx = (settled_poses[a][bi * 12 + 3] - settled_poses[a][pelvis_b * 12 + 3]) -
                                     (settled_poses[b][bi * 12 + 3] - settled_poses[b][pelvis_b * 12 + 3]);
                    const float dy = (settled_poses[a][bi * 12 + 7] - settled_poses[a][pelvis_b * 12 + 7]) -
                                     (settled_poses[b][bi * 12 + 7] - settled_poses[b][pelvis_b * 12 + 7]);
                    const float dz = (settled_poses[a][bi * 12 + 11] - settled_poses[a][pelvis_b * 12 + 11]) -
                                     (settled_poses[b][bi * 12 + 11] - settled_poses[b][pelvis_b * 12 + 11]);
                    pair_max = std::max(pair_max, std::sqrt(dx * dx + dy * dy + dz * dz));
                }
                max_pair_diff = std::max(max_pair_diff, pair_max);
                if (pair_max > 12.0f) ++distinct_pairs;
            }
        }
        std::printf("v0.8.6 death pose variety (6 identical standing kills): max pelvis-relative diff %.1f in, %d/15 distinct pairs (>12 in)\n",
                    max_pair_diff, distinct_pairs);
        CHECK(max_pair_diff > 24.0f);
        CHECK(distinct_pairs >= 10);
        world.shutdown();
    }
}

void test_v086() {
    test_corpse_cleanup();
    test_corpse_dragging();
    test_no_kneeling_death();
}

} // namespace v086

int main(int argc, char** argv) {
    JPH::RegisterDefaultAllocator();
    {
        char* env_game = nullptr;
        std::size_t env_len = 0;
        if (_dupenv_s(&env_game, &env_len, "VTMB_GAME_DIR") == 0 && env_game && env_game[0]) {
            g_game_dir = env_game;
        }
        std::free(env_game);
    }
    const char* filter = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--game") == 0 && i + 1 < argc) {
            g_game_dir = argv[++i];
        } else if (std::strncmp(argv[i], "--game=", 7) == 0) {
            g_game_dir = argv[i] + 7;
        } else if (!filter) {
            filter = argv[i];
        }
    }
    while (!g_game_dir.empty() && (g_game_dir.back() == '\\' || g_game_dir.back() == '/')) {
        g_game_dir.pop_back();
    }
    if (!g_game_dir.empty()) {
        g_hub_bsp = g_game_dir + "\\Unofficial_Patch\\maps\\sm_hub_1.bsp";
        v070::kGame = g_game_dir.c_str();
        v070::kHub = g_hub_bsp.c_str();
    }

    v072::g_trace = filter && std::strcmp(filter, "trace") == 0;
    if (filter && (v072::g_trace || std::strcmp(filter, "v072") == 0)) { // only the v0.7.2 limb tests
        v072::test_limbs();
        std::printf("offline_tests (v0.7.2 only): %d checks, %d failed\n", g_checks, g_failed);
        return g_failed == 0 ? 0 : 1;
    }
    if (filter && std::strcmp(filter, "v086") == 0) { // only the v0.8.6 tests
        v086::test_v086();
        std::printf("offline_tests (v0.8.6 only): %d checks, %d failed\n", g_checks, g_failed);
        return g_failed == 0 ? 0 : 1;
    }
    if (filter && std::strcmp(filter, "v085") == 0) { // only the v0.8.5 tests
        v085::test_v085();
        std::printf("offline_tests (v0.8.5 only): %d checks, %d failed\n", g_checks, g_failed);
        return g_failed == 0 ? 0 : 1;
    }
    if (filter && std::strcmp(filter, "v084") == 0) { // only the v0.8.4 tests
        v084::test_airborne_reactions();
        std::printf("offline_tests (v0.8.4 only): %d checks, %d failed\n", g_checks, g_failed);
        return g_failed == 0 ? 0 : 1;
    }
    if (filter && std::strcmp(filter, "v083") == 0) { // only the v0.8.3 tests
        v083::test_death_collapse();
        std::printf("offline_tests (v0.8.3 only): %d checks, %d failed\n", g_checks, g_failed);
        return g_failed == 0 ? 0 : 1;
    }
    if (filter && std::strcmp(filter, "v082") == 0) { // only the v0.8.2 tests
        v082::test_v082();
        std::printf("offline_tests (v0.8.2 only): %d checks, %d failed\n", g_checks, g_failed);
        return g_failed == 0 ? 0 : 1;
    }
    if (filter && std::strcmp(filter, "v081") == 0) {
        v081::test_v081();
        std::printf("offline_tests (v0.8.1 only): %d checks, %d failed\n", g_checks, g_failed);
        return g_failed == 0 ? 0 : 1;
    }
    if (filter && std::strcmp(filter, "v080") == 0) { // only the v0.8.0 tests
        v080::test_v080();
        std::printf("offline_tests (v0.8.0 only): %d checks, %d failed\n", g_checks, g_failed);
        return g_failed == 0 ? 0 : 1;
    }
    test_math_roundtrip();
    test_brush_clipping();
    test_ragdoll_build_and_drop();
    test_blend_math();
    test_knockback_getup();
    test_incremental_bone_passes();
    test_recovery_interruptions();
    test_scaled_and_flinch();
    test_player_nudge();
    test_corpse_shots();
    test_corpse_blast();
    test_impact_sounds();
    test_corpse_config();
    test_real_bsp_if_present();
    v070::test_player_nudge_every_time();
    v070::test_corpse_hits_visible();
    v070::test_static_props();
    v070::test_npc_bump_logic();
    v070::test_v070_config();
    v070::test_client_ragdoll_adopt_and_slow_walk();
    v071::test_trunk_relaxes();
    v071::test_quick_back_and_forth();
    v071::test_shots_reach_corpses();
    v072::test_limbs();
    v080::test_v080();
    v081::test_v081();
    v082::test_v082();
    v083::test_death_collapse();
    v084::test_airborne_reactions();
    v085::test_v085();
    v086::test_v086();
    std::printf("offline_tests: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
