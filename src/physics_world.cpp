#include "physics_world.h"
#include "bsp_world.h"
#include "math_util.h"

#include <Jolt/Core/Factory.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Collision/NarrowPhaseQuery.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/PhysicsMaterialSimple.h>
#include <Jolt/Physics/Constraints/SwingTwistConstraint.h>
#include <Jolt/RegisterTypes.h>
#include <Jolt/Skeleton/SkeletonPose.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>

namespace jr {

// How far (inches) a body that gets up may rise above the higher one of the lying and the animated pelvis.
static constexpr float kMaxHump = 6.0f;
// The player's kinematic cylinder only pushes limbs horizontally or gently downward (never steep downward into a
// single-sided BSP floor) and only on shallow contacts (deep overlaps become sensors and are swept smoothly by
// nudge_corpses_under_player instead of tearing elbow/wrist constraints apart or punching limbs through the floor).
static constexpr float kPushMinNormalZ = -0.22f;
static constexpr float kPushMaxDepth = 0.075f;
namespace {

namespace Layers {
    static constexpr JPH::ObjectLayer NON_MOVING = 0;
    static constexpr JPH::ObjectLayer MOVING = 1;
    static constexpr JPH::ObjectLayer PLAYER = 2; // the player's kinematic body: touches ragdolls (and test boxes) only
    static constexpr JPH::ObjectLayer NUM_LAYERS = 3;
}

namespace BroadPhaseLayers {
    static constexpr JPH::BroadPhaseLayer NON_MOVING(0);
    static constexpr JPH::BroadPhaseLayer MOVING(1);
    static constexpr JPH::uint NUM_LAYERS = 2;
}

// User data of the player's body (never a valid entity index); ragdoll parts carry their entity index.
static constexpr JPH::uint64 kPlayerUserData = 0xFFFFFFFF00000001ull;

class BPLayerInterfaceImpl final : public JPH::BroadPhaseLayerInterface {
public:
    BPLayerInterfaceImpl() {
        mObjectToBroadPhase[Layers::NON_MOVING] = BroadPhaseLayers::NON_MOVING;
        mObjectToBroadPhase[Layers::MOVING]     = BroadPhaseLayers::MOVING;
        mObjectToBroadPhase[Layers::PLAYER]     = BroadPhaseLayers::MOVING;
    }
    JPH::uint GetNumBroadPhaseLayers() const override { return BroadPhaseLayers::NUM_LAYERS; }
    JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer inLayer) const override {
        return mObjectToBroadPhase[inLayer];
    }
private:
    JPH::BroadPhaseLayer mObjectToBroadPhase[Layers::NUM_LAYERS];
};

class ObjectVsBroadPhaseLayerFilterImpl final : public JPH::ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer inLayer1, JPH::BroadPhaseLayer inLayer2) const override {
        switch (inLayer1) {
        case Layers::NON_MOVING: return inLayer2 == BroadPhaseLayers::MOVING;
        case Layers::MOVING:     return true;
        case Layers::PLAYER:     return inLayer2 == BroadPhaseLayers::MOVING;
        default:                 return false;
        }
    }
};

class ObjectLayerPairFilterImpl final : public JPH::ObjectLayerPairFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer inObject1, JPH::ObjectLayer inObject2) const override {
        switch (inObject1) {
        case Layers::NON_MOVING: return inObject2 == Layers::MOVING;
        case Layers::MOVING:     return true;
        case Layers::PLAYER:     return inObject2 == Layers::MOVING;
        default:                 return false;
        }
    }
};

// Ray queries: the world, doors / props and ragdolls; never the player's own body.
class RayLayerFilter final : public JPH::ObjectLayerFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer inLayer) const override { return inLayer != Layers::PLAYER; }
};

static bool jolt_globals_inited = false;
void ensure_jolt_globals() {
    if (jolt_globals_inited) return;
    JPH::RegisterDefaultAllocator();
    JPH::Factory::sInstance = new JPH::Factory();
    JPH::RegisterTypes();
    jolt_globals_inited = true;
}

void append_box_wireframe(
    const JPH::RVec3& pos, const JPH::Quat& rot, const JPH::Vec3& he,
    std::uint32_t color, std::vector<DebugLine>& out)
{
    static const int signs[8][3] = {
        {-1,-1,-1}, {1,-1,-1}, {1,1,-1}, {-1,1,-1},
        {-1,-1, 1}, {1,-1, 1}, {1,1, 1}, {-1,1, 1}
    };
    static const int edges[12][2] = {
        {0,1},{1,2},{2,3},{3,0},
        {4,5},{5,6},{6,7},{7,4},
        {0,4},{1,5},{2,6},{3,7}
    };
    float pts[8][3];
    for (int i = 0; i < 8; ++i) {
        JPH::Vec3 local(signs[i][0] * he.GetX(), signs[i][1] * he.GetY(), signs[i][2] * he.GetZ());
        JPH::RVec3 w = pos + JPH::RVec3(rot * local);
        jolt_pos_to_source(w, pts[i]);
    }
    for (int e = 0; e < 12; ++e) {
        const float* a = pts[edges[e][0]];
        const float* b = pts[edges[e][1]];
        out.push_back({a[0], a[1], a[2], b[0], b[1], b[2], color});
    }
}

// v0.7.1: the material of world triangles bullets pass (grates).
const JPH::PhysicsMaterial* shot_through_material() {
    static JPH::RefConst<JPH::PhysicsMaterial> m = new JPH::PhysicsMaterialSimple("shot_through", JPH::Color::sGrey);
    return m.GetPtr();
}

// v0.7.1: user data of the kinematic door / prop boxes (never an entity index, never the player's).
constexpr JPH::uint64 kPropUserDataTag = 0xFFFFFFFE00000000ull;

int entity_of(const JPH::Body& b) {
    const JPH::uint64 u = b.GetUserData();
    return (u > 1 && u < 8192) ? static_cast<int>(u) : -1;
}

} // namespace

// ---- Contact listener (v0.6.0) ----
// Runs inside PhysicsSystem::Update: it only reads bodies and the flags prepared before the step, and only records. Nothing
// here calls BLSE or the engine, and nothing changes a ragdoll: the recorded impacts are processed after the step.
class PhysicsWorld::ContactRelay final : public JPH::ContactListener {
public:
    explicit ContactRelay(PhysicsWorld& w) : w_(w) {}

    JPH::ValidateResult OnContactValidate(const JPH::Body& b1, const JPH::Body& b2, JPH::RVec3Arg,
                                          const JPH::CollideShapeResult&) override {
        const bool p1 = b1.GetID() == w_.player_body_, p2 = b2.GetID() == w_.player_body_;
        if (!p1 && !p2) return JPH::ValidateResult::AcceptAllContactsForThisBodyPair;
        return player_may_touch(p1 ? b2 : b1) ? JPH::ValidateResult::AcceptAllContactsForThisBodyPair
                                              : JPH::ValidateResult::RejectAllContactsForThisBodyPair;
    }

    void OnContactAdded(const JPH::Body& b1, const JPH::Body& b2, const JPH::ContactManifold& m,
                        JPH::ContactSettings& s) override {
        const bool p1 = b1.GetID() == w_.player_body_, p2 = b2.GetID() == w_.player_body_;
        if (p1 || p2) {
            moderate_player(b1, b2, m, s, p1);
            return;
        }
        record_impact(b1, b2, m);
    }

    void OnContactPersisted(const JPH::Body& b1, const JPH::Body& b2, const JPH::ContactManifold& m,
                            JPH::ContactSettings& s) override {
        const bool p1 = b1.GetID() == w_.player_body_, p2 = b2.GetID() == w_.player_body_;
        if (p1 || p2) moderate_player(b1, b2, m, s, p1);
    }

private:
    std::uint8_t flags_of(int idx) const {
        return (idx >= 0 && idx < static_cast<int>(w_.contact_flags_.size())) ? w_.contact_flags_[static_cast<std::size_t>(idx)] : 0;
    }

    bool player_may_touch(const JPH::Body& other) const {
        if (!other.IsDynamic()) return false;
        const int idx = entity_of(other);
        if (idx < 0) return other.GetUserData() == 0; // a jolt_drop test box
        if ((flags_of(idx) & kFlagPlayer) == 0) return false;
        // v0.8.0: the hands. A 1.4 kg hand caught by the player's (kinematic, unstoppable) body was torn off its wrist and
        // dragged the elbow apart: the player moves the forearm, the hand follows on its wrist.
        const JPH::uint32 sub = other.GetCollisionGroup().GetSubGroupID();
        return !(sub < 32 && static_cast<std::size_t>(idx) < w_.contact_hand_mask_.size() &&
                 ((w_.contact_hand_mask_[static_cast<std::size_t>(idx)] >> sub) & 1u) != 0);
    }

    // v0.8.1: the player's body never pushes a ragdoll through the contact itself. A kinematic body has unlimited mass: it
    // moved a chest as easily as a hand. The contact only records that the player is in the body; what moves is decided
    // part by part, with limited force, in nudge_corpses_under_player. (jolt_drop test boxes are still pushed, sideways or
    // up only and never from deep inside, so a kinematic pusher cannot squeeze them into the floor.)
    void moderate_player(const JPH::Body& b1, const JPH::Body& b2, const JPH::ContactManifold& m, JPH::ContactSettings& s, bool player_is_1) {
        const JPH::Body& other = player_is_1 ? b2 : b1;
        if (!player_may_touch(other)) { s.mIsSensor = true; return; }
        const int idx = entity_of(other);
        const std::uint8_t f = flags_of(idx);
        bool budget = idx < 0 || (f & kFlagPushNow) != 0;
        if (!budget && (f & kFlagLimbsOnly) && idx < static_cast<int>(w_.contact_limb_kg_.size())) {
            const float inv = other.GetMotionProperties()->GetInverseMass();
            budget = inv > 0.0f && 1.0f / inv <= w_.contact_limb_kg_[static_cast<std::size_t>(idx)];
        }
        const JPH::Vec3 push = player_is_1 ? m.mWorldSpaceNormal : -m.mWorldSpaceNormal; // on the other body
        const bool pushes = idx < 0 && budget && push.GetZ() >= kPushMinNormalZ && m.mPenetrationDepth <= kPushMaxDepth;
        if (pushes) {
            s.mCombinedFriction = 0.35f;
            s.mCombinedRestitution = 0.0f;
        } else {
            s.mIsSensor = true;
        }
        if (idx < 0) return;
        std::lock_guard<std::mutex> lock(w_.contact_mutex_);
        if (w_.player_overlap_.size() < 64) w_.player_overlap_.push_back(idx);
    }

    // A ragdoll part hits the static world or a door / prop: how fast it comes in along the contact normal.
    void record_impact(const JPH::Body& b1, const JPH::Body& b2, const JPH::ContactManifold& m) {
        if (!w_.tuning_.impact.enabled) return;
        const int i1 = entity_of(b1), i2 = entity_of(b2);
        const bool r1 = b1.IsDynamic() && i1 >= 0 && (flags_of(i1) & kFlagSound);
        const bool r2 = b2.IsDynamic() && i2 >= 0 && (flags_of(i2) & kFlagSound);
        if (r1 == r2) return; // nothing of ours, or two ragdolls / two limbs
        const JPH::Body& other = r1 ? b2 : b1;
        const bool solid = other.IsStatic() || (other.IsKinematic() && other.GetObjectLayer() == Layers::NON_MOVING);
        if (!solid || m.mRelativeContactPointsOn1.empty()) return;
        const JPH::RVec3 p = m.GetWorldSpaceContactPointOn1(0);
        const JPH::Vec3 v1 = b1.IsStatic() ? JPH::Vec3::sZero() : b1.GetPointVelocity(p);
        const JPH::Vec3 v2 = b2.IsStatic() ? JPH::Vec3::sZero() : b2.GetPointVelocity(p);
        const float approach = -(v2 - v1).Dot(m.mWorldSpaceNormal); // normal: the way body 2 leaves body 1
        if (!std::isfinite(approach) || approach < 0.5f * w_.tuning_.impact.min_speed) return;
        std::lock_guard<std::mutex> lock(w_.contact_mutex_);
        if (w_.raw_impacts_.size() >= 256) return;
        RawImpact ri;
        ri.entity_index = r1 ? i1 : i2;
        ri.pos = p;
        ri.speed = approach;
        w_.raw_impacts_.push_back(ri);
    }

    PhysicsWorld& w_;
};

PhysicsWorld::PhysicsWorld() = default;
PhysicsWorld::~PhysicsWorld() { shutdown(); }

bool PhysicsWorld::init(std::string& err) {
    if (initialized_) return true;
    try {
        ensure_jolt_globals();
        temp_alloc_ = std::make_unique<JPH::TempAllocatorImpl>(6 * 1024 * 1024);
        job_system_ = std::make_unique<JPH::JobSystemSingleThreaded>(JPH::cMaxPhysicsJobs);
        bp_layer_iface_ = std::make_unique<BPLayerInterfaceImpl>();
        obj_vs_bp_filter_ = std::make_unique<ObjectVsBroadPhaseLayerFilterImpl>();
        obj_vs_obj_filter_ = std::make_unique<ObjectLayerPairFilterImpl>();
        physics_ = std::make_unique<JPH::PhysicsSystem>();

        constexpr JPH::uint cMaxBodies = 1024;
        constexpr JPH::uint cNumBodyMutexes = 0;
        constexpr JPH::uint cMaxBodyPairs = 2048;
        constexpr JPH::uint cMaxContactConstraints = 2048;
        physics_->Init(cMaxBodies, cNumBodyMutexes, cMaxBodyPairs, cMaxContactConstraints,
                       *bp_layer_iface_, *obj_vs_bp_filter_, *obj_vs_obj_filter_);
        // VTMB is Z-up; standard gravity in meters/s^2.
        physics_->SetGravity(JPH::Vec3(0.0f, 0.0f, -9.81f * tuning_.gravity_scale));

        JPH::PhysicsSettings ps = physics_->GetPhysicsSettings();
        ps.mAllowSleeping = true;
        ps.mTimeBeforeSleep = tuning_.sleep_time;
        ps.mPointVelocitySleepThreshold = tuning_.sleep_velocity;
        physics_->SetPhysicsSettings(ps);

        contact_flags_.assign(static_cast<std::size_t>(kMaxEntities), 0);
        contact_relay_ = std::make_unique<ContactRelay>(*this);
        physics_->SetContactListener(contact_relay_.get());

        initialized_ = true;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    } catch (...) {
        err = "unknown exception initializing Jolt";
        return false;
    }
}

void PhysicsWorld::shutdown() {
    if (!initialized_) return;
    unload_world();
    if (physics_) physics_->SetContactListener(nullptr);
    physics_.reset();
    contact_relay_.reset();
    obj_vs_obj_filter_.reset();
    obj_vs_bp_filter_.reset();
    bp_layer_iface_.reset();
    job_system_.reset();
    temp_alloc_.reset();
    initialized_ = false;
}

bool PhysicsWorld::load_world_from_triangles(const JPH::TriangleList& tris) {
    if (!initialized_ || tris.empty()) return false;
    unload_world();

    // v0.7.1: grate triangles carry their own material, so a corpse shot can pass them (see cast_corpse_ray).
    bool any_grate = false;
    for (const auto& t : tris) {
        if (t.mMaterialIndex == kMaterialShotThrough) { any_grate = true; break; }
    }
    JPH::PhysicsMaterialList materials;
    if (any_grate) {
        materials.push_back(JPH::PhysicsMaterial::sDefault);
        materials.push_back(shot_through_material());
    }
    JPH::MeshShapeSettings mesh_settings(tris, std::move(materials));
    auto shape_res = mesh_settings.Create();
    if (shape_res.HasError()) return false;

    JPH::BodyCreationSettings bcs(shape_res.Get(), JPH::RVec3::sZero(), JPH::Quat::sIdentity(),
                                  JPH::EMotionType::Static, Layers::NON_MOVING);
    bcs.mFriction = 0.7f;
    bcs.mRestitution = 0.05f;

    JPH::BodyInterface& bi = physics_->GetBodyInterface();
    world_body_id_ = bi.CreateAndAddBody(bcs, JPH::EActivation::DontActivate);
    if (world_body_id_.IsInvalid()) return false;

    world_tri_count_ = tris.size();
    debug_world_tris_ = tris;
    physics_->OptimizeBroadPhase();
    return true;
}

bool PhysicsWorld::load_world_for_map(const std::string& map_name, std::string& summary) {
    if (!initialized_) { summary = "physics not initialized"; return false; }
    JPH::TriangleList tris;
    std::string file_summary;
    bool got_tris = false;
    MapCollisionInfo info; // kept once the world body exists (load_world_from_triangles unloads the old map first)

    // Prefer parsing maps/<map_name>.bsp directly so we get the solid world brushes, displacements, static props and
    // static brush entities in both Single Process and Process Split modes.
    std::string bsp_path;
    if (!map_name.empty() && resolve_map_bsp_path(map_name.c_str(), bsp_path)) {
        MapCollisionOptions opt;
        opt.include_displacements = tuning_.include_displacements;
        opt.include_static_props = tuning_.include_static_props;
        opt.include_brush_entities = tuning_.include_brush_entities;
        // Models through the game's own file system first (mod folders, packs), else straight from the disk.
        std::unique_ptr<DiskGameFiles> disk;
        if (opt.include_static_props) {
            std::string base;
            std::vector<std::string> dirs;
            if (DiskGameFiles::running_game(base, dirs)) disk = std::make_unique<DiskGameFiles>(base, dirs);
            opt.read_file = [this, &disk](const std::string& path, std::vector<std::uint8_t>& out) {
                if (file_reader_ && file_reader_(path, out)) return true;
                return disk && disk->read(path, out);
            };
        }
        got_tris = extract_map_collision_from_bsp_file(bsp_path.c_str(), opt, tris, info, file_summary);
        if (!got_tris) info = MapCollisionInfo{};
    } else if (!map_name.empty()) {
        file_summary = std::string("maps/") + map_name + ".bsp not found on disk";
    }
    if (got_tris) {
        summary = file_summary;
    } else {
        tris.clear();
        std::string engine_map;
        std::string engine_summary;
        if (extract_world_triangles_from_engine(tris, engine_map, engine_summary)) {
            summary = engine_summary;
            got_tris = true;
        } else {
            summary = file_summary.empty() ? engine_summary : (file_summary + "; fallback: " + engine_summary);
            return false;
        }
    }
    if (!load_world_from_triangles(tris)) {
        summary += " (MeshShape creation failed)";
        return false;
    }
    map_info_ = std::move(info);
    loaded_map_ = map_name;
    return true;
}

void PhysicsWorld::unload_world() {
    if (!initialized_) return;
    clear_dynamic();
    templates_.clear();
    pose_history_.clear();
    bone_parents_.clear();
    skeleton_hdr_.clear(); // the next map loads its models anew
    pending_kills_.clear();
    pending_knockbacks_.clear();
    react_rigs_.clear(); // the next map loads its models anew
    live_.clear();
    if (!world_body_id_.IsInvalid()) {
        JPH::BodyInterface& bi = physics_->GetBodyInterface();
        bi.RemoveBody(world_body_id_);
        bi.DestroyBody(world_body_id_);
        world_body_id_ = JPH::BodyID();
    }
    world_tri_count_ = 0;
    loaded_map_.clear();
    debug_world_tris_.clear();
    map_info_ = MapCollisionInfo{};
    accumulator_ = 0.0f;
}

void PhysicsWorld::clear_kinematic_props() {
    if (!initialized_ || kinematic_props_.empty()) return;
    JPH::BodyInterface& bi = physics_->GetBodyInterface();
    for (const auto& kv : kinematic_props_) {
        if (!kv.second.body_id.IsInvalid()) {
            bi.RemoveBody(kv.second.body_id);
            bi.DestroyBody(kv.second.body_id);
        }
    }
    kinematic_props_.clear();
}

void PhysicsWorld::clear_dynamic() {
    if (!initialized_) return;
    stop_drag_corpse();
    for (auto& r : ragdolls_) detach(r);
    ragdolls_.clear();
    skeleton_links_.clear();
    recent_kills_.clear();
    skeleton_notes_.clear();
    pending_kills_.clear();
    pending_knockbacks_.clear();
    live_.clear();
    clear_kinematic_props();
    remove_player_body();
    {
        std::lock_guard<std::mutex> lock(contact_mutex_);
        raw_impacts_.clear();
        player_touched_.clear();
        player_overlap_.clear();
    }
    impact_sounds_.clear();

    JPH::BodyInterface& bi = physics_->GetBodyInterface();
    for (JPH::BodyID id : test_bodies_) {
        if (!id.IsInvalid()) {
            bi.RemoveBody(id);
            bi.DestroyBody(id);
        }
    }
    test_bodies_.clear();
}

void PhysicsWorld::apply_tuning(const PhysicsTuning& tuning) {
    tuning_ = tuning;
    tuning_.gravity_scale = std::clamp(tuning_.gravity_scale, 0.1f, 4.0f);
    tuning_.sleep_time = std::clamp(tuning_.sleep_time, 0.1f, 5.0f);
    tuning_.sleep_velocity = std::clamp(tuning_.sleep_velocity, 0.01f, 0.5f);
    tuning_.impulse_scale = std::clamp(tuning_.impulse_scale, 0.0f, 10.0f);
    tuning_.limb_share = std::clamp(tuning_.limb_share, 0.0f, 1.0f);
    tuning_.upward_lift = std::clamp(tuning_.upward_lift, 0.0f, 0.8f);
    tuning_.max_initial_speed = std::clamp(tuning_.max_initial_speed, 2.0f, 40.0f);
    tuning_.bounds_padding = std::clamp(tuning_.bounds_padding, 0.0f, 128.0f);
    tuning_.prop_sync_radius = std::clamp(tuning_.prop_sync_radius, 64.0f, 2048.0f);
    tuning_.knockback_impulse_mult = std::clamp(tuning_.knockback_impulse_mult, 0.2f, 5.0f);
    tuning_.knockback_follow = std::clamp(tuning_.knockback_follow, 0.0f, 1.0f);
    tuning_.knockback_min_time = std::clamp(tuning_.knockback_min_time, 0.1f, 2.0f);
    tuning_.knockback_max_time = std::clamp(tuning_.knockback_max_time, 0.5f, 20.0f);
    tuning_.knockback_blend_time = std::clamp(tuning_.knockback_blend_time, 0.1f, 2.0f);
    tuning_.getup_start = std::clamp(tuning_.getup_start, 0.10f, 0.80f);
    tuning_.getup_latest = std::clamp(tuning_.getup_latest, tuning_.getup_start, 0.90f);
    tuning_.getup_blend = std::clamp(tuning_.getup_blend, 0.10f, 0.60f);
    tuning_.getup_muscle = std::clamp(tuning_.getup_muscle, 0.0f, 1.0f);
    tuning_.flinch_strength = std::isfinite(tuning_.flinch_strength) ? std::clamp(tuning_.flinch_strength, 0.0f, 2.5f) : 1.0f;
    tuning_.stumble_blend_in = std::isfinite(tuning_.stumble_blend_in) ? std::clamp(tuning_.stumble_blend_in, 0.05f, 0.8f) : 0.24f;
    tuning_.stumble_blend_out = std::isfinite(tuning_.stumble_blend_out) ? std::clamp(tuning_.stumble_blend_out, 0.05f, 1.5f) : 0.55f;
    {
        HitRigTuning& h = tuning_.hit_rig;
        const HitRigTuning d;
        auto cl = [](float v, float lo, float hi, float fb) { return std::isfinite(v) ? std::clamp(v, lo, hi) : fb; };
        h.impulse = cl(h.impulse, 0.0f, 120.0f, d.impulse);
        h.window = cl(h.window, 0.01f, 0.20f, d.window);
        h.tone = cl(h.tone, 0.25f, 4.0f, d.tone);
        h.loosen = cl(h.loosen, 0.0f, 0.95f, d.loosen);
        h.hold = cl(h.hold, 0.0f, 1.0f, d.hold);
        h.recover = cl(h.recover, 0.05f, 3.0f, d.recover);
        h.spine_brace = cl(h.spine_brace, 0.0f, 1.0f, d.spine_brace);
    }
    live_.tuning.physical_hits = tuning_.physical_hits;
    live_.tuning.rig = tuning_.hit_rig;
    live_.tuning.strength = tuning_.flinch_strength;
    live_.tuning.replace_game_flinch = tuning_.replace_game_flinch && tuning_.powered_flinches;
    live_.tuning.smooth_stumbles = tuning_.smooth_stumbles;
    live_.tuning.blend_in = tuning_.stumble_blend_in;
    live_.tuning.blend_out = tuning_.stumble_blend_out;
    tuning_.death_collapse_time = std::isfinite(tuning_.death_collapse_time) ? std::clamp(tuning_.death_collapse_time, 0.10f, 1.50f) : 0.45f;
    tuning_.death_collapse_strength = std::isfinite(tuning_.death_collapse_strength) ? std::clamp(tuning_.death_collapse_strength, 0.0f, 2.0f) : 1.0f;
    tuning_.airborne_strength = std::isfinite(tuning_.airborne_strength) ? std::clamp(tuning_.airborne_strength, 0.0f, 2.0f) : 1.0f;
    tuning_.ragdoll.trunk_relax = std::isfinite(tuning_.ragdoll.trunk_relax) ? std::clamp(tuning_.ragdoll.trunk_relax, 0.0f, 3.0f) : 1.0f;
    tuning_.ragdoll.hand_relax = std::isfinite(tuning_.ragdoll.hand_relax) ? std::clamp(tuning_.ragdoll.hand_relax, 0.0f, 2.0f) : 1.0f;
    tuning_.skeleton_link_radius = std::isfinite(tuning_.skeleton_link_radius) ? std::clamp(tuning_.skeleton_link_radius, 8.0f, 512.0f) : 96.0f;
    tuning_.skeleton_link_window = std::isfinite(tuning_.skeleton_link_window) ? std::clamp(tuning_.skeleton_link_window, 0.5f, 30.0f) : 8.0f;
    tuning_.skeleton_wait = std::isfinite(tuning_.skeleton_wait) ? std::clamp(tuning_.skeleton_wait, 0.0f, 2.0f) : 0.25f;
    skeleton_hdr_.clear(); // the model list may have changed
    if (!tuning_.skeleton_ragdolls) skeleton_links_.clear();
    // NaN-safe clamp (std::clamp keeps NaN).
    auto clampf = [](float v, float lo, float hi, float fallback) { return std::isfinite(v) ? std::clamp(v, lo, hi) : fallback; };
    CorpseTuning& c = tuning_.corpse;
    const CorpseTuning cd;
    c.player_nudge_max_speed = clampf(c.player_nudge_max_speed, 0.5f, 8.0f, cd.player_nudge_max_speed);
    c.player_radius = clampf(c.player_radius, 6.0f, 24.0f, cd.player_radius);
    c.player_lift = clampf(c.player_lift, 0.0f, 12.0f, cd.player_lift);
    c.player_push_distance = clampf(c.player_push_distance, 4.0f, 400.0f, cd.player_push_distance);
    c.weight = clampf(c.weight, 0.25f, 4.0f, cd.weight);
    c.shudder = clampf(c.shudder, 0.0f, 2.0f, cd.shudder);
    c.min_kick = clampf(c.min_kick, 0.0f, 8.0f, cd.min_kick);
    c.max_kick = clampf(c.max_kick, std::max(0.5f, c.min_kick), 20.0f, std::max(cd.max_kick, c.min_kick));
    c.shot_radius = clampf(c.shot_radius, 0.0f, 12.0f, cd.shot_radius);
    c.melee_cone = clampf(c.melee_cone, 5.0f, 80.0f, cd.melee_cone);
    c.bullet_impulse = clampf(c.bullet_impulse, 0.0f, 100.0f, cd.bullet_impulse);
    c.shotgun_impulse = clampf(c.shotgun_impulse, 0.0f, 400.0f, cd.shotgun_impulse);
    c.melee_impulse = clampf(c.melee_impulse, 0.0f, 400.0f, cd.melee_impulse);
    c.melee_range = clampf(c.melee_range, 24.0f, 200.0f, cd.melee_range);
    c.blast_impulse = clampf(c.blast_impulse, 0.0f, 2000.0f, cd.blast_impulse);
    c.blast_radius = clampf(c.blast_radius, 32.0f, 1024.0f, cd.blast_radius);
    c.max_speed = clampf(c.max_speed, 1.0f, 30.0f, cd.max_speed);
    c.drag_reach = clampf(c.drag_reach, 32.0f, 200.0f, cd.drag_reach);
    c.drag_hold_time = clampf(c.drag_hold_time, 0.05f, 1.5f, cd.drag_hold_time);
    c.drag_strength = clampf(c.drag_strength, 0.25f, 3.0f, cd.drag_strength);
    c.drag_max_speed = clampf(c.drag_max_speed, 1.0f, 10.0f, cd.drag_max_speed);
    c.drag_break_distance = clampf(c.drag_break_distance, 48.0f, 300.0f, cd.drag_break_distance);
    if (!c.drag_corpses) stop_drag_corpse();
    ImpactSoundTuning& s = tuning_.impact;
    const ImpactSoundTuning sd;
    s.min_speed = clampf(s.min_speed, 0.2f, 20.0f, sd.min_speed);
    s.hard_speed = clampf(s.hard_speed, s.min_speed, 40.0f, std::max(sd.hard_speed, s.min_speed));
    s.volume = clampf(s.volume, 0.0f, 1.0f, sd.volume);
    s.cooldown = clampf(s.cooldown, 0.0f, 5.0f, sd.cooldown);
    s.global_cooldown = clampf(s.global_cooldown, 0.0f, 2.0f, sd.global_cooldown);
    s.max_per_frame = std::clamp(s.max_per_frame, 0, 8);
    if (!tuning_.sync_doors_and_props) {
        clear_kinematic_props();
    }
    if (!c.player_nudge) remove_player_body();
    player_half_height_ = 0.0f; // rebuild the player's shape with the new radius / lift

    // Clear cached templates so new ragdolls pick up updated joint/damping/friction settings.
    // Active ragdolls hold shared_ptr ownership so they remain completely safe.
    templates_.clear();

    if (initialized_ && physics_) {
        physics_->SetGravity(JPH::Vec3(0.0f, 0.0f, -9.81f * tuning_.gravity_scale));
        JPH::PhysicsSettings ps = physics_->GetPhysicsSettings();
        ps.mAllowSleeping = true;
        ps.mTimeBeforeSleep = tuning_.sleep_time;
        ps.mPointVelocitySleepThreshold = tuning_.sleep_velocity;
        physics_->SetPhysicsSettings(ps);
    }
}

void PhysicsWorld::sync_kinematic_props(const std::vector<KinematicPropDesc>& props, float dt_seconds) {
    if (!initialized_) return;
    if (props.empty()) {
        clear_kinematic_props();
        return;
    }

    JPH::BodyInterface& bi = physics_->GetBodyInterface();
    std::unordered_set<std::int32_t> seen;
    seen.reserve(props.size());

    constexpr std::size_t kMaxKinematicProps = 64;
    const float move_dt = (std::isfinite(dt_seconds) && dt_seconds > 1e-4f) ? std::min(dt_seconds, 0.05f) : (1.0f / 60.0f);

    for (const auto& p : props) {
        if (seen.size() >= kMaxKinematicProps) break;
        const float hx = std::max(0.03f, 0.5f * (p.maxs[0] - p.mins[0]) * kSourceToJolt);
        const float hy = std::max(0.03f, 0.5f * (p.maxs[1] - p.mins[1]) * kSourceToJolt);
        const float hz = std::max(0.03f, 0.5f * (p.maxs[2] - p.mins[2]) * kSourceToJolt);
        const JPH::Vec3 local_center(
            0.5f * (p.mins[0] + p.maxs[0]) * kSourceToJolt,
            0.5f * (p.mins[1] + p.maxs[1]) * kSourceToJolt,
            0.5f * (p.mins[2] + p.maxs[2]) * kSourceToJolt);
        const JPH::Quat rot = source_angles_to_jolt_quat(p.angles);
        const JPH::RVec3 pos = JPH::RVec3(source_pos_to_jolt(p.origin)) + JPH::RVec3(rot * local_center);

        seen.insert(p.entity_index);
        auto it = kinematic_props_.find(p.entity_index);
        if (it != kinematic_props_.end()) {
            const float diff =
                std::fabs(it->second.half_extents[0] - hx) +
                std::fabs(it->second.half_extents[1] - hy) +
                std::fabs(it->second.half_extents[2] - hz);
            if (diff < 0.02f) {
                bi.MoveKinematic(it->second.body_id, pos, rot, move_dt);
                it->second.is_door = p.is_door;
                continue;
            }
            bi.RemoveBody(it->second.body_id);
            bi.DestroyBody(it->second.body_id);
            kinematic_props_.erase(it);
        }

        JPH::RefConst<JPH::Shape> box = new JPH::BoxShape(JPH::Vec3(hx, hy, hz), 0.01f);
        JPH::BodyCreationSettings bcs(box, pos, rot, JPH::EMotionType::Kinematic, Layers::NON_MOVING);
        bcs.mUserData = kPropUserDataTag | static_cast<JPH::uint64>(static_cast<std::uint32_t>(p.entity_index));
        bcs.mFriction = 0.65f;
        bcs.mRestitution = 0.05f;
        const JPH::BodyID bid = bi.CreateAndAddBody(bcs, JPH::EActivation::Activate);
        if (!bid.IsInvalid()) {
            kinematic_props_.emplace(p.entity_index, KinematicPropBody{bid, {hx, hy, hz}, p.is_door});
        }
    }

    // Remove props that moved out of range or disappeared.
    for (auto it = kinematic_props_.begin(); it != kinematic_props_.end(); ) {
        if (!seen.count(it->first)) {
            if (!it->second.body_id.IsInvalid()) {
                bi.RemoveBody(it->second.body_id);
                bi.DestroyBody(it->second.body_id);
            }
            it = kinematic_props_.erase(it);
        } else {
            ++it;
        }
    }
}

void PhysicsWorld::sync_client_props(float dt_seconds) {
    if (!initialized_ || !tuning_.sync_doors_and_props) {
        clear_kinematic_props();
        return;
    }
    if (ragdolls_.empty() && test_bodies_.empty()) {
        clear_kinematic_props();
        return;
    }

    float focus[64][3];
    int focus_count = 0;
    std::unordered_set<std::int32_t> exclude;
    exclude.reserve(ragdolls_.size() + skeleton_links_.size());
    for (const auto& l : skeleton_links_) exclude.insert(l.index);
    for (const auto& r : ragdolls_) {
        exclude.insert(r.entity_index);
        if (r.bounds_valid && focus_count < 64) {
            focus[focus_count][0] = 0.5f * (r.world_mins[0] + r.world_maxs[0]);
            focus[focus_count][1] = 0.5f * (r.world_mins[1] + r.world_maxs[1]);
            focus[focus_count][2] = 0.5f * (r.world_mins[2] + r.world_maxs[2]);
            ++focus_count;
        }
    }
    const JPH::BodyInterface& bi = physics_->GetBodyInterface();
    for (JPH::BodyID bid : test_bodies_) {
        if (focus_count >= 64) break;
        jolt_pos_to_source(bi.GetPosition(bid), focus[focus_count]);
        ++focus_count;
    }
    if (focus_count == 0) {
        clear_kinematic_props();
        return;
    }

    scan_nearby_solid_props(focus, focus_count, tuning_.prop_sync_radius, exclude, prop_scan_scratch_, &map_info_.brush_boxes);
    sync_kinematic_props(prop_scan_scratch_, dt_seconds);
}

// The studio bone at the upper end of the trunk (the head, else the last spine part), -1 if there is none.
static int trunk_top_bone(const RagdollTemplate& tmpl) {
    int top = -1;
    for (const auto& pd : tmpl.parts) {
        if (pd.kind == LimbKind::Head) return pd.studio_bone;
        if (pd.kind == LimbKind::Spine) top = pd.studio_bone;
    }
    return top;
}

// The part whose orientation stands for the trunk (first spine part, else the root).
static int torso_part(const RagdollTemplate& tmpl) {
    for (std::size_t pi = 0; pi < tmpl.parts.size(); ++pi) {
        if (tmpl.parts[pi].kind == LimbKind::Spine) return static_cast<int>(pi);
    }
    return 0;
}

void PhysicsWorld::step(float dt_seconds, float time_scale) {
    if (!initialized_) return;
    if (!std::isfinite(dt_seconds) || dt_seconds <= 0.0f) return;
    if (!std::isfinite(time_scale) || time_scale <= 0.0f) return;

    // Game time since the last frame (capped: a loading hitch must not skip a whole blend).
    const float game_dt = std::min(dt_seconds * time_scale, 0.1f);
    expire_unseen(game_dt);

    sounds_this_frame_ = 0;
    if (ragdolls_.empty() && test_bodies_.empty()) {
        accumulator_ = 0.0f;
        // Nothing to push: wait where the player is (no velocity), or remove the body if player_target_ went invalid.
        if (!player_body_.IsInvalid()) drive_player(1, 1, 0.0f);
        return;
    }

    accumulator_ += std::min(game_dt, 0.05f);
    constexpr float kFixedDt = 1.0f / 60.0f;
    const int substeps_due = std::min(3, static_cast<int>(accumulator_ / kFixedDt));
    if (!player_body_.IsInvalid()) player_from_ = physics_->GetBodyInterface().GetPosition(player_body_);
    int substeps = 0;
    while (substeps < substeps_due) {
        refresh_contact_flags();
        store_previous_transforms();
        for (auto& r : ragdolls_) {
            if (r.mode == RagdollMode::Knockback) follow_knockback(r, kFixedDt);
            step_airborne_reaction(r, kFixedDt);
            wake_ragdoll(r);
            collapse_dead_ragdoll(r);
            prevent_kneeling_balance(r, kFixedDt);
            settle_post_drag(r, kFixedDt);
            relax_dead_trunk(r);
        }
        drive_player(substeps + 1, substeps_due, kFixedDt);
        nudge_corpses_under_player(kFixedDt);
        step_drag_corpse(kFixedDt);
        physics_->Update(kFixedDt, 1, temp_alloc_.get(), job_system_.get());
        if (drag_.active) {
            if (ActiveRagdoll* dr = find_ragdoll(drag_.entity_index)) {
                clamp_ragdoll_speed(*dr, std::max(tuning_.corpse.drag_max_speed, 1.5f), 10.0f);
            }
        }
        rescue_tunneled_limbs();
        accumulator_ -= kFixedDt;
        sim_time_ += kFixedDt;
        ++substeps;
        process_contacts();
    }
    if (substeps > 0 && !ragdolls_.empty()) {
        update_all_ragdoll_bounds();
    }
}

void PhysicsWorld::store_previous_transforms() {
    const JPH::BodyInterface& bi = physics_->GetBodyInterface();
    for (auto& r : ragdolls_) {
        if (!r.ragdoll || !r.in_world) continue;
        const std::size_t np = r.prev_pos.size();
        for (std::size_t pi = 0; pi < np; ++pi) {
            bi.GetPositionAndRotation(r.ragdoll->GetBodyID(static_cast<int>(pi)), r.prev_pos[pi], r.prev_rot[pi]);
        }
    }
}

// The NPC is not drawn (no bone callbacks): nobody sees the pose, so a live ragdoll that is past its time is dropped
// instead of being blended later from a place the NPC left long ago.
void PhysicsWorld::expire_unseen(float dt) {
    for (auto it = skeleton_links_.begin(); it != skeleton_links_.end(); ) {
        it->unseen += dt;
        if (it->unseen > 1.5f) it = skeleton_links_.erase(it); else ++it;
    }
    while (!recent_kills_.empty() && sim_time_ - recent_kills_.front().time > 12.0) recent_kills_.erase(recent_kills_.begin());
    for (auto it = pending_knockbacks_.begin(); it != pending_knockbacks_.end(); ) {
        it->second.age += dt;
        if (it->second.age > 0.6f) it = pending_knockbacks_.erase(it); else ++it;
    }
    live_.expire(dt);
    for (std::size_t i = 0; i < ragdolls_.size(); ) {
        ActiveRagdoll& r = ragdolls_[i];
        r.unseen += dt;
        if (r.mode == RagdollMode::Dead || r.unseen < 0.5f) { ++i; continue; }
        bool drop = true;
        if (r.mode == RagdollMode::Knockback && !r.end_requested) {
            const double now = r.last_seen + static_cast<double>(r.unseen);
            const bool down_over = r.kb_down && now - r.kb_down_time > 0.75 * static_cast<double>(r.kb_down_duration);
            const bool too_long = r.unseen > tuning_.knockback_max_time ||
                (r.mode_start_time >= 0.0 && now - r.mode_start_time > static_cast<double>(tuning_.knockback_max_time));
            drop = down_over || too_long;
        }
        if (!drop) { ++i; continue; }
        if (r.promote && r.promote_mode == RagdollMode::Dead) pending_kills_[r.entity_index] = r.promote_ev;
        remove_ragdoll_at(i);
    }
}

// While the game's NPC flies (or falls), keep the ragdoll's center of mass on the game's own path: the server entity is
// moved by the game (its own velocity and gravity 800 units/s^2, twice Jolt's 9.81 m/s^2), so a free ragdoll would land
// somewhere else, later, and would have to be dragged through the air to where the NPC gets up.
void PhysicsWorld::follow_knockback(ActiveRagdoll& r, float dt) {
    if (!r.tmpl || !r.ragdoll || r.anim_root_time < 0.0 || r.unseen > 0.25f) return;
    const float strength = tuning_.knockback_follow;
    const int np = static_cast<int>(r.tmpl->parts.size());
    if (np <= 0 || strength <= 0.0f) return;

    const double now = r.last_seen + static_cast<double>(r.unseen);
    const float elapsed = (r.mode_start_time >= 0.0) ? static_cast<float>(now - r.mode_start_time) : 0.0f;
    bool airborne = false;
    if (r.kb_kind == KnockbackKind::Flight) {
        airborne = !r.kb_down && !r.kb_grounded;
    } else if (r.kb_kind == KnockbackKind::Knockdown) {
        airborne = elapsed < (r.kb_down ? std::min(0.9f, 0.25f * r.kb_down_duration) : 0.4f);
    }

    const float elapsed_down = (r.kb_kind == KnockbackKind::Flight)
        ? (r.kb_down ? static_cast<float>(now - r.kb_down_time) : 1.0f)
        : elapsed;

    JPH::BodyInterface& bi = physics_->GetBodyInterface();
    float mass = 0.0f;
    JPH::Vec3 v_com = JPH::Vec3::sZero();
    for (int pi = 0; pi < np; ++pi) {
        const float m = r.tmpl->parts[static_cast<std::size_t>(pi)].mass_kg;
        mass += m;
        v_com += bi.GetLinearVelocity(r.ragdoll->GetBodyID(pi)) * m;
    }
    if (mass <= 0.0f) return;
    v_com = v_com / mass;

    const JPH::Vec3 pelvis = JPH::Vec3(bi.GetPosition(r.ragdoll->GetBodyID(0)));
    const float ahead = std::min(r.unseen, 0.1f);
    JPH::Vec3 dv;
    if (airborne) {
        const JPH::Vec3 target = r.anim_root_pos + r.anim_root_vel * ahead;
        JPH::Vec3 pull = (target - pelvis) * 8.0f;
        const float pull_len = pull.Length();
        if (pull_len > 5.0f) pull *= 5.0f / pull_len;
        dv = (r.anim_root_vel + pull - v_com) * 0.35f;
        const float max_dv = 90.0f * dt;
        const float len = dv.Length();
        if (len > max_dv) dv *= max_dv / len;
    } else if (elapsed_down < 0.45f) {
        // Touchdown: the game's NPC stops where it lands, so take the flight speed out of the body (it may still tumble),
        // or it would slide on for meters.
        JPH::Vec3 pull = (r.anim_root_pos - pelvis) * 5.0f;
        pull.SetZ(0.0f);
        const float pull_len = pull.Length();
        if (pull_len > 2.5f) pull *= 2.5f / pull_len;
        dv = (r.anim_root_vel + pull - v_com) * 0.20f;
        dv.SetZ(0.0f);
        const float max_dv = 35.0f * dt;
        const float len = dv.Length();
        if (len > max_dv) dv *= max_dv / len;
    } else {
        // Lying: only a slow pull, and only when the body rests clearly away from the NPC.
        JPH::Vec3 d = r.anim_root_pos - pelvis;
        d.SetZ(0.0f);
        const float dist = d.Length();
        if (dist < 0.25f) return;
        const JPH::Vec3 dir = d / dist;
        const float want = std::min(0.6f, (dist - 0.15f) * 2.0f);
        const float have = v_com.Dot(dir);
        if (have >= want) return;
        dv = dir * std::min(want - have, 14.0f * dt);
    }
    dv *= strength;
    if (!std::isfinite(dv.LengthSq())) return;
    for (int pi = 0; pi < np; ++pi) bi.AddLinearVelocity(r.ragdoll->GetBodyID(pi), dv);

    // v0.8.4: stay 100% free during the initial 0.20 s shock/launch so shockSpin and momentum whip each body uniquely,
    // then apply a light landing-orientation guide (~0.45x) so the body still tumbles organically without landing upside-down.
    const float guide = airborne ? (elapsed < 0.20f ? 0.0f : 0.45f)
                                 : std::clamp(1.0f - elapsed_down / 0.45f, 0.0f, 1.0f) * 0.85f;
    if (guide <= 0.0f) return;
    const int torso = torso_part(*r.tmpl);
    JPH::Quat dq = r.anim_torso_rot * bi.GetRotation(r.ragdoll->GetBodyID(torso)).Conjugated();
    if (dq.GetW() < 0.0f) dq = -dq;
    JPH::Vec3 axis;
    float angle = 0.0f;
    dq.Normalized().GetAxisAngle(axis, angle);
    const JPH::Vec3 want_w = axis * std::min(angle * 5.0f, 9.0f);
    if (!std::isfinite(want_w.LengthSq())) return;
    for (int pi = 0; pi < np; ++pi) {
        const LimbKind k = r.tmpl->parts[static_cast<std::size_t>(pi)].kind;
        if (k != LimbKind::Pelvis && k != LimbKind::Spine && pi != 0) continue;
        const JPH::BodyID bid = r.ragdoll->GetBodyID(pi);
        const JPH::Vec3 have_w = bi.GetAngularVelocity(bid);
        bi.SetAngularVelocity(bid, have_w + (want_w - have_w) * (0.20f * strength * guide));
    }
}

// Before the get-up, strength returns to the body: the joints are drawn towards the animation's pose and the trunk rolls
// over on the ground to the side the animation lies on. What is left for the blend is then small (a body lying the other way
// up would otherwise be turned over in mid-air by the blend).
void PhysicsWorld::wake_ragdoll(ActiveRagdoll& r) {
    if (!r.tmpl || !r.ragdoll || r.unseen > 0.25f || r.kb_down_duration <= 0.0f) return;
    if (r.mode != RagdollMode::Knockback || !r.kb_down || tuning_.getup_muscle <= 0.0f) return;
    const int total = r.tmpl->total_studio_bones;
    if (static_cast<int>(r.anim_world.size()) != total) return;

    const double now = r.last_seen + static_cast<double>(r.unseen);
    const float c = static_cast<float>(now - r.kb_down_time) / r.kb_down_duration;
    // v0.8.4: let the body hit the ground heavy and limp before get-up muscle returns.
    const float from = (r.kb_kind == KnockbackKind::Flight) ? 0.18f : 0.28f;
    const float k = std::clamp((c - from) / 0.15f, 0.0f, 1.0f) * tuning_.getup_muscle;
    if (k <= 0.0f) return;

    const int np = static_cast<int>(r.tmpl->parts.size());
    JPH::SkeletonPose pose;
    pose.SetSkeleton(r.tmpl->settings->GetSkeleton());
    pose.SetRootOffset(JPH::RVec3::sZero());
    for (int pi = 0; pi < np; ++pi) {
        const BoneTRS& a = r.anim_world[static_cast<std::size_t>(r.tmpl->parts[static_cast<std::size_t>(pi)].studio_bone)];
        pose.GetJointMatrix(pi) = JPH::Mat44::sRotationTranslation(a.rot, a.pos * kSourceToJolt);
    }
    pose.CalculateJointStates();
    const std::size_t nc = r.ragdoll->GetConstraintCount();
    for (std::size_t i = 0; i < nc; ++i) {
        auto* st = static_cast<JPH::SwingTwistConstraint*>(r.ragdoll->GetConstraint(static_cast<int>(i)));
        if (!st) continue;
        for (JPH::MotorSettings* m : {&st->GetSwingMotorSettings(), &st->GetTwistMotorSettings()}) {
            m->mSpringSettings.mFrequency = 1.0f + 2.8f * k; // soft: the ground and the joint limits win
            m->mSpringSettings.mDamping = 1.0f;
            m->SetTorqueLimit(18.0f + 60.0f * k);
        }
    }
    r.ragdoll->DriveToPoseUsingMotors(pose);
    r.motors_on = true;

    // Roll the trunk: the animation's orientation, turned to the heading the body lies in.
    JPH::BodyInterface& bi = physics_->GetBodyInterface();
    compute_ragdoll_world(r, rag_scratch_);
    const float yaw = measure_lying_yaw(r, rag_scratch_);
    const int torso = torso_part(*r.tmpl);
    const JPH::Quat want = JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), yaw) * r.anim_torso_rot;
    JPH::Quat dq = want * bi.GetRotation(r.ragdoll->GetBodyID(torso)).Conjugated();
    if (dq.GetW() < 0.0f) dq = -dq;
    JPH::Vec3 axis;
    float angle = 0.0f;
    dq.Normalized().GetAxisAngle(axis, angle);
    // Only the roll about the body's own long axis: the rest (sitting up, turning on the spot) would lift it off the ground.
    JPH::Vec3 spine = rag_scratch_[static_cast<std::size_t>(r.tmpl->parts[static_cast<std::size_t>(torso)].studio_bone)].pos
                    - rag_scratch_[static_cast<std::size_t>(r.tmpl->parts[0].studio_bone)].pos;
    const int top = trunk_top_bone(*r.tmpl);
    if (top >= 0) spine = rag_scratch_[static_cast<std::size_t>(top)].pos - rag_scratch_[static_cast<std::size_t>(r.tmpl->parts[0].studio_bone)].pos;
    spine.SetZ(0.0f);
    // It stops shortly before the blend may start, so the body comes to rest first.
    const float roll = (spine.LengthSq() > 25.0f && c < tuning_.getup_start - 0.05f) ? (axis * angle).Dot(spine.Normalized()) : 0.0f;
    if (std::fabs(roll) > 0.5f) {
        axis = spine.Normalized() * (roll < 0.0f ? -1.0f : 1.0f);
        angle = std::fabs(roll);
        // As one body around its center of mass: turning only the trunk is stopped by the limbs lying on the ground.
        float mass = 0.0f;
        JPH::Vec3 com = JPH::Vec3::sZero();
        for (int pi = 0; pi < np; ++pi) {
            const float m = r.tmpl->parts[static_cast<std::size_t>(pi)].mass_kg;
            mass += m;
            com += JPH::Vec3(bi.GetCenterOfMassPosition(r.ragdoll->GetBodyID(pi))) * m;
        }
        com = com / std::max(mass, 1e-3f);
        const float want_w = std::min((angle - 0.4f) * 4.0f, 4.0f);
        const float have = bi.GetAngularVelocity(r.ragdoll->GetBodyID(torso)).Dot(axis);
        const JPH::Vec3 dw = axis * std::clamp((want_w - have) * 0.30f * k, 0.0f, 1.1f);
        if (std::isfinite(dw.LengthSq())) {
            for (int pi = 0; pi < np; ++pi) {
                const JPH::BodyID bid = r.ragdoll->GetBodyID(pi);
                const JPH::Vec3 arm = JPH::Vec3(bi.GetCenterOfMassPosition(bid)) - com;
                bi.SetLinearAndAngularVelocity(bid, bi.GetLinearVelocity(bid) + dw.Cross(arm), bi.GetAngularVelocity(bid) + dw);
            }
        }
    }
    r.ragdoll->Activate();
}

bool PhysicsWorld::is_settled(const ActiveRagdoll& r) const {
    if (!r.tmpl || !r.ragdoll) return true;
    const JPH::BodyInterface& bi = physics_->GetBodyInterface();
    const int np = static_cast<int>(r.tmpl->parts.size());
    float mass = 0.0f, energy = 0.0f;
    for (int pi = 0; pi < np; ++pi) {
        const float m = r.tmpl->parts[static_cast<std::size_t>(pi)].mass_kg;
        mass += m;
        energy += m * bi.GetLinearVelocity(r.ragdoll->GetBodyID(pi)).LengthSq();
    }
    return mass <= 0.0f || energy / mass < 1.0f; // under 1 m/s on average
}

void PhysicsWorld::begin_recovery(ActiveRagdoll& r, double now_seconds, float duration, float yaw_duration) {
    r.mode = RagdollMode::Recovering;
    r.mode_start_time = now_seconds;
    r.blend_duration = duration;
    r.blend_start_weight = std::clamp(r.shown_weight, 0.0f, 1.0f);
    {
        r.limb_out.clear();
        r.arcs.clear();
        r.yaw_pending = true;
        // Blend from a snapshot, not from the running simulation: a joint the solver corrects in one step must not show,
        // and an invisible body must not block anything while the NPC rises.
        compute_ragdoll_world(r, r.frozen);
        const JPH::BodyInterface& bi = physics_->GetBodyInterface();
        const int np = static_cast<int>(r.tmpl->parts.size());
        JPH::Vec3 v = bi.GetLinearVelocity(r.ragdoll->GetBodyID(0));
        v.SetZ(0.0f);
        const float len = v.Length();
        r.frozen_vel = (std::isfinite(len) && len > 1e-3f) ? v * (std::min(len, 3.0f) / len * kJoltToSource) : JPH::Vec3::sZero();
        r.frozen_spin.assign(static_cast<std::size_t>(np), JPH::Vec3::sZero());
        for (int pi = 0; pi < np; ++pi) {
            const JPH::Vec3 w = bi.GetAngularVelocity(r.ragdoll->GetBodyID(pi));
            const float wl = w.Length();
            if (std::isfinite(wl) && wl > 1e-3f) r.frozen_spin[static_cast<std::size_t>(pi)] = w * (std::min(wl, 6.0f) / wl);
        }
        detach(r);
        r.yaw_duration = std::max(duration, yaw_duration);
    }
    if (!r.promote) r.end_requested = false; // a waiting new knockback may already have ended
}

// How far the animation must be turned about the vertical so that it lies (or rises) the way the ragdoll lies. Blending
// two lying bodies that point in opposite directions without this goes over a handstand.
float PhysicsWorld::measure_lying_yaw(const ActiveRagdoll& r, const std::vector<BoneTRS>& rag) const {
    const int root = r.tmpl->parts[0].studio_bone;
    const int top = trunk_top_bone(*r.tmpl);
    const BoneTRS& ar = r.anim_world[static_cast<std::size_t>(root)];
    const BoneTRS& rr = rag[static_cast<std::size_t>(root)];
    if (top >= 0 && top != root) {
        const JPH::Vec3 ua = r.anim_world[static_cast<std::size_t>(top)].pos - ar.pos;
        const JPH::Vec3 ur = rag[static_cast<std::size_t>(top)].pos - rr.pos;
        const float ha = std::sqrt(ua.GetX() * ua.GetX() + ua.GetY() * ua.GetY());
        const float hr = std::sqrt(ur.GetX() * ur.GetX() + ur.GetY() * ur.GetY());
        // Both lie (trunk less than 60 degrees up): compare where the heads point.
        if (ha > 0.5f * ua.Length() && hr > 0.5f * ur.Length() && ha > 1.0f && hr > 1.0f) {
            return std::remainder(std::atan2(ur.GetY(), ur.GetX()) - std::atan2(ua.GetY(), ua.GetX()), 2.0f * JPH::JPH_PI);
        }
    }
    // One of them is upright: the vertical part of the turn between the pelvises, if it has a clear one.
    const JPH::Quat d = (rr.rot * ar.rot.Conjugated()).Normalized();
    if (d.GetZ() * d.GetZ() + d.GetW() * d.GetW() < 0.05f) return 0.0f;
    return std::remainder(2.0f * std::atan2(d.GetZ(), d.GetW()), 2.0f * JPH::JPH_PI);
}

PhysicsWorld::ActiveRagdoll* PhysicsWorld::find_ragdoll(std::int32_t entity_index) {
    for (auto& r : ragdolls_) {
        if (r.entity_index == entity_index) return &r;
    }
    return nullptr;
}

void PhysicsWorld::detach(ActiveRagdoll& r) {
    if (r.ragdoll && r.in_world) r.ragdoll->RemoveFromPhysicsSystem();
    r.in_world = false;
}

void PhysicsWorld::remove_ragdoll_at(std::size_t index) {
    if (index >= ragdolls_.size()) return;
    if (drag_.active && ragdolls_[index].entity_index == drag_.entity_index) {
        stop_drag_corpse();
    }
    detach(ragdolls_[index]);
    ragdolls_.erase(ragdolls_.begin() + static_cast<std::ptrdiff_t>(index));
}

void PhysicsWorld::queue_ragdoll(const KillEvent& ev) {
    if (!initialized_ || ev.entity_index <= 1) return;
    // v0.8.0: remembered for a burning vampire's skeleton that has no ragdoll to follow (it gets this kill's push).
    if (recent_kills_.size() >= 32) recent_kills_.erase(recent_kills_.begin());
    recent_kills_.push_back(RecentKill{ev, sim_time_});
    pending_knockbacks_.erase(ev.entity_index);
    live_.drop_queued_hits(ev.entity_index);
    if (ActiveRagdoll* r = find_ragdoll(ev.entity_index)) {
        if (r->mode == RagdollMode::Dead) return;
        if (r->mode == RagdollMode::Knockback) {
            // The shown pose IS the ragdoll: go on as a corpse without a seam.
            r->mode = RagdollMode::Dead;
            r->dead_since = sim_time_;
            r->born_upright = true;
            r->topple_done = false;
            r->collapse_weak_side = static_cast<int>(next_random() & 1u);
            r->blend_duration = 0.0f;
            r->blend_start_weight = 1.0f;
            r->end_requested = false;
            r->promote = false;
            disable_ragdoll_motors(*r);
            if (r->ragdoll) r->ragdoll->Activate();
            apply_hit_impulse(*r, ev, 1.0f);
            return;
        }
        // Getting up: what is shown is a blend, so the corpse must start from that pose.
        r->promote = true;
        r->promote_mode = RagdollMode::Dead;
        r->promote_ev = ev;
        r->end_requested = false;
        return;
    }
    pending_kills_[ev.entity_index] = ev;
}

void PhysicsWorld::start_knockback(const KillEvent& ev, KnockbackKind kind) {
    if (!initialized_ || !tuning_.knockback_ragdolls || ev.entity_index <= 1) return;
    if (pending_kills_.count(ev.entity_index)) return;
    live_.drop_queued_hits(ev.entity_index);
    if (ActiveRagdoll* r = find_ragdoll(ev.entity_index)) {
        if (r->mode == RagdollMode::Dead) return;
        if (r->promote && r->promote_mode == RagdollMode::Dead) return;
        if (r->mode == RagdollMode::Knockback && !r->kb_down) return;
        r->end_requested = false;
        r->kb_kind = kind;
        r->kb_down = false;
        r->kb_grounded = false;
        r->anim_still = 0.0f;
        if (r->mode == RagdollMode::Knockback) {
            // Hit again while lying: fly on from the physical pose, limp.
            if (r->motors_on) {
                disable_ragdoll_motors(*r);
                r->motors_on = false;
            }
            r->mode_start_time = -1.0;
            if (r->ragdoll) r->ragdoll->Activate();
            apply_hit_impulse(*r, ev, tuning_.knockback_impulse_mult);
            return;
        }
        r->promote = true;
        r->promote_mode = RagdollMode::Knockback;
        r->promote_ev = ev;
        return;
    }
    PendingKnockback pk;
    pk.ev = ev;
    pk.kind = kind;
    pending_knockbacks_[ev.entity_index] = pk;
}

void PhysicsWorld::knockback_down(const KnockbackDown& down, double now_seconds) {
    if (!initialized_ || down.entity_index <= 1) return;
    if (!std::isfinite(down.duration) || !std::isfinite(down.elapsed)) return;
    const float duration = std::clamp(down.duration, 0.4f, 8.0f);
    const double start = now_seconds - static_cast<double>(std::clamp(down.elapsed, 0.0f, duration));
    if (ActiveRagdoll* r = find_ragdoll(down.entity_index)) {
        const bool knocked = r->mode == RagdollMode::Knockback ||
                             (r->promote && r->promote_mode == RagdollMode::Knockback);
        if (!knocked) return;
        r->kb_down = true;
        r->kb_down_time = start;
        r->kb_down_duration = duration;
        return;
    }
    auto it = pending_knockbacks_.find(down.entity_index);
    if (it != pending_knockbacks_.end()) {
        it->second.down = true;
        it->second.down_time = start;
        it->second.down_duration = duration;
    }
}

void PhysicsWorld::end_knockback(std::int32_t entity_index) {
    if (entity_index <= 1) return;
    pending_knockbacks_.erase(entity_index);
    if (ActiveRagdoll* r = find_ragdoll(entity_index)) {
        if (r->mode == RagdollMode::Knockback ||
            (r->promote && r->promote_mode == RagdollMode::Knockback)) {
            r->end_requested = true;
        }
    }
}

// What a damage or run-in event means for a living body (live_anim.h).
static ReactHit react_hit_from(const KillEvent& ev) {
    ReactHit h;
    const JPH::Vec3 at(ev.hit_pos[0], ev.hit_pos[1], ev.hit_pos[2]);
    const JPH::Vec3 force(ev.force[0], ev.force[1], ev.force[2]);
    h.has_point = std::isfinite(at.LengthSq()) && at.LengthSq() > 1e-4f;
    if (h.has_point) std::memcpy(h.point, ev.hit_pos, sizeof(h.point));
    if (std::isfinite(force.LengthSq())) std::memcpy(h.dir, ev.force, sizeof(h.dir));
    const float damage = std::isfinite(ev.damage) ? std::max(ev.damage, 0.0f) : 0.0f;
    const float mult = std::isfinite(ev.impulse_mult) ? std::clamp(ev.impulse_mult, 0.0f, 8.0f) : 1.0f;
    const HitKind kind = static_cast<HitKind>(ev.hit_kind);
    if (kind == HitKind::Bump) {
        // `damage` carries the run-in's impulse (NpcBump flinch_impulse, scaled by the closing speed; a brush gets 0.7 of
        // it). A brush is all there is to see, so it plays in full; with a game stumble under it, it only adds to it.
        h.style = ReactStyle::Push;
        const float scale = std::min(damage / 34.0f, 2.0f);
        const float share = ev.bump_reaction == 1 ? 1.0f / 0.7f : (ev.bump_reaction == 0 ? 1.0f : 0.7f);
        h.strength = scale * share * std::min(mult, 2.0f);
        return h;
    }
    float s = 1.0f;
    if (kind == HitKind::Shotgun) s = 1.45f;
    else if (kind == HitKind::Potence) s = 1.75f;
    else if (kind == HitKind::Melee) s = 1.25f;
    else if (kind == HitKind::Blast) s = 1.4f;
    s *= std::clamp(0.95f + (damage - 12.0f) / 55.0f, 0.85f, 1.55f);
    h.strength = mult > 0.0f ? s * std::clamp(std::sqrt(mult), 0.7f, 1.45f) : 0.0f;
    return h;
}

void PhysicsWorld::trigger_hit_flinch(const KillEvent& ev) {
    if (!initialized_ || !tuning_.powered_flinches || ev.entity_index <= 1) return;
    if (pending_kills_.count(ev.entity_index) || pending_knockbacks_.count(ev.entity_index)) return;
    if (const ActiveRagdoll* r = find_ragdoll(ev.entity_index)) {
        // A corpse or a flying body is the physics' own; a body that is getting up reacts like any living one.
        if (r->mode != RagdollMode::Recovering || r->promote) return;
    }
    const ReactHit hit = react_hit_from(ev);
    if (hit.strength > 0.0f && tuning_.flinch_strength > 0.0f) live_.queue_hit(ev.entity_index, ev.entity_handle, hit);
}

std::shared_ptr<const ReactRig> PhysicsWorld::react_rig_for(const void* studio_hdr) {
    if (!studio_hdr) return nullptr;
    const auto it = react_rigs_.find(studio_hdr);
    if (it != react_rigs_.end()) return it->second;
    if (react_rigs_.size() >= 512) return nullptr;
    std::shared_ptr<const ReactRig> rig;
    StudioModelDesc desc;
    if (read_studio_model_desc(studio_hdr, desc)) {
        std::vector<std::string> names;
        std::vector<int> parents;
        for (const auto& b : desc.bones) { names.push_back(b.name); parents.push_back(b.parent); }
        auto made = std::make_shared<ReactRig>();
        if (build_react_rig(names, parents, *made)) rig = std::move(made);
    }
    react_rigs_.emplace(studio_hdr, rig);
    return rig;
}

void PhysicsWorld::register_model_for_test(const void* studio_hdr, const StudioModelDesc& desc) {
    std::vector<std::string> names;
    std::vector<int> parents;
    for (const auto& b : desc.bones) { names.push_back(b.name); parents.push_back(b.parent); }
    auto made = std::make_shared<ReactRig>();
    std::shared_ptr<const ReactRig> rig;
    if (build_react_rig(names, parents, *made)) rig = std::move(made);
    react_rigs_[studio_hdr] = rig;
    bone_parents_[studio_hdr] = parents;
    skeleton_hdr_[studio_hdr] = false;
}

bool PhysicsWorld::apply_live(std::int32_t entity_index, std::uint32_t entity_handle, void* client_entity, const void* studio_hdr,
                              float* bones, int bone_count, double now_seconds, const std::uint32_t* computed_bits) {
    if (!tuning_.powered_flinches && !tuning_.smooth_stumbles) return false;
    const std::shared_ptr<const ReactRig> rig = react_rig_for(studio_hdr);
    if (!rig || bone_count < rig->bone_count) return false;
    return live_.update(entity_index, entity_handle, client_entity, studio_hdr, rig, bones, bone_count, now_seconds, computed_bits);
}

// A dead body struck in the trunk or head: the physics moves it as its weight would (little); the tremor shows the hit.
void PhysicsWorld::apply_corpse_shudder(ActiveRagdoll& r, float* bones, int bone_count, double now_seconds) {
    if (r.shudder_hits.empty() && !r.shudder.active()) return;
    if (!r.tmpl || !bones) return;
    if (!r.shudder_rig) {
        auto made = std::make_shared<ReactRig>();
        if (!build_react_rig(r.tmpl->bone_names_lc, r.tmpl->studio_parent, *made)) {
            r.shudder_hits.clear();
            return;
        }
        r.shudder_rig = std::move(made);
    }
    const ReactRig& rig = *r.shudder_rig;
    if (bone_count < rig.bone_count) return;
    std::vector<BoneTRS>& w = anim_scratch_;
    w.resize(static_cast<std::size_t>(rig.bone_count));
    for (int b = 0; b < rig.bone_count; ++b) w[static_cast<std::size_t>(b)] = trs_from_mat3x4(bones + b * 12);
    const double dt = r.shudder_time >= 0.0 ? now_seconds - r.shudder_time : 0.0;
    r.shudder.advance(static_cast<float>(std::clamp(dt, 0.0, 0.1)));
    r.shudder_time = now_seconds;
    for (const ReactHit& h : r.shudder_hits) r.shudder.add(rig, w, h);
    r.shudder_hits.clear();
    if (!r.shudder.active()) return;
    r.shudder.apply(rig, w, false);
    for (int b = 0; b < rig.bone_count; ++b) trs_to_mat3x4(w[static_cast<std::size_t>(b)], bones + b * 12);
}

void PhysicsWorld::remove_entity(std::int32_t entity_index) {
    if (entity_index <= 1) return;
    pending_kills_.erase(entity_index);
    pending_knockbacks_.erase(entity_index);
    live_.remove(entity_index);
    pose_history_.erase(entity_index);
    // v0.8.0: a burnt-out skeleton (the game removes it 3.5 s after the death). A skeleton whose vampire goes first gets a
    // ragdoll of its own at its next bone pass.
    for (auto it = skeleton_links_.begin(); it != skeleton_links_.end(); ++it) {
        if (it->index == entity_index) { skeleton_links_.erase(it); break; }
    }
    for (auto it = ragdolls_.begin(); it != ragdolls_.end(); ++it) {
        if (it->entity_index == entity_index) {
            detach(*it);
            ragdolls_.erase(it);
            break;
        }
    }
}

bool PhysicsWorld::push_part_for_test(std::int32_t entity_index, int part, const float impulse[3]) {
    ActiveRagdoll* r = find_ragdoll(entity_index);
    if (!r || !r->ragdoll || !r->tmpl || part < 0 || part >= static_cast<int>(r->tmpl->parts.size())) return false;
    r->ragdoll->Activate();
    physics_->GetBodyInterface().AddImpulse(r->ragdoll->GetBodyID(part), JPH::Vec3(impulse[0], impulse[1], impulse[2]));
    return true;
}

int PhysicsWorld::part_for_bone_for_test(std::int32_t entity_index, int studio_bone) const {
    for (const auto& r : ragdolls_) {
        if (r.entity_index != entity_index || !r.tmpl) continue;
        if (studio_bone < 0 || studio_bone >= static_cast<int>(r.tmpl->bone_to_part.size())) return -1;
        return r.tmpl->bone_to_part[static_cast<std::size_t>(studio_bone)];
    }
    return -1;
}

bool PhysicsWorld::joint_state_for_test(std::int32_t entity_index, int part, float out_twist_y_z[3], float out_limits[4]) const {
    const ActiveRagdoll* r = nullptr;
    for (const auto& x : ragdolls_) if (x.entity_index == entity_index) r = &x;
    if (!r || !r->ragdoll || !r->tmpl) return false;
    const int ci = r->tmpl->settings->GetConstraintIndexForBodyIndex(part);
    if (ci < 0 || ci >= static_cast<int>(r->ragdoll->GetConstraintCount())) return false;
    const auto* st = static_cast<const JPH::SwingTwistConstraint*>(r->ragdoll->GetConstraint(ci));
    JPH::Quat q = st->GetRotationInConstraintSpace();
    if (q.GetW() < 0.0f) q = -q;
    JPH::Quat sw, tw;
    q.GetSwingTwist(sw, tw);
    constexpr float k = 180.0f / 3.14159265f;
    out_twist_y_z[0] = 2.0f * std::atan2(tw.GetX(), tw.GetW()) * k;
    out_twist_y_z[1] = 2.0f * std::atan2(sw.GetY(), sw.GetW()) * k;
    out_twist_y_z[2] = 2.0f * std::atan2(sw.GetZ(), sw.GetW()) * k;
    out_limits[0] = st->GetTwistMaxAngle() * k;
    out_limits[1] = st->GetPlaneHalfConeAngle() * k;
    out_limits[2] = st->GetNormalHalfConeAngle() * k;
    out_limits[3] = 0.0f;
    return true;
}

RagdollMode PhysicsWorld::entity_ragdoll_mode(std::int32_t entity_index) const {
    for (const auto& r : ragdolls_) {
        if (r.entity_index == entity_index) return r.promote ? r.promote_mode : r.mode;
    }
    return RagdollMode::Dead;
}

bool PhysicsWorld::entity_collapse_active(std::int32_t entity_index) const {
    for (const auto& r : ragdolls_) {
        if (r.entity_index == entity_index) return r.collapse_active;
    }
    return false;
}

int PhysicsWorld::entity_airborne_phase(std::int32_t entity_index) const {
    for (const auto& r : ragdolls_) {
        if (r.entity_index == entity_index) return r.air_phase;
    }
    return 0;
}

void PhysicsWorld::evict_oldest_ragdoll() {
    if (ragdolls_.empty()) return;
    auto oldest = ragdolls_.end();
    for (auto it = ragdolls_.begin(); it != ragdolls_.end(); ++it) {
        // Never evict a corpse the player is actively holding/dragging if any other ragdoll exists.
        if (drag_.active && it->entity_index == drag_.entity_index && ragdolls_.size() > 1) continue;
        if (oldest == ragdolls_.end()) { oldest = it; continue; }
        // Corpses first: a live NPC losing its ragdoll in mid-air or while getting up would snap.
        const bool it_dead = it->mode == RagdollMode::Dead, oldest_dead = oldest->mode == RagdollMode::Dead;
        if (it_dead != oldest_dead ? it_dead : it->spawn_time < oldest->spawn_time) oldest = it;
    }
    if (oldest == ragdolls_.end()) oldest = ragdolls_.begin();
    if (drag_.active && oldest->entity_index == drag_.entity_index) stop_drag_corpse();
    detach(*oldest);
    ragdolls_.erase(oldest);
}

void PhysicsWorld::disable_ragdoll_motors(ActiveRagdoll& r) {
    if (!r.ragdoll || !physics_) return;
    const std::size_t nc = r.ragdoll->GetConstraintCount();
    for (std::size_t i = 0; i < nc; ++i) {
        auto* st = static_cast<JPH::SwingTwistConstraint*>(r.ragdoll->GetConstraint(static_cast<int>(i)));
        if (st) {
            st->SetSwingMotorState(JPH::EMotorState::Off);
            st->SetTwistMotorState(JPH::EMotorState::Off);
        }
    }
}

// v0.8.4: Euphoria-inspired airborne reactions on flying knockbacks and elevated/high-speed lethal launches:
// - First 0.18 s of flight: 100% limp shock window so the blow + shockSpin tumble the body naturally.
// - Phase 1 (midair): loose, randomized arm flail + soft leg cycling (spine stays limp so the torso bends freely!).
// - Phase 2 (descending near ground, t_impact <= 0.30 s): soft arms-only CatchFall reach + gentle head tuck.
// - On touchdown: motors decay to 0 immediately so the body hits heavy and sprawls limp like a real ragdoll.
void PhysicsWorld::step_airborne_reaction(ActiveRagdoll& r, float dt) {
    if (!r.tmpl || !r.ragdoll || !r.in_world) return;
    if (r.mode == RagdollMode::Recovering) { r.air_phase = 0; return; }
    const int np = static_cast<int>(r.tmpl->parts.size());
    if (np < 4) return;

    // Always probe ground height for Knockback ragdolls (even if airborne_reactions = 0) so on_client_bones never
    // snaps a flying NPC out of ragdoll while they are still high in midair.
    const JPH::BodyInterface& bi = physics_->GetBodyInterface();
    float mass = 0.0f;
    JPH::Vec3 com = JPH::Vec3::sZero();
    JPH::Vec3 v_com = JPH::Vec3::sZero();
    for (int pi = 0; pi < np; ++pi) {
        const float m = r.tmpl->parts[static_cast<std::size_t>(pi)].mass_kg;
        const JPH::BodyID bid = r.ragdoll->GetBodyID(pi);
        mass += m;
        com += JPH::Vec3(bi.GetCenterOfMassPosition(bid)) * m;
        v_com += bi.GetLinearVelocity(bid) * m;
    }
    if (mass <= 0.0f) return;
    com /= mass;
    v_com /= mass;
    const float speed = v_com.Length();
    const float vz_down = std::max(0.0f, -v_com.GetZ());

    class StaticWorldFilter final : public JPH::ObjectLayerFilter {
    public:
        bool ShouldCollide(JPH::ObjectLayer l) const override { return l == Layers::NON_MOVING; }
    } static_filter;
    JPH::RayCastSettings rs;
    rs.mTreatConvexAsSolid = false;
    rs.SetBackFaceMode(JPH::EBackFaceMode::IgnoreBackFaces);

    float ground_dist = 10.0f;
    {
        JPH::ClosestHitCollisionCollector<JPH::CastRayCollector> col;
        physics_->GetNarrowPhaseQuery().CastRay(
            JPH::RRayCast(JPH::RVec3(com), JPH::Vec3(0.0f, 0.0f, -10.0f)), rs, col, JPH::BroadPhaseLayerFilter(), static_filter);
        if (col.HadHit()) ground_dist = std::min(ground_dist, col.mHit.mFraction * 10.0f);
    }
    if (speed > 1.5f) {
        const JPH::Vec3 v_dir = v_com / speed;
        if (v_dir.GetZ() < -0.15f) {
            JPH::ClosestHitCollisionCollector<JPH::CastRayCollector> col;
            physics_->GetNarrowPhaseQuery().CastRay(
                JPH::RRayCast(JPH::RVec3(com), v_dir * 10.0f), rs, col, JPH::BroadPhaseLayerFilter(), static_filter);
            if (col.HadHit()) ground_dist = std::min(ground_dist, col.mHit.mFraction * 10.0f);
        }
    }

    const float h = std::max(0.0f, ground_dist - 0.35f);
    r.air_height = h;
    constexpr float kG = 9.81f;
    const float t_impact = (ground_dist < 9.9f) ? ((std::sqrt(2.0f * kG * h + vz_down * vz_down) - vz_down) / kG) : 30.0f;
    // Trust actual Jolt height above ground: a server entity that stops moving mid-air (kb_grounded) is NOT on the floor.
    const bool grounded = (h < 0.25f) || (r.mode == RagdollMode::Knockback && r.kb_down && h < 0.55f);

    if (!grounded) {
        // Truly airborne = COM > 1.35 m above floor (h > 1.00 m, feet clearly off the ground — not just standing!).
        if (h > 1.00f) r.air_was_airborne = true;
        r.air_time += dt;
        r.air_contact_decay = std::min(1.0f, r.air_contact_decay + dt * 2.0f);
    } else if (r.air_was_airborne) {
        if (!r.air_impacted) {
            r.air_impacted = true;
            r.air_impact_time = 0.0f;
        } else {
            r.air_impact_time += dt;
        }
        // Soften arms rapidly on touchdown so the body slams and sprawls heavily instead of landing stiff.
        r.air_contact_decay /= (1.0f + 18.0f * dt);
    }

    if (!tuning_.airborne_reactions || tuning_.airborne_strength <= 0.0f || !r.tmpl->anatomical) {
        if (r.air_phase != 0) {
            r.air_phase = 0;
            if (!r.collapse_active && !r.relax_on && !r.motors_on) disable_ragdoll_motors(r);
        }
        return;
    }

    // Yield cleanly to wake_ragdoll once the get-up muscle phase starts.
    if (r.mode == RagdollMode::Knockback && r.kb_down && r.kb_down_duration > 0.0f && tuning_.getup_muscle > 0.0f) {
        const double now = r.last_seen + static_cast<double>(r.unseen);
        const float c = static_cast<float>(now - r.kb_down_time) / r.kb_down_duration;
        const float from = (r.kb_kind == KnockbackKind::Flight) ? 0.18f : 0.28f;
        if (c >= from) {
            r.air_phase = 0;
            return;
        }
    }

    const bool is_dead = (r.mode == RagdollMode::Dead);
    const float dead_age = is_dead && r.dead_since >= 0.0 ? static_cast<float>(std::max(0.0, sim_time_ - r.dead_since)) : 0.0f;
    if (is_dead && (!tuning_.airborne_on_death || dead_age > 1.3f)) {
        if (r.air_phase != 0) {
            disable_ragdoll_motors(r);
            r.air_phase = 0;
        }
        return;
    }

    // For Dead ragdolls, only activate on genuine elevated/high-speed launches (COM >= 1.65 m above ground, never
    // normal standing floor kills where COM is ~1.05-1.15 m!).
    if (is_dead && r.air_phase == 0 && !r.air_impacted) {
        if (ground_dist < 1.65f || (speed < 2.5f && vz_down < 1.8f)) return;
        r.collapse_active = false;
    }

    // Seed per-NPC phase, speed, spin direction, and per-joint jitter once so two NPCs hit together never match.
    if (!r.air_init) {
        r.air_init = true;
        r.air_seed = next_random();
        const float u0 = static_cast<float>(next_random() & 0xFFFFu) / 65535.0f;
        const float u1 = static_cast<float>(next_random() & 0xFFFFu) / 65535.0f;
        r.air_phase_rad = u0 * 6.2831853f;
        r.air_freq_mult = 0.75f + 0.60f * u1; // 0.75x..1.35x flail cadence
        r.air_spin_dir = ((r.air_seed & 1u) != 0) ? 1.0f : -1.0f;
    }

    // Shock delay: stay 100% limp for the first 0.18 s of flight so the blow & shockSpin whip the body freely.
    // On touchdown, go limp immediately (no stiff RollUp hold on the floor!).
    constexpr float kShockDelay = 0.18f;
    constexpr float kCatchTime = 0.30f;
    int phase = 0;
    if (!r.air_impacted && !grounded && r.air_time >= kShockDelay) {
        if (vz_down > 1.2f && (t_impact <= kCatchTime || h < 0.50f)) {
            phase = 2;
            const float target_b = std::clamp(1.0f - t_impact / kCatchTime, 0.25f, 1.0f);
            r.air_catch_blend = std::clamp(r.air_catch_blend + (target_b - r.air_catch_blend) * std::min(1.0f, 8.0f * dt), 0.0f, 1.0f);
        } else if (h > 0.40f) {
            phase = 1;
            r.air_catch_blend = std::max(0.0f, r.air_catch_blend - 3.0f * dt);
        }
    }

    if (phase == 0) {
        if (r.air_phase != 0) {
            disable_ragdoll_motors(r);
            r.air_phase = 0;
        }
        return;
    }

    // Ease in smoothly after the shock delay so muscles never pop on.
    const float ramp_in = smootherstep01((r.air_time - kShockDelay) / 0.16f);
    const float dead_fade = is_dead ? std::clamp(1.0f - dead_age / 1.3f, 0.0f, 1.0f) : 1.0f;
    const float base_tone = tuning_.airborne_strength * ramp_in * dead_fade;
    if (base_tone <= 0.02f) {
        if (r.air_phase != 0) {
            disable_ragdoll_motors(r);
            r.air_phase = 0;
        }
        return;
    }
    r.air_phase = phase;
    r.air_phase_rad += dt * (6.2831853f / 1.15f) * r.air_freq_mult * r.air_spin_dir;

    // Build neutral standing rest pose anchored at the current pelvis in world space (meters).
    const RagdollTemplate& t = *r.tmpl;
    const int total = t.total_studio_bones;
    std::vector<JPH::Vec3> bpos(static_cast<std::size_t>(total), JPH::Vec3::sZero());
    std::vector<JPH::Quat> brot(static_cast<std::size_t>(total), JPH::Quat::sIdentity());
    const JPH::BodyID root_bid = r.ragdoll->GetBodyID(0);
    const JPH::Vec3 root_p = JPH::Vec3(bi.GetPosition(root_bid));
    const JPH::Quat root_q = bi.GetRotation(root_bid);
    const int root_sb = t.parts[0].studio_bone;
    for (int b = 0; b < total; ++b) {
        const std::size_t ub = static_cast<std::size_t>(b);
        if (b == root_sb) {
            bpos[ub] = root_p;
            brot[ub] = root_q;
            continue;
        }
        const int par = t.studio_parent[ub];
        if (par >= 0 && par < b && ub < t.has_rest_local.size() && t.has_rest_local[ub]) {
            const JPH::Vec3 lp(t.rest_local_pos[ub * 3] * kSourceToJolt, t.rest_local_pos[ub * 3 + 1] * kSourceToJolt,
                               t.rest_local_pos[ub * 3 + 2] * kSourceToJolt);
            const JPH::Quat lq(t.rest_local_rot[ub * 4], t.rest_local_rot[ub * 4 + 1],
                               t.rest_local_rot[ub * 4 + 2], t.rest_local_rot[ub * 4 + 3]);
            bpos[ub] = bpos[static_cast<std::size_t>(par)] + brot[static_cast<std::size_t>(par)] * lp;
            brot[ub] = (brot[static_cast<std::size_t>(par)] * lq).Normalized();
        } else if (par >= 0 && par < b) {
            bpos[ub] = bpos[static_cast<std::size_t>(par)];
            brot[ub] = brot[static_cast<std::size_t>(par)];
        } else {
            bpos[ub] = root_p;
            brot[ub] = root_q;
        }
    }

    std::vector<JPH::Vec3> ppos(static_cast<std::size_t>(np));
    std::vector<JPH::Quat> prot(static_cast<std::size_t>(np));
    std::vector<int> pside(static_cast<std::size_t>(np), -1);
    int chest_pi = -1, l_thigh_pi = -1, r_thigh_pi = -1, l_arm_pi = -1, r_arm_pi = -1;
    for (int pi = 0; pi < np; ++pi) {
        const int sb = t.parts[static_cast<std::size_t>(pi)].studio_bone;
        ppos[static_cast<std::size_t>(pi)] = bpos[static_cast<std::size_t>(sb)];
        prot[static_cast<std::size_t>(pi)] = brot[static_cast<std::size_t>(sb)];
        const LimbKind k = t.parts[static_cast<std::size_t>(pi)].kind;
        if (k == LimbKind::Spine) chest_pi = pi;
        if (sb >= 0 && static_cast<std::size_t>(sb) < t.bone_names_lc.size()) {
            const std::string& nm = t.bone_names_lc[static_cast<std::size_t>(sb)];
            if (nm.find(" l ") != std::string::npos || nm.find("_l_") != std::string::npos || nm.find("left") != std::string::npos) {
                pside[static_cast<std::size_t>(pi)] = 0;
            } else if (nm.find(" r ") != std::string::npos || nm.find("_r_") != std::string::npos || nm.find("right") != std::string::npos) {
                pside[static_cast<std::size_t>(pi)] = 1;
            }
        }
        if (k == LimbKind::Thigh && pside[static_cast<std::size_t>(pi)] == 0) l_thigh_pi = pi;
        if (k == LimbKind::Thigh && pside[static_cast<std::size_t>(pi)] == 1) r_thigh_pi = pi;
        if (k == LimbKind::UpperArm && pside[static_cast<std::size_t>(pi)] == 0) l_arm_pi = pi;
        if (k == LimbKind::UpperArm && pside[static_cast<std::size_t>(pi)] == 1) r_arm_pi = pi;
    }

    auto unit_or = [](JPH::Vec3Arg v, JPH::Vec3Arg fb) -> JPH::Vec3 {
        const float l = v.Length();
        return (std::isfinite(l) && l > 1e-4f) ? v / l : JPH::Vec3(fb);
    };
    const JPH::Vec3 up_w = (chest_pi >= 0) ? unit_or(ppos[static_cast<std::size_t>(chest_pi)] - ppos[0], JPH::Vec3::sAxisZ()) : JPH::Vec3::sAxisZ();
    JPH::Vec3 left_raw = JPH::Vec3::sAxisY();
    if (l_thigh_pi >= 0 && r_thigh_pi >= 0) left_raw = ppos[static_cast<std::size_t>(l_thigh_pi)] - ppos[static_cast<std::size_t>(r_thigh_pi)];
    else if (l_arm_pi >= 0 && r_arm_pi >= 0) left_raw = ppos[static_cast<std::size_t>(l_arm_pi)] - ppos[static_cast<std::size_t>(r_arm_pi)];
    const JPH::Vec3 fwd_w = unit_or(left_raw.Cross(up_w), JPH::Vec3::sAxisX());
    const JPH::Vec3 left_w = unit_or(up_w.Cross(fwd_w), JPH::Vec3::sAxisY());

    auto turn_part = [&](int root_pi, JPH::QuatArg q) {
        const JPH::Vec3 pivot = ppos[static_cast<std::size_t>(root_pi)];
        std::uint32_t mask = (1u << root_pi);
        for (int j = root_pi; j < np; ++j) {
            if (j != root_pi) {
                const int pp = t.parts[static_cast<std::size_t>(j)].parent_part;
                if (pp < 0 || pp >= 32 || ((mask >> pp) & 1u) == 0) continue;
                mask |= (1u << j);
            }
            ppos[static_cast<std::size_t>(j)] = pivot + q * (ppos[static_cast<std::size_t>(j)] - pivot);
            prot[static_cast<std::size_t>(j)] = (q * prot[static_cast<std::size_t>(j)]).Normalized();
        }
    };
    auto swing_toward = [&](JPH::Vec3Arg tip, JPH::Vec3Arg want, float max_rad) -> JPH::Quat {
        const JPH::Vec3 a = unit_or(tip, -up_w), b = unit_or(want, a);
        const JPH::Vec3 c = a.Cross(b);
        const float s = c.Length(), d = std::clamp(a.Dot(b), -1.0f, 1.0f);
        if (s < 1e-4f) return JPH::Quat::sIdentity();
        const float ang = std::min(std::atan2(s, d), max_rad);
        return JPH::Quat::sRotation(c / s, ang);
    };
    auto child_dir = [&](int pi, JPH::Vec3Arg fallback) -> JPH::Vec3 {
        for (int j = pi + 1; j < np; ++j) {
            if (t.parts[static_cast<std::size_t>(j)].parent_part == pi) {
                return unit_or(ppos[static_cast<std::size_t>(j)] - ppos[static_cast<std::size_t>(pi)], fallback);
            }
        }
        return fallback;
    };

    const JPH::Vec3 fall_dir = unit_or(v_com + JPH::Vec3(0.0f, 0.0f, -4.9f * std::min(t_impact, 0.30f)), -JPH::Vec3::sAxisZ());
    const float cb = (phase == 2) ? r.air_catch_blend : 0.0f;
    // Per-NPC arm/leg asymmetry so no two midair poses ever match.
    const float asym_arm = 0.22f * (static_cast<float>((r.air_seed >> 4) & 0xFFu) / 127.5f - 1.0f);
    const float asym_phase = 2.0f + 1.4f * (static_cast<float>((r.air_seed >> 12) & 0xFFu) / 255.0f);

    for (int pi = 1; pi < np; ++pi) {
        const LimbKind k = t.parts[static_cast<std::size_t>(pi)].kind;
        const int side = pside[static_cast<std::size_t>(pi)];
        const JPH::Vec3 out_w = (side == 0) ? left_w : -left_w;
        if (k == LimbKind::Head && cb > 0.1f) {
            turn_part(pi, swing_toward(fwd_w, fall_dir, 0.40f * cb));
        } else if (k == LimbKind::UpperArm && side >= 0) {
            const float ph = r.air_phase_rad + (side == 0 ? 0.0f : asym_phase);
            const JPH::Vec3 mill_dir = unit_or(
                up_w * (0.45f + asym_arm * (side == 0 ? 1.0f : -1.0f) + 0.55f * std::sin(ph)) +
                fwd_w * (0.65f * std::cos(ph)) + out_w * (0.50f + 0.25f * std::sin(ph)),
                up_w);
            const JPH::Vec3 catch_dir = unit_or(fall_dir + out_w * (0.30f + 0.10f * asym_arm), fall_dir);
            const JPH::Vec3 want_dir = unit_or(mill_dir * (1.0f - cb) + catch_dir * cb, catch_dir);
            turn_part(pi, swing_toward(child_dir(pi, -up_w), want_dir, 2.1f));
        } else if (k == LimbKind::Forearm && side >= 0) {
            const JPH::Vec3 want_fa = unit_or(fwd_w * (0.65f - 0.25f * cb) + up_w * 0.45f + fall_dir * (0.5f * cb), fwd_w);
            turn_part(pi, swing_toward(child_dir(pi, -up_w), want_fa, 0.65f - 0.20f * cb));
        } else if (k == LimbKind::Thigh && side >= 0 && phase == 1) {
            const float ph = r.air_phase_rad * 1.25f + (side == 0 ? 0.0f : 3.14159265f);
            const float lift = 0.5f + 0.5f * std::sin(ph);
            const JPH::Vec3 pedal_dir = unit_or(-up_w + fwd_w * (0.15f + 0.70f * lift) + out_w * 0.12f, -up_w);
            turn_part(pi, swing_toward(child_dir(pi, -up_w), pedal_dir, 0.85f));
        } else if (k == LimbKind::Calf && side >= 0 && phase == 1) {
            const float ph = r.air_phase_rad * 1.25f + (side == 0 ? 0.0f : 3.14159265f);
            const float lift = 0.5f + 0.5f * std::sin(ph);
            turn_part(pi, swing_toward(child_dir(pi, -up_w), unit_or(-fwd_w - up_w * 0.4f, -up_w), 0.30f + 0.75f * lift));
        }
    }

    JPH::SkeletonPose pose;
    pose.SetSkeleton(t.settings->GetSkeleton());
    pose.SetRootOffset(JPH::RVec3::sZero());
    for (int pi = 0; pi < np; ++pi) {
        pose.GetJointMatrix(pi) = JPH::Mat44::sRotationTranslation(prot[static_cast<std::size_t>(pi)], ppos[static_cast<std::size_t>(pi)]);
    }
    pose.CalculateJointStates();

    const int nc = static_cast<int>(r.ragdoll->GetConstraintCount());
    for (int pi = 1; pi < np; ++pi) {
        const int ci = t.settings->GetConstraintIndexForBodyIndex(pi);
        if (ci < 0 || ci >= nc) continue;
        auto* st = static_cast<JPH::SwingTwistConstraint*>(r.ragdoll->GetConstraint(ci));
        if (!st) continue;
        const LimbKind k = t.parts[static_cast<std::size_t>(pi)].kind;
        // Spine stays 100% LIMP so the torso bends, twists, and tumbles like a real heavy ragdoll!
        // In CatchFall (phase 2), legs also go limp so only arms/head reach to break the fall.
        float max_torque = 0.0f;
        float part_scale = 1.0f;
        switch (k) {
        case LimbKind::UpperArm: max_torque = (phase == 2) ? 5.5f : 4.5f; break;
        case LimbKind::Forearm:  max_torque = (phase == 2) ? 2.5f : 2.2f; part_scale = r.air_contact_decay; break;
        case LimbKind::Hand:     max_torque = 0.6f; part_scale = r.air_contact_decay; break;
        case LimbKind::Head:     max_torque = (phase == 2) ? 2.0f : 0.0f; break;
        case LimbKind::Thigh:    max_torque = (phase == 1) ? 5.0f : 0.0f; break;
        case LimbKind::Calf:     max_torque = (phase == 1) ? 2.5f : 0.0f; break;
        default: break;
        }
        if (max_torque <= 0.0f) {
            st->SetSwingMotorState(JPH::EMotorState::Off);
            st->SetTwistMotorState(JPH::EMotorState::Off);
            continue;
        }
        // Euphoria per-joint stiffness jitter (±30% per joint per NPC) for organic asymmetry.
        const std::uint32_t jh = (r.air_seed ^ static_cast<std::uint32_t>(pi * 2654435761u)) & 0xFFu;
        const float jitter = 0.70f + 0.60f * (static_cast<float>(jh) / 255.0f);
        const float tone = std::clamp(base_tone * part_scale * jitter, 0.0f, 2.0f);
        const float freq = 1.5f + 1.2f * std::min(tone, 1.0f);
        for (JPH::MotorSettings* m : {&st->GetSwingMotorSettings(), &st->GetTwistMotorSettings()}) {
            m->mSpringSettings.mMode = JPH::ESpringMode::FrequencyAndDamping;
            m->mSpringSettings.mFrequency = freq;
            m->mSpringSettings.mDamping = 0.90f;
            m->SetTorqueLimit(max_torque * tone);
        }
        st->SetSwingMotorState(JPH::EMotorState::Position);
        st->SetTwistMotorState(JPH::EMotorState::Position);
    }
    r.ragdoll->DriveToPoseUsingMotors(pose);
    r.ragdoll->Activate();
}

// v0.8.3 + v0.8.6: active death (dying collapse) with randomized fall archetypes so standing kills don't always
// drop to their knees first:
//   0 = stiff-leg topple (legs hold briefly so body keels over onto back/side instead of squatting)
//   1 = spin/pivot fall (one leg catches briefly while torso twists onto shoulder/back)
//   2 = forward fold (spine goes limp immediately while legs hold briefly, folding forward over waist)
//   3 = classic knee-drop into sideways roll
//   4 = instant limp ragdoll (brief micro-hold then pure loose sprawl)
void PhysicsWorld::collapse_dead_ragdoll(ActiveRagdoll& r) {
    if (!r.collapse_active || !r.tmpl || !r.ragdoll || !r.in_world || r.mode != RagdollMode::Dead) return;
    const float age = static_cast<float>((r.dead_since >= 0.0) ? std::max(0.0, sim_time_ - r.dead_since) : 1e9);
    const float base_t = std::max(tuning_.death_collapse_time, 0.10f);
    const float str = tuning_.death_collapse_strength * r.collapse_scale;
    const int np = static_cast<int>(r.tmpl->parts.size());
    const int nc = static_cast<int>(r.ragdoll->GetConstraintCount());
    bool any_active = false;
    for (int pi = 0; pi < np; ++pi) {
        const int ci = r.tmpl->settings->GetConstraintIndexForBodyIndex(pi);
        if (ci < 0 || ci >= nc) continue;
        auto* st = static_cast<JPH::SwingTwistConstraint*>(r.ragdoll->GetConstraint(ci));
        if (!st) continue;
        const LimbKind kind = r.tmpl->parts[static_cast<std::size_t>(pi)].kind;
        int side = -1;
        const int sb = r.tmpl->parts[static_cast<std::size_t>(pi)].studio_bone;
        if (sb >= 0 && static_cast<std::size_t>(sb) < r.tmpl->bone_names_lc.size()) {
            const std::string& nm = r.tmpl->bone_names_lc[static_cast<std::size_t>(sb)];
            if (nm.find(" l ") != std::string::npos || nm.find("_l_") != std::string::npos || nm.find("left") != std::string::npos) side = 0;
            else if (nm.find(" r ") != std::string::npos || nm.find("_r_") != std::string::npos || nm.find("right") != std::string::npos) side = 1;
        }
        // Per-joint organic jitter (±30% duration & torque per NPC).
        const std::uint32_t jh = (r.collapse_seed ^ static_cast<std::uint32_t>(pi * 2654435761u)) & 0xFFu;
        const float jitter = 0.72f + 0.56f * (static_cast<float>(jh) / 255.0f);

        float dur = base_t * 0.50f;
        float start_tone = 0.50f;
        float max_torque = 10.0f;
        switch (r.collapse_style) {
        case 0: // Stiff-leg topple ("timber"): hips hold softly while body keels over onto back/side instead of squatting.
            switch (kind) {
            case LimbKind::Thigh:    dur = base_t * 0.32f; start_tone = 0.50f; max_torque = 9.5f;  break;
            case LimbKind::Calf:     dur = base_t * 0.24f; start_tone = 0.35f; max_torque = 5.0f;  break;
            case LimbKind::Spine:    dur = base_t * 0.45f; start_tone = 0.50f; max_torque = 11.0f; break;
            case LimbKind::Head:     dur = base_t * 0.35f; start_tone = 0.35f; max_torque = 3.0f;  break;
            case LimbKind::UpperArm: dur = base_t * 0.55f; start_tone = 0.40f; max_torque = 3.5f;  break;
            case LimbKind::Forearm:  dur = base_t * 0.30f; start_tone = 0.30f; max_torque = 1.0f;  break;
            case LimbKind::Hand:     dur = base_t * 0.25f; start_tone = 0.25f; max_torque = 0.3f;  break;
            default: break;
            }
            break;
        case 1: // Spin / pivot fall: strong leg holds lightly as pivot while weak leg & spine twist loose.
            switch (kind) {
            case LimbKind::Thigh:
                if (side == r.collapse_weak_side) { dur = 0.0f; start_tone = 0.0f; max_torque = 0.0f; }
                else { dur = base_t * 0.28f; start_tone = 0.45f; max_torque = 8.5f; }
                break;
            case LimbKind::Calf:
                if (side == r.collapse_weak_side) { dur = 0.0f; start_tone = 0.0f; max_torque = 0.0f; }
                else { dur = base_t * 0.20f; start_tone = 0.30f; max_torque = 4.5f; }
                break;
            case LimbKind::Spine:    dur = base_t * 0.28f; start_tone = 0.40f; max_torque = 8.0f;  break;
            case LimbKind::Head:     dur = base_t * 0.25f; start_tone = 0.30f; max_torque = 2.5f;  break;
            case LimbKind::UpperArm: dur = base_t * 0.45f; start_tone = 0.35f; max_torque = 3.0f;  break;
            case LimbKind::Forearm:  dur = base_t * 0.25f; start_tone = 0.25f; max_torque = 0.8f;  break;
            case LimbKind::Hand:     dur = base_t * 0.20f; start_tone = 0.20f; max_torque = 0.3f;  break;
            default: break;
            }
            break;
        case 2: // Forward fold / slump: spine & head go limp right away while hips catch slightly so torso pitches over waist.
            switch (kind) {
            case LimbKind::Thigh:    dur = base_t * 0.26f; start_tone = 0.45f; max_torque = 8.5f;  break;
            case LimbKind::Calf:     dur = base_t * 0.20f; start_tone = 0.30f; max_torque = 4.5f;  break;
            case LimbKind::Spine:    dur = base_t * 0.14f; start_tone = 0.25f; max_torque = 5.0f;  break;
            case LimbKind::Head:     dur = base_t * 0.12f; start_tone = 0.20f; max_torque = 2.0f;  break;
            case LimbKind::UpperArm: dur = base_t * 0.35f; start_tone = 0.30f; max_torque = 2.5f;  break;
            case LimbKind::Forearm:  dur = base_t * 0.20f; start_tone = 0.20f; max_torque = 0.7f;  break;
            case LimbKind::Hand:     dur = base_t * 0.18f; start_tone = 0.20f; max_torque = 0.25f; break;
            default: break;
            }
            break;
        case 4: // Instant limp sprawl: tiny brief hold so frame-0 transition stays smooth, then 100% loose ragdoll.
            dur = base_t * 0.14f;
            start_tone = 0.18f;
            max_torque = (kind == LimbKind::Spine) ? 4.0f : 2.0f;
            break;
        default: // 3: Classic asymmetric knee-drop into sideways roll.
            switch (kind) {
            case LimbKind::Thigh:
            case LimbKind::Calf:
                if (side == r.collapse_weak_side) { dur = 0.0f; start_tone = 0.0f; max_torque = 0.0f; }
                else { dur = base_t * 0.22f; start_tone = 0.35f; max_torque = 7.0f; }
                break;
            case LimbKind::Spine:    dur = base_t * 0.55f; start_tone = 0.55f; max_torque = 11.0f; break;
            case LimbKind::Head:     dur = base_t * 0.65f; start_tone = 0.55f; max_torque = 4.0f;  break;
            case LimbKind::UpperArm: dur = base_t * 0.85f; start_tone = 0.50f; max_torque = 4.5f;  break;
            case LimbKind::Forearm:  dur = base_t * 0.45f; start_tone = 0.40f; max_torque = 1.2f;  break;
            case LimbKind::Hand:     dur = base_t * 0.40f; start_tone = 0.35f; max_torque = 0.4f;  break;
            default: break;
            }
            break;
        }
        dur *= jitter;
        max_torque *= jitter;
        const float u = (dur > 0.01f) ? std::clamp(age / dur, 0.0f, 1.0f) : 1.0f;
        const float k = 1.0f - smootherstep01(u);
        const float tone = std::clamp(start_tone * str * k, 0.0f, 1.5f);
        if (k <= 0.0f || tone <= 0.005f) {
            st->SetSwingMotorState(JPH::EMotorState::Off);
            st->SetTwistMotorState(JPH::EMotorState::Off);
            continue;
        }
        any_active = true;
        const float freq = 1.5f + 3.0f * std::min(tone, 1.0f);
        const float torque = max_torque * tone;
        for (JPH::MotorSettings* m : {&st->GetSwingMotorSettings(), &st->GetTwistMotorSettings()}) {
            m->mSpringSettings.mMode = JPH::ESpringMode::FrequencyAndDamping;
            m->mSpringSettings.mFrequency = freq;
            m->mSpringSettings.mDamping = 1.0f;
            m->SetTorqueLimit(torque);
        }
        st->SetSwingMotorState(JPH::EMotorState::Position);
        st->SetTwistMotorState(JPH::EMotorState::Position);
    }
    if (!any_active) r.collapse_active = false;
}

// v0.8.6: Standing-still kills (especially from crouched/hunched combat idles) can fold symmetrically onto both knees/shins
// with arms bracing in front and head bowed down (~16-24 in above floor) so the body balances in a kneeling pose forever.
// A kneeling body is braced front-to-back (shins/knees/arms) but narrow side-to-side: rolling purely SIDEWAYS across the
// character's hip/shoulder axis sweeps the shins out and drops the torso naturally onto hip & shoulder every single time.
void PhysicsWorld::prevent_kneeling_balance(ActiveRagdoll& r, float dt) {
    if (!r.born_upright || r.topple_done || !r.tmpl || !r.ragdoll || !r.in_world || r.mode != RagdollMode::Dead || dt <= 0.0f) return;
    if (drag_.active && drag_.entity_index == r.entity_index) { r.topple_done = true; return; }
    const double age = (r.dead_since >= 0.0) ? std::max(0.0, sim_time_ - r.dead_since) : 1e9;
    if (age > 4.5) { r.topple_done = true; return; }
    const int np = static_cast<int>(r.tmpl->parts.size());
    if (np < 3) { r.topple_done = true; return; }

    JPH::BodyInterface& bi = physics_->GetBodyInterface();
    const JPH::RVec3 pelvis_pos = bi.GetCenterOfMassPosition(r.ragdoll->GetBodyID(0));
    float min_z = static_cast<float>(pelvis_pos.GetZ());
    int head_pi = -1;
    int top_spine_pi = 0;
    int l_hip_pi = -1, r_hip_pi = -1, l_arm_pi = -1, r_arm_pi = -1;
    for (int pi = 1; pi < np; ++pi) {
        const float pz = static_cast<float>(bi.GetCenterOfMassPosition(r.ragdoll->GetBodyID(pi)).GetZ());
        min_z = std::min(min_z, pz);
        const auto& pd = r.tmpl->parts[static_cast<std::size_t>(pi)];
        if (pd.kind == LimbKind::Head) head_pi = pi;
        else if (pd.kind == LimbKind::Spine) top_spine_pi = pi;
        if (pd.kind == LimbKind::Thigh || pd.kind == LimbKind::UpperArm) {
            const int sb = pd.studio_bone;
            if (sb >= 0 && static_cast<std::size_t>(sb) < r.tmpl->bone_names_lc.size()) {
                const std::string& nm = r.tmpl->bone_names_lc[static_cast<std::size_t>(sb)];
                const bool is_l = nm.find(" l ") != std::string::npos || nm.find("_l_") != std::string::npos || nm.find("left") != std::string::npos;
                const bool is_r = nm.find(" r ") != std::string::npos || nm.find("_r_") != std::string::npos || nm.find("right") != std::string::npos;
                if (pd.kind == LimbKind::Thigh) { if (is_l) l_hip_pi = pi; else if (is_r) r_hip_pi = pi; }
                else { if (is_l) l_arm_pi = pi; else if (is_r) r_arm_pi = pi; }
            }
        }
    }
    const int upper_pi = (head_pi >= 0) ? head_pi : top_spine_pi;
    const JPH::RVec3 upper_pos = bi.GetCenterOfMassPosition(r.ragdoll->GetBodyID(upper_pi));
    const JPH::RVec3 chest_pos = bi.GetCenterOfMassPosition(r.ragdoll->GetBodyID(top_spine_pi));
    const float pelvis_h = static_cast<float>(pelvis_pos.GetZ()) - min_z;
    const float head_h = static_cast<float>(upper_pos.GetZ()) - min_z;
    const float chest_h = static_cast<float>(chest_pos.GetZ()) - min_z;
    const float top_h = std::max(head_h, chest_h);

    const JPH::Vec3 pvel = bi.GetLinearVelocity(r.ragdoll->GetBodyID(0));
    const JPH::Vec3 svel = bi.GetLinearVelocity(r.ragdoll->GetBodyID(top_spine_pi));
    const float hspd = std::max(std::hypot(pvel.GetX(), pvel.GetY()), std::hypot(svel.GetX(), svel.GetY()));
    const float vspd = std::max(std::fabs(pvel.GetZ()), std::fabs(svel.GetZ()));

    // Only consider the body truly flat on the floor once BOTH head and chest are low AND settled.
    if (age >= 0.35 && head_h < 0.34f && chest_h < 0.32f && pelvis_h < 0.28f && hspd < 0.7f && vspd < 0.7f) {
        r.topple_done = true;
        return;
    }
    if (age < 0.22) return;
    // Detect ANY kneeling / hunched-on-knees / sitting-upright posture:
    // flat lying corpses have top_h <= 0.28 m (~11 in); kneeling corpses sit with chest/head 0.36..0.95 m above the floor.
    const bool kneeling = (top_h > 0.40f) || (top_h > 0.34f && pelvis_h > 0.16f);
    if (!kneeling) return;
    if (hspd > 0.95f || vspd > 0.95f) return; // still flying or actively tumbling fast

    // Compute the character's true SIDEWAYS (lateral) axis from L/R hips or shoulders so we roll cleanly off the knees
    // instead of pushing forward into the folded thighs and bracing arms!
    JPH::Vec3 side_dir = JPH::Vec3::sZero();
    if (l_hip_pi >= 0 && r_hip_pi >= 0) {
        const JPH::RVec3 lp = bi.GetCenterOfMassPosition(r.ragdoll->GetBodyID(l_hip_pi));
        const JPH::RVec3 rp = bi.GetCenterOfMassPosition(r.ragdoll->GetBodyID(r_hip_pi));
        side_dir = JPH::Vec3(static_cast<float>(lp.GetX() - rp.GetX()), static_cast<float>(lp.GetY() - rp.GetY()), 0.0f);
    }
    if (side_dir.LengthSq() < 0.0025f && l_arm_pi >= 0 && r_arm_pi >= 0) {
        const JPH::RVec3 lp = bi.GetCenterOfMassPosition(r.ragdoll->GetBodyID(l_arm_pi));
        const JPH::RVec3 rp = bi.GetCenterOfMassPosition(r.ragdoll->GetBodyID(r_arm_pi));
        side_dir = JPH::Vec3(static_cast<float>(lp.GetX() - rp.GetX()), static_cast<float>(lp.GetY() - rp.GetY()), 0.0f);
    }
    JPH::Vec3 dir = r.topple_dir;
    dir.SetZ(0.0f);
    const float slen = side_dir.Length();
    if (std::isfinite(slen) && slen > 0.05f) {
        side_dir /= slen;
        if (r.collapse_weak_side == 1) side_dir = -side_dir; // consistently roll toward the weak-leg side
        // Blend 85% pure sideways roll + 15% downhill torso lean (never uphill!).
        JPH::Vec3 lean(static_cast<float>(chest_pos.GetX() - pelvis_pos.GetX()),
                       static_cast<float>(chest_pos.GetY() - pelvis_pos.GetY()), 0.0f);
        const float llen = lean.Length();
        if (std::isfinite(llen) && llen > 0.04f) {
            lean /= llen;
            dir = (side_dir * 0.88f + lean * 0.25f).Normalized();
        } else {
            dir = side_dir;
        }
    } else if (!std::isfinite(dir.Length()) || dir.Length() < 0.1f) {
        dir = JPH::Vec3(1.0f, 0.0f, 0.0f);
    } else {
        dir = dir.Normalized();
    }

    // Prefer the two sideways directions first when avoiding walls, then forward/back.
    if (!world_body_id_.IsInvalid()) {
        class WorldOnly final : public JPH::ObjectLayerFilter {
        public:
            bool ShouldCollide(JPH::ObjectLayer l) const override { return l == Layers::NON_MOVING; }
        } world_filter;
        const JPH::Vec3 candidates[4] = {
            dir,
            -dir,
            JPH::Vec3(-dir.GetY(), dir.GetX(), 0.0f),
            JPH::Vec3(dir.GetY(), -dir.GetX(), 0.0f)
        };
        bool found_open = false;
        JPH::RayCastSettings rs;
        rs.mTreatConvexAsSolid = false;
        for (int c = 0; c < 4; ++c) {
            JPH::ClosestHitCollisionCollector<JPH::CastRayCollector> col;
            physics_->GetNarrowPhaseQuery().CastRay(JPH::RRayCast(chest_pos, candidates[c] * 0.42f), rs, col,
                                                    JPH::BroadPhaseLayerFilter(), world_filter);
            if (!col.HadHit()) {
                dir = candidates[c];
                r.topple_dir = dir;
                found_open = true;
                break;
            }
        }
        if (!found_open) return; // wedged in a tight corner/alcove: leave supported by walls
    }

    r.ragdoll->Activate();
    const JPH::BodyLockInterface& li = physics_->GetBodyLockInterface();
    const float mass_scale = std::clamp(tuning_.ragdoll.mass_scale, 0.2f, 5.0f);
    auto part_mass = [&](int pi) -> float {
        float m = r.tmpl->parts[static_cast<std::size_t>(pi)].mass_kg * mass_scale;
        JPH::BodyLockRead lock(li, r.ragdoll->GetBodyID(pi));
        if (lock.Succeeded() && lock.GetBody().IsDynamic()) {
            const float inv = lock.GetBody().GetMotionProperties()->GetInverseMass();
            if (inv > 0.0f) m = 1.0f / inv;
        }
        return std::max(m, 0.5f);
    };

    // Smooth sideways roll: torso/head/pelvis roll off the knees while floor friction pivots the shins naturally
    // (no opposite kick on thighs/calves so knee flexion limits are never strained).
    for (int pi = 0; pi < np; ++pi) {
        const LimbKind k = r.tmpl->parts[static_cast<std::size_t>(pi)].kind;
        float accel = 0.0f;
        if (k == LimbKind::Spine || k == LimbKind::Head) accel = 9.5f;
        else if (k == LimbKind::Pelvis) accel = 4.5f;
        else if (k == LimbKind::UpperArm) accel = 2.5f;
        else continue;
        const JPH::BodyID bid = r.ragdoll->GetBodyID(pi);
        bi.AddImpulse(bid, dir * (accel * part_mass(pi) * dt));
    }
}

// v0.8.6: Calm post-drag settling damper so a body dropped after dragging lands heavily and stops without twitching.
void PhysicsWorld::settle_post_drag(ActiveRagdoll& r, float dt) {
    if (!r.tmpl || !r.ragdoll || !r.in_world || r.mode != RagdollMode::Dead || dt <= 0.0f) return;
    if (drag_.active && drag_.entity_index == r.entity_index) return;
    const double since = sim_time_ - r.drag_released_at;
    if (since < 0.0 || since > 0.85) return;
    const float fade = 1.0f - static_cast<float>(since / 0.85);
    const float ang_damp = std::exp(-4.5f * fade * dt);
    const float lin_damp = std::exp(-2.8f * fade * dt);
    JPH::BodyInterface& bi = physics_->GetBodyInterface();
    const int np = static_cast<int>(r.tmpl->parts.size());
    for (int pi = 0; pi < np; ++pi) {
        const JPH::BodyID bid = r.ragdoll->GetBodyID(pi);
        if (!bi.IsActive(bid)) continue;
        JPH::Vec3 v = bi.GetLinearVelocity(bid);
        JPH::Vec3 w = bi.GetAngularVelocity(bid);
        const float hspd = std::hypot(v.GetX(), v.GetY());
        if (std::isfinite(hspd) && hspd < 1.2f) {
            v.SetX(v.GetX() * lin_damp);
            v.SetY(v.GetY() * lin_damp);
            if (v.GetZ() > 0.0f && v.GetZ() < 1.0f) v.SetZ(v.GetZ() * lin_damp); // never slow gravity downward
        }
        if (std::isfinite(w.LengthSq())) w *= ang_damp;
        bi.SetLinearAndAngularVelocity(bid, v, w);
    }
}

// v0.7.1: a dead body's back and neck sag back towards the model's straight rest pose. Jolt's joint friction (up to 4.5 N*m
// on the back, 2.5 on the neck) held any bend the fall left: a 5 kg head whose centre lies ~9 cm from the neck joint pulls
// with at most 5 * 9.81 * 0.09 = 4.4 N*m, and with 2.5 N*m of friction it stays tucked whenever it is bent more than ~55 deg
// from flat; lying on the side gravity pulls not at all. A soft position motor (it replaces the friction on these joints)
// pulls towards the rest pose with a capped torque: gravity, the floor and a wall still win (a body slumped against a wall
// stays slumped), but once the body is moved free it straightens out. Faded in after the fall so the death drop stays limp.
void PhysicsWorld::relax_dead_trunk(ActiveRagdoll& r) {
    if (!r.tmpl || !r.ragdoll || !r.in_world || r.mode != RagdollMode::Dead) return;
    const float strength = std::clamp(tuning_.ragdoll.trunk_relax, 0.0f, 3.0f);
    const double age = (r.dead_since >= 0.0) ? sim_time_ - r.dead_since : 1e9;
    // Wait until active-death trunk collapse finishes before fading trunk relaxation in, so the two never fight.
    const double relax_delay = 0.15 + static_cast<double>(r.collapse_trunk_end);
    const float raw_fade = std::clamp(static_cast<float>((age - relax_delay) / 0.5), 0.0f, 1.0f);
    const bool being_dragged = drag_.active && r.entity_index == drag_.entity_index;
    float drag_scale = 1.0f;
    if (being_dragged) {
        drag_scale = 0.0f; // limp while carried so trunk motor never fights the drag spring
    } else {
        const double since_drag = sim_time_ - r.drag_released_at;
        if (since_drag >= 0.0 && since_drag < 2.0) {
            // Stay calm while settling after a drop, then ramp relax torque in smoothly (zero twitch/snap on release).
            drag_scale = smootherstep01(std::clamp(static_cast<float>((since_drag - 0.6) / 1.4), 0.0f, 1.0f));
        }
    }
    // Never prop a kneeling/upright standing death straight with trunk_relax before it has tipped onto the floor!
    const bool still_upright = r.born_upright && !r.topple_done && age < 4.5;
    const float fade = still_upright ? 0.0f : (raw_fade * strength * drag_scale);
    r.relax_fade = (strength > 0.0f && !still_upright) ? raw_fade : 0.0f;
    // v0.8.0: the fingers let go over ~0.9 s once the body is dead (the amount is in the template's relaxed poses).
    r.finger_fade = r.tmpl->fingers.empty() ? 0.0f : std::clamp(static_cast<float>((age - 0.10) / 0.9), 0.0f, 1.0f);
    if (fade <= 0.0f && !r.relax_on) return;
    // The body would go to sleep 0.6 s after landing or after being pushed away from a wall, often before the back and
    // neck finish straightening: keep awake briefly after death, a player push, or a shot, then let it sleep normally.
    // Never force awake after a drag release: let dropped bodies go to sleep peacefully once they settle.
    const bool recent_drag = (sim_time_ - r.drag_released_at) < 3.0;
    const bool keep_awake = !recent_drag && (age < 2.0 || (sim_time_ - r.last_nudge) < 1.8 || (sim_time_ - r.last_hit) < 1.8);
    if (fade > 0.0f && keep_awake) r.ragdoll->Activate();
    const int np = static_cast<int>(r.tmpl->parts.size());
    for (int pi = 0; pi < np; ++pi) {
        const auto& pd = r.tmpl->parts[static_cast<std::size_t>(pi)];
        if (!pd.relax) continue;
        const int ci = r.tmpl->settings->GetConstraintIndexForBodyIndex(pi);
        if (ci < 0 || ci >= static_cast<int>(r.ragdoll->GetConstraintCount())) continue;
        auto* st = static_cast<JPH::SwingTwistConstraint*>(r.ragdoll->GetConstraint(ci));
        if (!st) continue;
        if (fade <= 0.0f) {
            st->SetSwingMotorState(JPH::EMotorState::Off);
            st->SetTwistMotorState(JPH::EMotorState::Off);
            continue;
        }
        const float torque = (pd.kind == LimbKind::Head ? 5.5f : 26.0f) * fade;
        for (JPH::MotorSettings* m : {&st->GetSwingMotorSettings(), &st->GetTwistMotorSettings()}) {
            m->mSpringSettings.mFrequency = 2.0f;
            m->mSpringSettings.mDamping = 1.0f;
            m->SetTorqueLimit(torque);
        }
        st->SetSwingMotorState(JPH::EMotorState::Position);
        st->SetTwistMotorState(JPH::EMotorState::Position);
        st->SetTargetOrientationCS(JPH::Quat::sIdentity()); // the frames are centred on the rest pose
    }
    r.relax_on = fade > 0.0f;
}

// Read the game's animation out of the bone array. Only bones the game built in this pass are animation; a bone built now
// on a parent we overwrote earlier in the frame sits on our parent, so its offset from the array's parent is what counts.
void PhysicsWorld::update_anim_pose(
    ActiveRagdoll& r, const float* bones, int bone_count, const std::uint32_t* computed_bits, double now_seconds)
{
    if (!r.tmpl || !bones) return;
    const int total = r.tmpl->total_studio_bones;
    const int nb = std::min(bone_count, total);
    if (static_cast<int>(r.anim_local.size()) != total) {
        r.anim_local.assign(static_cast<std::size_t>(total), BoneTRS{});
    }
    r.anim_world.resize(static_cast<std::size_t>(total));
    for (int b = 0; b < nb; ++b) {
        if (computed_bits && ((computed_bits[b >> 5] >> (b & 31)) & 1u) == 0) continue;
        const int par = r.tmpl->studio_parent[static_cast<std::size_t>(b)];
        const BoneTRS w = trs_from_mat3x4(bones + b * 12);
        r.anim_local[static_cast<std::size_t>(b)] =
            (par >= 0 && par < b) ? trs_local(trs_from_mat3x4(bones + par * 12), w) : w;
    }
    for (int b = 0; b < total; ++b) {
        const int par = r.tmpl->studio_parent[static_cast<std::size_t>(b)];
        r.anim_world[static_cast<std::size_t>(b)] = (par >= 0 && par < b)
            ? trs_apply(r.anim_world[static_cast<std::size_t>(par)], r.anim_local[static_cast<std::size_t>(b)])
            : r.anim_local[static_cast<std::size_t>(b)];
    }

    // Track the animated pelvis and trunk for follow_knockback.
    if (r.tmpl->parts.empty()) return;
    const int sb0 = r.tmpl->parts[0].studio_bone;
    if (sb0 < 0 || sb0 >= nb) return;
    const JPH::Vec3 root = r.anim_world[static_cast<std::size_t>(sb0)].pos * kSourceToJolt;
    const int torso_sb = r.tmpl->parts[static_cast<std::size_t>(torso_part(*r.tmpl))].studio_bone;
    r.anim_torso_rot = r.anim_world[static_cast<std::size_t>(torso_sb)].rot;
    const double dt = now_seconds - r.anim_root_time;
    if (r.anim_root_time < 0.0 || dt > 0.25) {
        r.anim_root_vel = JPH::Vec3::sZero();
    } else if (dt > 1e-4) {
        const JPH::Vec3 v = (root - r.anim_root_pos) / static_cast<float>(dt);
        if (std::isfinite(v.LengthSq()) && v.Length() < 25.0f) {
            r.anim_root_vel = r.anim_root_vel + (v - r.anim_root_vel) * 0.5f;
            // Came to rest after the launch (the first moments may still show the pose before it: the client draws
            // entities about 0.1 s late).
            if (r.anim_root_vel.Length() < 0.6f) r.anim_still += static_cast<float>(dt); else r.anim_still = 0.0f;
            if (r.mode == RagdollMode::Knockback && r.anim_still > 0.12f &&
                r.mode_start_time >= 0.0 && now_seconds - r.mode_start_time > 0.40) {
                r.kb_grounded = true;
            }
        } else {
            r.anim_root_vel = JPH::Vec3::sZero(); // teleported
        }
    } else {
        return; // another pass in the same frame
    }
    r.anim_root_pos = root;
    r.anim_root_time = now_seconds;
}

void PhysicsWorld::apply_hit_impulse(const ActiveRagdoll& r, const KillEvent& ev, float scale_override) {
    if (!r.tmpl || !r.ragdoll || !physics_) return;
    const float effective_scale = tuning_.impulse_scale * std::clamp(ev.impulse_mult, 0.0f, 8.0f) * scale_override;
    if (effective_scale <= 0.0f) return;

    JPH::Vec3 f_src(ev.force[0], ev.force[1], ev.force[2]);
    const float f_len = f_src.Length();
    if (f_len <= 1e-3f) return;

    const int np = static_cast<int>(r.tmpl->parts.size());
    if (np <= 0) return;

    JPH::BodyInterface& bi = physics_->GetBodyInterface();

    const HitKind hk = static_cast<HitKind>(ev.hit_kind);
    // Source damage force can be huge (hundreds to thousands); normalize and scale to sensible impulse (N*s). A bump
    // (v0.7.0) carries its impulse itself, in N*s, in `damage`.
    const float mag = (hk == HitKind::Bump)
        ? std::clamp(ev.damage, 0.0f, 200.0f) * tuning_.impulse_scale * std::clamp(ev.impulse_mult, 0.0f, 8.0f)
        : std::clamp(std::sqrt(f_len) * 3.5f + ev.damage * 0.4f, 15.0f, 180.0f) * effective_scale;
    if (!(mag > 0.0f)) return;
    JPH::Vec3 dir = f_src / f_len;

    // Add subtle upward lift for heavy impacts (shotgun/blast/Potence/knockback) so bodies clear floor friction.
    float lift = tuning_.upward_lift;
    if (r.mode == RagdollMode::Knockback || hk == HitKind::Shotgun || hk == HitKind::Blast || hk == HitKind::Potence) {
        lift *= 1.5f;
    }
    if (lift > 0.0f && dir.GetZ() < lift) {
        dir.SetZ(std::min(0.45f, dir.GetZ() + lift));
        dir = dir.Normalized();
    }

    const JPH::Vec3 total_impulse = dir * mag;
    const JPH::RVec3 hit_jolt = source_pos_to_jolt(ev.hit_pos);

    // Find limb closest to hit_pos (or spine/pelvis if hit_pos is 0,0,0).
    int target_pi = -1;
    int torso_pi = -1;
    for (int pi = 0; pi < np; ++pi) {
        const auto k = r.tmpl->parts[static_cast<std::size_t>(pi)].kind;
        if (k == LimbKind::Hand) continue;
        if (target_pi < 0) target_pi = pi;
        if (k == LimbKind::Spine && torso_pi < 0) torso_pi = pi;
    }
    if (target_pi < 0) return;
    if (torso_pi < 0) torso_pi = target_pi;

    if (hit_jolt.LengthSq() > 1e-4f) {
        float best_d2 = 1e30f;
        for (int pi = 0; pi < np; ++pi) {
            const auto k = r.tmpl->parts[static_cast<std::size_t>(pi)].kind;
            // Drive the forearm rather than dumping 65% of a killing blow onto a 1.4 kg hand (which clamps away momentum and whips the wrist).
            if (k == LimbKind::Hand) continue;
            const JPH::RVec3 p = bi.GetPosition(r.ragdoll->GetBodyID(pi));
            const float d2 = JPH::Vec3(p - hit_jolt).LengthSq();
            if (d2 < best_d2) { best_d2 = d2; target_pi = pi; }
        }
    }

    const JPH::Vec3 target_v0 = bi.GetLinearVelocity(r.ragdoll->GetBodyID(target_pi));
    if (target_pi == torso_pi || np == 1) {
        bi.AddImpulse(r.ragdoll->GetBodyID(target_pi), total_impulse);
    } else {
        const float limb_w = tuning_.limb_share;
        bi.AddImpulse(r.ragdoll->GetBodyID(target_pi), total_impulse * limb_w);
        bi.AddImpulse(r.ragdoll->GetBodyID(torso_pi), total_impulse * (1.0f - limb_w));
    }

    // v0.8.4: Euphoria-style horizontal shockSpin + per-limb angular variation on living knockbacks so two NPCs hit by
    // the exact same punch spin, twist, and flail into distinct organic poses instead of flying as identical clones
    // (leaves v0.8.3 standing/blast death falls untouched).
    if (np >= 4 && r.mode == RagdollMode::Knockback) {
        auto rand_sym = [&]() -> float { return static_cast<float>(next_random() & 0xFFFFu) / 32767.5f - 1.0f; };
        const JPH::Vec3 horiz(dir.GetX(), dir.GetY(), 0.0f);
        const JPH::Vec3 side_raw = (horiz.LengthSq() > 1e-4f) ? JPH::Vec3(-horiz.GetY(), horiz.GetX(), 0.0f).Normalized() : JPH::Vec3::sAxisY();
        const float spin_sign = (rand_sym() >= 0.0f) ? 1.0f : -1.0f;
        const float spin_mag = std::clamp(mag * 0.12f, 4.0f, 14.0f) * (0.65f + 0.55f * std::fabs(rand_sym()));
        // Paired horizontal counter-impulse (upper chest vs pelvis) for natural off-axis twist without cartoonish front-flips.
        const JPH::Vec3 couple = side_raw * (spin_sign * spin_mag);
        bi.AddImpulse(r.ragdoll->GetBodyID(torso_pi), couple);
        bi.AddImpulse(r.ragdoll->GetBodyID(0), -couple * 0.85f);
        // Angular-velocity variation on limbs (zero joint-anchor separation) so arms, legs, and head diverge naturally.
        for (int pi = 1; pi < np; ++pi) {
            const LimbKind lk = r.tmpl->parts[static_cast<std::size_t>(pi)].kind;
            if (lk != LimbKind::UpperArm && lk != LimbKind::Forearm && lk != LimbKind::Thigh && lk != LimbKind::Calf && lk != LimbKind::Head) {
                continue;
            }
            const float w_scale = (lk == LimbKind::UpperArm || lk == LimbKind::Forearm) ? 2.6f : 1.6f;
            const JPH::BodyID bid = r.ragdoll->GetBodyID(pi);
            const JPH::Vec3 dw(rand_sym() * w_scale, rand_sym() * w_scale, rand_sym() * w_scale);
            bi.SetAngularVelocity(bid, bi.GetAngularVelocity(bid) + dw);
        }
    }

    // Clamp post-impulse velocities.
    const float max_spd = tuning_.max_initial_speed;
    const float max_spd_sq = max_spd * max_spd;
    for (int pi = 0; pi < np; ++pi) {
        const JPH::BodyID bid = r.ragdoll->GetBodyID(pi);
        JPH::Vec3 v = bi.GetLinearVelocity(bid);
        const float v2 = v.LengthSq();
        if (!std::isfinite(v2)) {
            bi.SetLinearVelocity(bid, JPH::Vec3::sZero());
        } else if (v2 > max_spd_sq) {
            bi.SetLinearVelocity(bid, v * (max_spd / std::sqrt(v2)));
        }
    }
    // Carry any simulated Hand along with a struck Forearm so a high-speed killing blow never yanks the wrist apart on step 1.
    if (r.tmpl->parts[static_cast<std::size_t>(target_pi)].kind == LimbKind::Forearm) {
        const JPH::Vec3 dv = bi.GetLinearVelocity(r.ragdoll->GetBodyID(target_pi)) - target_v0;
        if (std::isfinite(dv.LengthSq())) {
            for (int pi = 0; pi < np; ++pi) {
                const auto& pd = r.tmpl->parts[static_cast<std::size_t>(pi)];
                if (pd.kind == LimbKind::Hand && pd.parent_part == target_pi) {
                    const JPH::BodyID hbid = r.ragdoll->GetBodyID(pi);
                    JPH::Vec3 hv = bi.GetLinearVelocity(hbid) + dv;
                    const float hv2 = hv.LengthSq();
                    if (hv2 > max_spd_sq) hv *= max_spd / std::sqrt(hv2);
                    bi.SetLinearVelocity(hbid, hv);
                }
            }
        }
    }
}

void PhysicsWorld::instantiate_ragdoll_with_template(
    const KillEvent& ev,
    void* client_entity,
    const void* studio_hdr,
    std::shared_ptr<const RagdollTemplate> tmpl,
    const float* bones,
    int bone_count,
    double now_seconds,
    RagdollMode mode,
    KnockbackKind kind,
    const std::uint32_t* computed_bits,
    bool allow_collapse)
{
    if (!tmpl || !tmpl->settings) return;

    while (static_cast<int>(ragdolls_.size()) >= max_ragdolls_) {
        evict_oldest_ragdoll();
    }

    const JPH::CollisionGroup::GroupID gid = next_group_id_++;
    JPH::Ref<JPH::Ragdoll> ragdoll = tmpl->settings->CreateRagdoll(gid, static_cast<JPH::uint64>(ev.entity_index), physics_.get());
    if (!ragdoll) return;

    const int np = static_cast<int>(tmpl->parts.size());
    const int nb = std::min(bone_count, tmpl->total_studio_bones);

    // Seed each simulated body with its live animated world transform.
    std::vector<JPH::RVec3> cur_pos(static_cast<std::size_t>(np));
    std::vector<JPH::Quat> cur_rot(static_cast<std::size_t>(np));
    JPH::BodyInterface& bi = physics_->GetBodyInterface();

    for (int pi = 0; pi < np; ++pi) {
        const int sb = tmpl->parts[static_cast<std::size_t>(pi)].studio_bone;
        source_mat3x4_to_jolt(bones + sb * 12, cur_pos[static_cast<std::size_t>(pi)], cur_rot[static_cast<std::size_t>(pi)]);
        const JPH::BodyID bid = ragdoll->GetBodyID(pi);
        bi.SetPositionAndRotation(bid, cur_pos[static_cast<std::size_t>(pi)], cur_rot[static_cast<std::size_t>(pi)], JPH::EActivation::DontActivate);
    }

    ragdoll->AddToPhysicsSystem(JPH::EActivation::Activate);

    // Seed initial linear + angular velocities from the 2-frame pose history if available.
    {
        auto hist_it = pose_history_.find(ev.entity_index);
        if (hist_it != pose_history_.end()) {
            // `bones` is the pose now; measure against the last remembered pose with the time that really passed.
            const PoseSnapshot* old = &hist_it->second.curr;
            if (now_seconds - old->time < 0.004) old = &hist_it->second.prev;
            const double dt = now_seconds - old->time;
            if (old->bone_count >= nb && dt > 0.0) {
                for (int pi = 0; pi < np; ++pi) {
                    const int sb = tmpl->parts[static_cast<std::size_t>(pi)].studio_bone;
                    JPH::RVec3 p0; JPH::Quat r0;
                    source_mat3x4_to_jolt(old->matrices.data() + sb * 12, p0, r0);
                    JPH::Vec3 lv, av;
                    compute_pose_velocity(p0, r0, cur_pos[static_cast<std::size_t>(pi)], cur_rot[static_cast<std::size_t>(pi)],
                                          static_cast<float>(dt), lv, av);
                    bi.SetLinearAndAngularVelocity(ragdoll->GetBodyID(pi), lv, av);
                }
            }
        }
    }

    // Capture local transforms of non-simulated bones relative to their anchor simulated part.
    ActiveRagdoll inst;
    inst.entity_index = ev.entity_index;
    inst.entity_handle = ev.entity_handle;
    inst.client_entity = client_entity;
    inst.tmpl = std::move(tmpl);
    inst.ragdoll = ragdoll;
    inst.spawn_time = now_seconds;
    inst.mode_start_time = now_seconds;
    inst.blend_start_weight = 1.0f;
    inst.end_requested = false;
    inst.mode = mode;
    inst.group_id = gid;
    inst.prev_pos = cur_pos;
    inst.prev_rot = cur_rot;
    inst.last_seen = now_seconds;
    inst.shown_weight = 1.0f;
    inst.kb_kind = kind;
    inst.dead_since = (mode == RagdollMode::Dead) ? sim_time_ : -1.0;
    const int total = inst.tmpl->total_studio_bones;
    inst.child_local.assign(static_cast<std::size_t>(total), BoneTRS{});

    // v0.7.2: every bone as the game animates it now. Simulated parts from the array (their bodies start there); every other
    // bone from its parent and the offset the game last really built for it (see PoseHistory::built). v0.7.1 read every
    // passive bone straight from the array, where the bones this pass did not build hold an older frame's matrix: fingers
    // and toes of a model last drawn at low detail were seconds stale and stretched the palm and the shoe for good.
    std::vector<BoneTRS> spawn_local;
    resolve_spawn_locals(*inst.tmpl, ev.entity_index, ev.entity_handle, studio_hdr, bones, bone_count, computed_bits, spawn_local);
    std::vector<BoneTRS> spawn_world(static_cast<std::size_t>(total));
    for (int b = 0; b < total; ++b) {
        const std::size_t ub = static_cast<std::size_t>(b);
        const int par = inst.tmpl->studio_parent[ub];
        if (inst.tmpl->bone_to_part[ub] >= 0 && b < nb) {
            spawn_world[ub] = trs_from_mat3x4(bones + b * 12);
        } else {
            spawn_world[ub] = (par >= 0 && par < b) ? trs_apply(spawn_world[static_cast<std::size_t>(par)], spawn_local[ub]) : spawn_local[ub];
        }
    }
    for (int b = 0; b < total; ++b) {
        const std::size_t ub = static_cast<std::size_t>(b);
        BoneTRS& cl = inst.child_local[ub];
        if (inst.tmpl->bone_to_part[ub] >= 0) {
            cl.scale = spawn_world[ub].scale; // simulated bones: keep the model's scale
            continue;
        }
        const int anchor_pi = inst.tmpl->bone_anchor_part[ub];
        const int anchor_sb = inst.tmpl->parts[static_cast<std::size_t>(anchor_pi)].studio_bone;
        cl = trs_local(spawn_world[static_cast<std::size_t>(anchor_sb)], spawn_world[ub]);
    }
    inst.helper_rel0.clear();
    for (const LimbHelperBone& h : inst.tmpl->limb_helpers) {
        const int psb = inst.tmpl->parts[static_cast<std::size_t>(h.parent_part)].studio_bone;
        const int csb = inst.tmpl->parts[static_cast<std::size_t>(h.child_part)].studio_bone;
        inst.helper_rel0.push_back(
            (spawn_world[static_cast<std::size_t>(psb)].rot.Conjugated() * spawn_world[static_cast<std::size_t>(csb)].rot).Normalized());
    }
    inst.anim_local = spawn_local;
    update_anim_pose(inst, bones, bone_count, computed_bits, now_seconds);

    if (mode == RagdollMode::Knockback) {
        apply_hit_impulse(inst, ev, tuning_.knockback_impulse_mult);
    } else {
        apply_hit_impulse(inst, ev, 1.0f);
        // v0.8.6: detect upright or crouched living-stance kills (height >= ~28 in; lying corpses are < 20 in)
        // so standing/crouched deaths tip cleanly sideways instead of balancing in a kneeling squat.
        float min_z = static_cast<float>(cur_pos[0].GetZ());
        float max_z = min_z;
        for (int pi = 1; pi < np; ++pi) {
            const float pz = static_cast<float>(cur_pos[static_cast<std::size_t>(pi)].GetZ());
            min_z = std::min(min_z, pz);
            max_z = std::max(max_z, pz);
        }
        const bool upright = (np >= 2) && (static_cast<float>(cur_pos[0].GetZ()) - min_z) >= 0.45f; // pelvis >= ~18 in above feet
        const bool standing_or_crouched = (np >= 2) && (max_z - min_z) >= 0.70f; // >= ~27.5 in tall (never a lying body)
        inst.born_upright = standing_or_crouched;
        inst.topple_done = !standing_or_crouched;
        inst.collapse_seed = next_random() ^ static_cast<std::uint32_t>(ev.entity_index * 2654435761u) ^
                             static_cast<std::uint32_t>(ev.entity_handle * 2246822519u);
        inst.collapse_weak_side = static_cast<int>(inst.collapse_seed & 1u);
        // Weighted archetype roll: 0=stiff topple (25%), 1=spin/pivot (25%), 2=forward fold (20%),
        // 3=classic knee-drop (15%), 4=instant limp sprawl (15%).
        {
            const std::uint32_t roll = (inst.collapse_seed >> 8) % 20u;
            if (roll < 5u) inst.collapse_style = 0;
            else if (roll < 10u) inst.collapse_style = 1;
            else if (roll < 14u) inst.collapse_style = 2;
            else if (roll < 17u) inst.collapse_style = 3;
            else inst.collapse_style = 4;
        }
        if (standing_or_crouched) {
            // Compute the character's lateral (hip-to-hip) & forward axes for varied, natural death falls.
            JPH::Vec3 lat = JPH::Vec3::sZero();
            int l_hip = -1, r_hip = -1;
            for (int pi = 1; pi < np; ++pi) {
                const auto& pd = inst.tmpl->parts[static_cast<std::size_t>(pi)];
                if (pd.kind != LimbKind::Thigh) continue;
                const int sb = pd.studio_bone;
                if (sb >= 0 && static_cast<std::size_t>(sb) < inst.tmpl->bone_names_lc.size()) {
                    const std::string& nm = inst.tmpl->bone_names_lc[static_cast<std::size_t>(sb)];
                    if (nm.find(" l ") != std::string::npos || nm.find("_l_") != std::string::npos || nm.find("left") != std::string::npos) l_hip = pi;
                    else if (nm.find(" r ") != std::string::npos || nm.find("_r_") != std::string::npos || nm.find("right") != std::string::npos) r_hip = pi;
                }
            }
            if (l_hip >= 0 && r_hip >= 0) {
                lat = JPH::Vec3(static_cast<float>(cur_pos[static_cast<std::size_t>(l_hip)].GetX() - cur_pos[static_cast<std::size_t>(r_hip)].GetX()),
                                static_cast<float>(cur_pos[static_cast<std::size_t>(l_hip)].GetY() - cur_pos[static_cast<std::size_t>(r_hip)].GetY()), 0.0f);
                const float llen = lat.Length();
                if (std::isfinite(llen) && llen > 0.05f) {
                    lat /= llen;
                    if (inst.collapse_weak_side == 1) lat = -lat;
                } else {
                    lat = JPH::Vec3::sZero();
                }
            }
            // Character horizontal forward (perpendicular to hip-to-hip axis).
            const JPH::Vec3 fwd = !lat.IsNearZero()
                ? JPH::Vec3(-lat.GetY() * (inst.collapse_weak_side == 1 ? -1.0f : 1.0f),
                             lat.GetX() * (inst.collapse_weak_side == 1 ? -1.0f : 1.0f), 0.0f)
                : JPH::Vec3(1.0f, 0.0f, 0.0f);
            JPH::Vec3 hit_dir(ev.force[0], ev.force[1], 0.0f);
            const float flen = hit_dir.Length();
            const bool has_hit_dir = std::isfinite(flen) && flen > 1e-2f;
            if (has_hit_dir) hit_dir /= flen;

            JPH::Vec3 tdir = !lat.IsNearZero() ? lat : JPH::Vec3(1.0f, 0.0f, 0.0f);
            if (has_hit_dir) {
                tdir = (!lat.IsNearZero() ? (lat * 0.70f + hit_dir * 0.65f) : hit_dir).Normalized();
            } else {
                const float ang = static_cast<float>(next_random() & 0xFFFFu) * (6.2831853f / 65536.0f);
                tdir = JPH::Vec3(std::cos(ang), std::sin(ang), 0.0f);
            }
            inst.topple_dir = tdir;

            // Style-specific organic death launch variation (only when standing in a world with gravity/floor,
            // never during empty-space joint-limit unit tests; purely angular on hard hits so we never push hands
            // into walls; subtle directional velocity + angular variety on calm standing kills so they keel over
            // backward, twist/spin, fold forward, drop to knees, or sprawl limp instead of repeating one pose).
            if (!world_body_id_.IsInvalid()) {
                auto rand_sym = [&]() -> float { return static_cast<float>(next_random() & 0xFFFFu) / 32767.5f - 1.0f; };
                const JPH::Vec3 pv0 = bi.GetLinearVelocity(inst.ragdoll->GetBodyID(0));
                const float hspd0 = std::hypot(pv0.GetX(), pv0.GetY());
                const bool calm_standing = std::isfinite(hspd0) && hspd0 < 0.85f;
                const float spin_sign = (inst.collapse_weak_side == 0) ? 1.0f : -1.0f;

                // Choose style-appropriate fall direction for calm standing kills.
                JPH::Vec3 fall_dir = tdir;
                if (inst.collapse_style == 0) {
                    // Stiff topple: keel in blow direction (or backward-diagonal if zero force).
                    fall_dir = has_hit_dir ? (hit_dir * 0.85f + lat * 0.45f).Normalized()
                                           : (-fwd * 0.80f + lat * 0.55f).Normalized();
                } else if (inst.collapse_style == 2) {
                    // Forward fold: pitch forward-diagonal over the waist.
                    fall_dir = (fwd * 0.85f + lat * 0.45f).Normalized();
                }

                if (calm_standing) {
                    // Keep extra velocity away from any wall immediately adjacent to the chest.
                    class WorldOnly final : public JPH::ObjectLayerFilter {
                    public:
                        bool ShouldCollide(JPH::ObjectLayer l) const override { return l == Layers::NON_MOVING; }
                    } world_filter;
                    JPH::RayCastSettings rs;
                    rs.mTreatConvexAsSolid = false;
                    JPH::ClosestHitCollisionCollector<JPH::CastRayCollector> col;
                    physics_->GetNarrowPhaseQuery().CastRay(
                        JPH::RRayCast(cur_pos[0] + JPH::RVec3(0.0f, 0.0f, 0.35f), fall_dir * 0.65f),
                        rs, col, JPH::BroadPhaseLayerFilter(), world_filter);
                    if (col.HadHit()) fall_dir = !lat.IsNearZero() ? lat : -fall_dir;

                    const float upper_dv = (inst.collapse_style == 0) ? 1.15f
                                         : (inst.collapse_style == 2) ? 0.95f
                                         : (inst.collapse_style == 1) ? 0.75f
                                         : (inst.collapse_style == 4) ? 0.85f : 0.45f;
                    const float pelvis_dv = (inst.collapse_style == 2) ? -0.35f
                                          : (inst.collapse_style == 0) ? 0.45f : 0.20f;
                    for (int pi = 0; pi < np; ++pi) {
                        const LimbKind lk = inst.tmpl->parts[static_cast<std::size_t>(pi)].kind;
                        float dv = 0.0f;
                        if (lk == LimbKind::Spine || lk == LimbKind::Head) dv = upper_dv;
                        else if (lk == LimbKind::Pelvis) dv = pelvis_dv;
                        else if (lk == LimbKind::UpperArm) dv = upper_dv * 0.55f;
                        else continue;
                        const JPH::BodyID bid = inst.ragdoll->GetBodyID(pi);
                        bi.SetLinearVelocity(bid, bi.GetLinearVelocity(bid) + fall_dir * dv);
                    }
                }

                // Angular variety (zero COM push -> safe near walls!) so arms, head, and torso diverge organically every kill.
                const float yaw_spin = (inst.collapse_style == 1)
                    ? spin_sign * (1.8f + 1.0f * std::fabs(rand_sym()))
                    : spin_sign * (0.4f + 0.7f * std::fabs(rand_sym()));
                for (int pi = 0; pi < np; ++pi) {
                    const LimbKind lk = inst.tmpl->parts[static_cast<std::size_t>(pi)].kind;
                    if (lk == LimbKind::Hand) continue;
                    const JPH::BodyID bid = inst.ragdoll->GetBodyID(pi);
                    JPH::Vec3 dw = JPH::Vec3::sZero();
                    if (lk == LimbKind::Spine || lk == LimbKind::Pelvis) {
                        dw = JPH::Vec3(rand_sym() * 0.5f, rand_sym() * 0.5f, yaw_spin * (lk == LimbKind::Spine ? 1.0f : 0.65f));
                    } else if (lk == LimbKind::UpperArm) {
                        dw = JPH::Vec3(rand_sym() * 1.6f, rand_sym() * 1.6f, rand_sym() * 1.8f);
                    } else if (lk == LimbKind::Head) {
                        dw = JPH::Vec3(rand_sym() * 1.2f, rand_sym() * 1.2f, rand_sym() * 1.4f);
                    } else {
                        continue;
                    }
                    bi.SetAngularVelocity(bid, bi.GetAngularVelocity(bid) + dw);
                }
            }
        }
        // v0.8.3: active death (dying collapse) on upright kills — capture the death-frame pose into the motors and
        // decay tone by group (legs -> spine/head -> arms). Skip already-prone/lying bodies and mid-knockback deaths.
        if (allow_collapse && tuning_.death_collapse && tuning_.death_collapse_strength > 0.0f && upright) {
            const HitKind hk = static_cast<HitKind>(ev.hit_kind);
            float kscale = 1.0f;
            if (hk == HitKind::Blast || hk == HitKind::Potence) kscale = 0.25f;
            else if (hk == HitKind::Shotgun) kscale = 0.55f;
            JPH::SkeletonPose death_pose;
            death_pose.SetSkeleton(inst.tmpl->settings->GetSkeleton());
            death_pose.SetRootOffset(JPH::RVec3::sZero());
            for (int pi = 0; pi < np; ++pi) {
                death_pose.GetJointMatrix(pi) = JPH::Mat44::sRotationTranslation(
                    cur_rot[static_cast<std::size_t>(pi)], JPH::Vec3(cur_pos[static_cast<std::size_t>(pi)]));
            }
            death_pose.CalculateJointStates();
            inst.ragdoll->DriveToPoseUsingMotors(death_pose);
            inst.collapse_active = true;
            inst.collapse_scale = kscale;
            inst.collapse_trunk_end = tuning_.death_collapse_time;
            collapse_dead_ragdoll(inst);
        }
    }

    update_ragdoll_bounds(inst);
    ragdolls_.push_back(std::move(inst));
    if (mode == RagdollMode::Dead) {
        pose_history_.erase(ev.entity_index);
    }
}

void PhysicsWorld::instantiate_ragdoll(
    const KillEvent& ev,
    void* client_entity,
    const void* studio_hdr,
    const float* bones,
    int bone_count,
    double now_seconds,
    RagdollMode mode,
    KnockbackKind kind,
    const std::uint32_t* computed_bits)
{
    auto tmpl = templates_.get_or_build(studio_hdr, bones, bone_count, tuning_.ragdoll);
    instantiate_ragdoll_with_template(ev, client_entity, studio_hdr, std::move(tmpl), bones, bone_count, now_seconds, mode, kind, computed_bits);
}

// v0.7.2: per studio bone, its transform relative to its parent as the game animates it at the moment a body is made:
// built in this pass -> the array; built earlier (while the NPC was watched) -> that offset; never built -> the model's
// rest pose. A sanity guard rejects stale/corrupted passive bone offsets whose length diverges far from the model's rest
// length or whose scale is degenerate (e.g. zero-initialized unbuilt matrices).
void PhysicsWorld::resolve_spawn_locals(const RagdollTemplate& t, std::int32_t entity_index, std::uint32_t entity_handle,
                                        const void* studio_hdr, const float* bones, int bone_count,
                                        const std::uint32_t* computed_bits, std::vector<BoneTRS>& local) const {
    const int total = t.total_studio_bones;
    const int nb = std::min(bone_count, total);
    local.assign(static_cast<std::size_t>(total), BoneTRS{});
    const PoseHistory* hist = nullptr;
    const auto hit = pose_history_.find(entity_index);
    if (hit != pose_history_.end() && static_cast<int>(hit->second.built_ok.size()) >= nb) {
        const bool handle_ok = (entity_handle == 0xFFFFFFFFu || hit->second.entity_handle == 0xFFFFFFFFu ||
                                hit->second.entity_handle == entity_handle);
        const bool hdr_ok = (!studio_hdr || !hit->second.studio_hdr || hit->second.studio_hdr == studio_hdr);
        if (handle_ok && hdr_ok) hist = &hit->second;
    }
    auto sanitize_scale = [](JPH::Vec3 s) {
        const float sx = (std::isfinite(s.GetX()) && s.GetX() > 0.05f && s.GetX() < 10.0f) ? s.GetX() : 1.0f;
        const float sy = (std::isfinite(s.GetY()) && s.GetY() > 0.05f && s.GetY() < 10.0f) ? s.GetY() : 1.0f;
        const float sz = (std::isfinite(s.GetZ()) && s.GetZ() > 0.05f && s.GetZ() < 10.0f) ? s.GetZ() : 1.0f;
        return JPH::Vec3(sx, sy, sz);
    };
    auto valid_scale = [](JPH::Vec3 s) {
        return std::isfinite(s.GetX()) && std::isfinite(s.GetY()) && std::isfinite(s.GetZ()) &&
               s.GetX() > 0.05f && s.GetX() < 10.0f &&
               s.GetY() > 0.05f && s.GetY() < 10.0f &&
               s.GetZ() > 0.05f && s.GetZ() < 10.0f;
    };
    std::vector<BoneTRS> world(static_cast<std::size_t>(total));
    for (int b = 0; b < total; ++b) {
        const std::size_t ub = static_cast<std::size_t>(b);
        const int par = t.studio_parent[ub];
        const bool has_par = par >= 0 && par < b;
        const bool bit_b = b < nb && (!computed_bits || ((computed_bits[b >> 5] >> (b & 31)) & 1u) != 0);
        const bool bit_p = !has_par || (par < nb && (!computed_bits || ((computed_bits[par >> 5] >> (par & 31)) & 1u) != 0));
        const bool built = bit_b && bit_p;
        const bool have_rest = has_par && ub < t.has_rest_local.size() && t.has_rest_local[ub];
        const BoneTRS pw = has_par ? world[static_cast<std::size_t>(par)] : BoneTRS{};
        const JPH::Vec3 ps = sanitize_scale(pw.scale);
        const float avg_s = (ps.GetX() + ps.GetY() + ps.GetZ()) / 3.0f;
        auto make_rest = [&]() {
            BoneTRS r;
            r.pos = JPH::Vec3(t.rest_local_pos[ub * 3], t.rest_local_pos[ub * 3 + 1], t.rest_local_pos[ub * 3 + 2]) * avg_s;
            r.rot = JPH::Quat(t.rest_local_rot[ub * 4], t.rest_local_rot[ub * 4 + 1], t.rest_local_rot[ub * 4 + 2],
                              t.rest_local_rot[ub * 4 + 3]).Normalized();
            r.scale = ps;
            return r;
        };

        BoneTRS& l = local[ub];
        if (built) {
            const BoneTRS w = trs_from_mat3x4(bones + b * 12);
            l = has_par ? trs_local(trs_from_mat3x4(bones + par * 12), w) : w;
        } else if (hist && hist->built_ok[ub]) {
            const float* m = hist->built.data() + ub * 24;
            const BoneTRS w = trs_from_mat3x4(m);
            l = has_par ? trs_local(trs_from_mat3x4(m + 12), w) : w;
        } else if (have_rest) {
            l = make_rest();
        } else if (b < nb) {
            const BoneTRS w = trs_from_mat3x4(bones + b * 12);
            l = has_par ? trs_local(trs_from_mat3x4(bones + par * 12), w) : w;
        }

        // Guard passive child bones against stale/zero matrices that somehow bypassed computed_bits.
        if (have_rest && t.bone_to_part[ub] < 0) {
            const float rest_len = JPH::Vec3(t.rest_local_pos[ub * 3], t.rest_local_pos[ub * 3 + 1], t.rest_local_pos[ub * 3 + 2]).Length() * avg_s;
            const float got_len = l.pos.Length();
            const float tol = std::max(2.0f, 0.5f * rest_len);
            if (!std::isfinite(got_len) || std::fabs(got_len - rest_len) > tol || !valid_scale(l.scale)) {
                l = make_rest();
            }
        } else if (!valid_scale(l.scale)) {
            l.scale = ps;
        }
        world[ub] = has_par ? trs_apply(pw, l) : l;
    }
}

// v0.7.2: remember the bones the game built in this pass (and their parents' matrices in it) for resolve_spawn_locals.
void PhysicsWorld::note_built_bones(std::int32_t entity_index, std::uint32_t entity_handle, const void* studio_hdr,
                                    const float* bones, int bone_count, const std::uint32_t* computed_bits,
                                    const std::vector<int>& parents, double now_seconds) {
    if (!bones || bone_count <= 0 || static_cast<int>(parents.size()) < bone_count) return;
    constexpr std::size_t kMaxPoseHistory = 128;
    auto it = pose_history_.find(entity_index);
    if (it == pose_history_.end()) {
        if (pose_history_.size() >= kMaxPoseHistory) {
            auto oldest = pose_history_.begin();
            for (auto p = pose_history_.begin(); p != pose_history_.end(); ++p) {
                if (p->second.curr.time < oldest->second.curr.time) oldest = p;
            }
            pose_history_.erase(oldest);
        }
        it = pose_history_.emplace(entity_index, PoseHistory{}).first;
    }
    PoseHistory& h = it->second;
    const bool handle_changed = (entity_handle != 0xFFFFFFFFu && h.entity_handle != 0xFFFFFFFFu && h.entity_handle != entity_handle);
    const bool hdr_changed = (studio_hdr != nullptr && h.studio_hdr != nullptr && h.studio_hdr != studio_hdr);
    if (handle_changed || hdr_changed) {
        h = PoseHistory{};
    }
    if (entity_handle != 0xFFFFFFFFu) h.entity_handle = entity_handle;
    if (studio_hdr != nullptr) h.studio_hdr = studio_hdr;
    if (h.curr.time <= 0.0) h.curr.time = now_seconds;
    const std::size_t n = static_cast<std::size_t>(bone_count);
    if (h.built_ok.size() != n) {
        h.built.assign(n * 24, 0.0f);
        h.built_ok.assign(n, 0);
    }
    for (int b = 0; b < bone_count; ++b) {
        if (computed_bits && ((computed_bits[b >> 5] >> (b & 31)) & 1u) == 0) continue;
        const std::size_t ub = static_cast<std::size_t>(b);
        const int par = parents[ub];
        if (par >= 0 && par < b && computed_bits && ((computed_bits[par >> 5] >> (par & 31)) & 1u) == 0) continue;
        float* dst = h.built.data() + ub * 24;
        std::memcpy(dst, bones + b * 12, 12 * sizeof(float));
        if (par >= 0 && par < b) std::memcpy(dst + 12, bones + par * 12, 12 * sizeof(float));
        else std::memset(dst + 12, 0, 12 * sizeof(float));
        h.built_ok[ub] = 1;
    }
}

bool PhysicsWorld::spawn_ragdoll_for_test(
    std::int32_t entity_index,
    void* client_entity,
    const StudioModelDesc& desc,
    const float* bones,
    const KillEvent& ev,
    double now_seconds,
    RagdollMode mode,
    KnockbackKind kind,
    const std::uint32_t* computed_bits,
    const float* template_bones)
{
    if (!initialized_ || !bones || desc.bones.empty()) return false;
    auto tmpl = std::make_shared<RagdollTemplate>();
    if (!build_ragdoll_template_from_desc(desc, template_bones ? template_bones : bones, *tmpl, tuning_.ragdoll)) return false;
    KillEvent kev = ev;
    kev.entity_index = entity_index;
    const std::size_t before = ragdolls_.size();
    instantiate_ragdoll_with_template(kev, client_entity, nullptr, std::move(tmpl), bones, static_cast<int>(desc.bones.size()), now_seconds, mode, kind,
                                      computed_bits);
    return ragdolls_.size() > before;
}

void PhysicsWorld::update_ragdoll_bounds(ActiveRagdoll& r) {
    if (!r.tmpl || !r.ragdoll) { r.bounds_valid = false; return; }
    if (!r.in_world) return; // getting up: the last bounds stay (the entity's own are added to them)
    const int np = static_cast<int>(r.tmpl->parts.size());
    if (np <= 0) { r.bounds_valid = false; return; }

    const JPH::BodyLockInterfaceNoLock& bli = physics_->GetBodyLockInterfaceNoLock();
    float mn[3] = {1e30f, 1e30f, 1e30f};
    float mx[3] = {-1e30f, -1e30f, -1e30f};
    bool any = false;

    for (int pi = 0; pi < np; ++pi) {
        const JPH::Body* body = bli.TryGetBody(r.ragdoll->GetBodyID(pi));
        if (!body) continue;
        const JPH::AABox box = body->GetWorldSpaceBounds();
        float bmin[3], bmax[3];
        jolt_pos_to_source(box.mMin, bmin);
        jolt_pos_to_source(box.mMax, bmax);
        for (int k = 0; k < 3; ++k) {
            if (bmin[k] < mn[k]) mn[k] = bmin[k];
            if (bmax[k] > mx[k]) mx[k] = bmax[k];
        }
        any = true;
    }

    if (!any) { r.bounds_valid = false; return; }
    const float pad = tuning_.bounds_padding;
    for (int k = 0; k < 3; ++k) {
        r.world_mins[k] = mn[k] - pad;
        r.world_maxs[k] = mx[k] + pad;
    }
    r.bounds_valid = true;
}

void PhysicsWorld::update_all_ragdoll_bounds() {
    for (auto& r : ragdolls_) {
        update_ragdoll_bounds(r);
    }
}

// BSP brushes in Jolt's MeshShape are hollow shells of single-sided triangles. Under heavy impacts, tight floor/wall
// wedges, or awkward falls, a limb (Hand, Forearm, Calf, Thigh, UpperArm, Head) can slip past a floor/wall face and
// become trapped behind the single-sided triangle where Jolt's front-face contact no longer pushes it back out.
// v0.8.5: check both Dead and Knockback ragdolls, test joint/COM/distal capsule sphere centers (plus trunk-to-limb
// floor fallback if the parent limb also dipped under), trigger as soon as a bone centerline crosses > 8 mm behind a
// front-facing surface, and lift all the way back to +clearance ABOVE the surface so Jolt catches it cleanly.
void PhysicsWorld::rescue_tunneled_limbs() {
    if (!initialized_ || world_body_id_.IsInvalid() || ragdolls_.empty()) return;
    class WorldOnly final : public JPH::ObjectLayerFilter {
    public:
        bool ShouldCollide(JPH::ObjectLayer l) const override { return l == Layers::NON_MOVING; }
    } world_filter;
    JPH::BodyInterface& bi = physics_->GetBodyInterface();
    const JPH::BodyLockInterface& bli = physics_->GetBodyLockInterface();
    JPH::RayCastSettings rs;
    rs.mTreatConvexAsSolid = false;
    rs.SetBackFaceMode(JPH::EBackFaceMode::IgnoreBackFaces);

    auto target_clearance = [](LimbKind k) -> float {
        switch (k) {
        case LimbKind::Hand:     return 0.022f; // ~0.9 in above floor plane
        case LimbKind::Forearm:  return 0.032f; // ~1.3 in above floor plane
        case LimbKind::UpperArm: return 0.038f;
        case LimbKind::Calf:     return 0.042f; // ~1.7 in above floor plane
        case LimbKind::Thigh:    return 0.050f;
        case LimbKind::Head:     return 0.045f;
        default:                 return 0.035f;
        }
    };
    auto limb_radius_est = [](LimbKind k) -> float {
        switch (k) {
        case LimbKind::Hand:     return 0.020f;
        case LimbKind::Forearm:  return 0.045f;
        case LimbKind::UpperArm: return 0.055f;
        case LimbKind::Calf:     return 0.060f;
        case LimbKind::Thigh:    return 0.080f;
        case LimbKind::Head:     return 0.085f;
        default:                 return 0.050f;
        }
    };

    constexpr float kCenterlineThresh = 0.008f; // 8 mm past triangle plane: centerline is already underground

    for (auto& r : ragdolls_) {
        if ((r.mode != RagdollMode::Dead && r.mode != RagdollMode::Knockback) || !r.in_world || !r.tmpl || !r.ragdoll) continue;
        const int np = static_cast<int>(r.tmpl->parts.size());
        bool any_awake = false;
        for (int pi = 0; pi < np; ++pi) {
            if (bi.IsActive(r.ragdoll->GetBodyID(pi))) { any_awake = true; break; }
        }
        if (any_awake) {
            r.floor_checked_asleep = false;
        } else {
            if (r.floor_checked_asleep) continue;
            r.floor_checked_asleep = true; // run one final verification pass when going to sleep
        }

        const JPH::RVec3 pelvis_com = bi.GetCenterOfMassPosition(r.ragdoll->GetBodyID(0));
        int torso_pi = 0;
        for (int pi = 1; pi < np; ++pi) {
            if (r.tmpl->parts[static_cast<std::size_t>(pi)].kind == LimbKind::Spine) torso_pi = pi;
        }
        const JPH::RVec3 torso_com = bi.GetCenterOfMassPosition(r.ragdoll->GetBodyID(torso_pi));

        for (int pi = 1; pi < np; ++pi) {
            const auto& pd = r.tmpl->parts[static_cast<std::size_t>(pi)];
            if (pd.parent_part < 0 || pd.parent_part >= pi) continue;
            if (pd.kind != LimbKind::UpperArm && pd.kind != LimbKind::Forearm && pd.kind != LimbKind::Hand &&
                pd.kind != LimbKind::Thigh && pd.kind != LimbKind::Calf && pd.kind != LimbKind::Head) {
                continue;
            }
            const JPH::BodyID pbid = r.ragdoll->GetBodyID(pd.parent_part);
            const JPH::BodyID cbid = r.ragdoll->GetBodyID(pi);
            const JPH::RVec3 p_com = bi.GetCenterOfMassPosition(pbid);
            JPH::RVec3 c_pos;
            JPH::Quat c_rot;
            bi.GetPositionAndRotation(cbid, c_pos, c_rot);
            const JPH::RVec3 c_com = bi.GetCenterOfMassPosition(cbid);
            const float clearance = target_clearance(pd.kind);

            // Test: parent COM -> joint, joint -> limb COM, and limb COM -> distal capsule sphere center (or fingertip).
            // All endpoints stay strictly on the bone centerline inside the Jolt shape, so resting limbs never trigger.
            JPH::RVec3 seg_a[4], seg_b[4];
            bool seg_floor_only[4] = {false, false, false, false};
            int nseg = 0;
            seg_a[nseg] = p_com; seg_b[nseg] = c_pos; ++nseg;
            seg_a[nseg] = c_pos; seg_b[nseg] = c_com; ++nseg;
            if (pd.kind == LimbKind::Hand) {
                const JPH::Vec3 tip_local(pd.local_center[0] + pd.half_extents[0], pd.local_center[1], pd.local_center[2]);
                seg_a[nseg] = c_pos;
                seg_b[nseg] = c_pos + JPH::RVec3(c_rot * tip_local);
                ++nseg;
            } else if (pd.kind != LimbKind::Head) {
                int major = 0;
                if (pd.half_extents[1] > pd.half_extents[major]) major = 1;
                if (pd.half_extents[2] > pd.half_extents[major]) major = 2;
                const float rad = limb_radius_est(pd.kind);
                const float hh = std::max(0.01f, pd.half_extents[major] - rad);
                const JPH::Vec3 axis_w = (major == 0) ? c_rot.RotateAxisX()
                                       : (major == 1) ? c_rot.RotateAxisY()
                                                      : c_rot.RotateAxisZ();
                const JPH::RVec3 end_pos = c_com + JPH::RVec3(axis_w * hh);
                const JPH::RVec3 end_neg = c_com - JPH::RVec3(axis_w * hh);
                const JPH::RVec3 distal = (JPH::Vec3(end_pos - c_pos).LengthSq() >= JPH::Vec3(end_neg - c_pos).LengthSq())
                                              ? end_pos
                                              : end_neg;
                seg_a[nseg] = c_com;
                seg_b[nseg] = distal;
                ++nseg;
            }
            // Trunk-to-limb floor-only fallback: catches a limb whose parent (e.g. Thigh/UpperArm) also slipped below
            // a floor so `p_com -> c_pos` started underneath the floor plane.
            if (pd.parent_part > 0 && pd.kind != LimbKind::Head) {
                const bool arm = (pd.kind == LimbKind::UpperArm || pd.kind == LimbKind::Forearm || pd.kind == LimbKind::Hand);
                seg_a[nseg] = arm ? torso_com : pelvis_com;
                seg_b[nseg] = c_com;
                seg_floor_only[nseg] = true;
                ++nseg;
            }

            JPH::Vec3 total_push = JPH::Vec3::sZero();
            JPH::Vec3 best_normal = JPH::Vec3::sZero();
            float best_push_len = 0.0f;
            for (int s = 0; s < nseg; ++s) {
                const JPH::Vec3 dir = JPH::Vec3(seg_b[s] - seg_a[s]);
                const float len = dir.Length();
                const float max_len = seg_floor_only[s] ? 1.5f : 1.0f;
                if (!std::isfinite(len) || len < 0.01f || len > max_len) continue;
                JPH::ClosestHitCollisionCollector<JPH::CastRayCollector> col;
                const JPH::RRayCast ray(seg_a[s], dir);
                physics_->GetNarrowPhaseQuery().CastRay(ray, rs, col, JPH::BroadPhaseLayerFilter(), world_filter);
                if (!col.HadHit() || col.mHit.mFraction >= 0.999f) continue;
                if (col.mHit.mBodyID != world_body_id_) continue;
                const JPH::RVec3 hit_p = ray.GetPointOnRay(col.mHit.mFraction);
                JPH::Vec3 n = JPH::Vec3::sZero();
                {
                    JPH::BodyLockRead lock(bli, col.mHit.mBodyID);
                    if (!lock.Succeeded()) continue;
                    n = lock.GetBody().GetWorldSpaceSurfaceNormal(col.mHit.mSubShapeID2, hit_p);
                }
                const float nl = n.Length();
                if (!std::isfinite(nl) || nl < 0.5f) continue;
                n /= nl;
                if (seg_floor_only[s] && n.GetZ() < 0.65f) continue;
                if (n.Dot(dir / len) >= -0.15f) continue; // not crossing from front to back
                const float depth = (JPH::Vec3(hit_p - seg_b[s])).Dot(n);
                if (!std::isfinite(depth) || depth <= kCenterlineThresh) continue;
                // Lift past the surface back to +clearance so Jolt's front-face contact catches the limb cleanly.
                const float push_mag = std::min(depth + clearance, 0.028f); // <= 1.1 in/substep: never tears joints
                if (push_mag > best_push_len) {
                    best_push_len = push_mag;
                    best_normal = n;
                    total_push = n * push_mag;
                }
            }
            if (best_push_len > 1e-4f) {
                r.floor_checked_asleep = false;
                auto nudge_part = [&](JPH::BodyID bid, const JPH::Vec3& shift, float min_vn) {
                    bi.SetPosition(bid, bi.GetPosition(bid) + JPH::RVec3(shift), JPH::EActivation::Activate);
                    JPH::Vec3 v = bi.GetLinearVelocity(bid);
                    const float vn = v.Dot(best_normal);
                    if (vn < min_vn) {
                        v += best_normal * (min_vn - vn);
                        bi.SetLinearVelocity(bid, v);
                    }
                };
                // Calm floor rescue on slow/resting limbs so dropped bodies don't twitch or bounce,
                // while actively dragged or fast-moving limbs still get crisp upward floor clearance.
                const bool dragging_this = drag_.active && drag_.entity_index == r.entity_index;
                const float cur_spd = bi.GetLinearVelocity(cbid).Length();
                const float bounce_vn = (!dragging_this && std::isfinite(cur_spd) && cur_spd < 0.40f) ? 0.08f : 0.35f;
                nudge_part(cbid, total_push, bounce_vn);
                // Share lift with the parent limb (more for Hand->Forearm so the wrist never stretches) and carry direct children.
                const LimbKind pk = r.tmpl->parts[static_cast<std::size_t>(pd.parent_part)].kind;
                if (pk == LimbKind::Forearm || pk == LimbKind::UpperArm || pk == LimbKind::Thigh) {
                    const float share = (pd.kind == LimbKind::Hand) ? 0.85f : 0.55f;
                    nudge_part(pbid, total_push * share, 0.22f);
                }
                for (int ci = pi + 1; ci < np; ++ci) {
                    if (r.tmpl->parts[static_cast<std::size_t>(ci)].parent_part != pi) continue;
                    nudge_part(r.ragdoll->GetBodyID(ci), total_push, 0.35f);
                }
            }
        }
    }
}

bool PhysicsWorld::get_ragdoll_world_bounds(
    const void* client_entity, float out_mins[3], float out_maxs[3], bool* out_dead) const
{
    if (!client_entity || !out_mins || !out_maxs || ragdolls_.empty()) return false;
    if (const ActiveRagdoll* r = bounds_owner(client_entity)) {
        std::memcpy(out_mins, r->world_mins, 3 * sizeof(float));
        std::memcpy(out_maxs, r->world_maxs, 3 * sizeof(float));
        if (out_dead) *out_dead = (r->mode == RagdollMode::Dead);
        return true;
    }
    return false;
}

bool PhysicsWorld::get_ragdoll_local_bounds(
    const void* client_entity, const float render_origin[3], float out_mins[3], float out_maxs[3], bool* out_dead) const
{
    if (!client_entity || !render_origin || !out_mins || !out_maxs || ragdolls_.empty()) return false;
    const ActiveRagdoll* r = bounds_owner(client_entity);
    if (!r) return false;
    // Compute a rotation-invariant local cube [-radius, +radius]^3 around render_origin
    // covering all 8 corners of the ragdoll's world AABB regardless of entity orientation.
    float max_r2 = 0.0f;
    for (int c = 0; c < 8; ++c) {
        const float dx = ((c & 1) ? r->world_maxs[0] : r->world_mins[0]) - render_origin[0];
        const float dy = ((c & 2) ? r->world_maxs[1] : r->world_mins[1]) - render_origin[1];
        const float dz = ((c & 4) ? r->world_maxs[2] : r->world_mins[2]) - render_origin[2];
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > max_r2) max_r2 = d2;
    }
    const float radius = std::max(24.0f, std::sqrt(max_r2));
    out_mins[0] = out_mins[1] = out_mins[2] = -radius;
    out_maxs[0] = out_maxs[1] = out_maxs[2] =  radius;
    if (out_dead) *out_dead = (r->mode == RagdollMode::Dead);
    return true;
}

// The ragdoll's full skeleton in world space: simulated bones from Jolt (interpolated between the last two 60 Hz steps, so
// motion stays smooth at any frame rate), every other bone riding on its nearest simulated ancestor.
void PhysicsWorld::compute_ragdoll_world(const ActiveRagdoll& r, std::vector<BoneTRS>& out) const {
    const int total = r.tmpl->total_studio_bones;
    const int np = static_cast<int>(r.tmpl->parts.size());
    out.assign(static_cast<std::size_t>(total), BoneTRS{});
    const JPH::BodyInterface& bi = physics_->GetBodyInterface();
    constexpr float kFixedDt = 1.0f / 60.0f;
    const float alpha = std::clamp(accumulator_ / kFixedDt, 0.0f, 1.0f);
    for (int pi = 0; pi < np; ++pi) {
        const int sb = r.tmpl->parts[static_cast<std::size_t>(pi)].studio_bone;
        if (sb < 0 || sb >= total) continue;
        JPH::RVec3 pos;
        JPH::Quat rot;
        bi.GetPositionAndRotation(r.ragdoll->GetBodyID(pi), pos, rot);
        const JPH::RVec3& p0 = r.prev_pos[static_cast<std::size_t>(pi)];
        const JPH::Quat& q0 = r.prev_rot[static_cast<std::size_t>(pi)];
        const JPH::Quat q1 = (q0.Dot(rot) < 0.0f) ? -rot : rot;
        BoneTRS& t = out[static_cast<std::size_t>(sb)];
        t.pos = JPH::Vec3(p0 + (pos - p0) * alpha) * kJoltToSource;
        t.rot = q0.SLERP(q1, alpha).Normalized();
        t.scale = r.child_local[static_cast<std::size_t>(sb)].scale;
    }
    attach_passive_bones(r, out);
}

// The snapshot the get-up blends from, with the motion it still had running out (time constant 0.12 s): nothing stops dead.
void PhysicsWorld::frozen_ragdoll_world(const ActiveRagdoll& r, std::vector<BoneTRS>& out) const {
    const int total = r.tmpl->total_studio_bones;
    const int np = static_cast<int>(r.tmpl->parts.size());
    const float t = std::max(0.0f, static_cast<float>(r.last_seen - r.mode_start_time));
    const float s = 0.12f * (1.0f - std::exp(-t / 0.12f));
    out.assign(static_cast<std::size_t>(total), BoneTRS{});
    for (int pi = 0; pi < np; ++pi) { // parents first
        const auto& pd = r.tmpl->parts[static_cast<std::size_t>(pi)];
        const BoneTRS& f = r.frozen[static_cast<std::size_t>(pd.studio_bone)];
        BoneTRS& o = out[static_cast<std::size_t>(pd.studio_bone)];
        const JPH::Vec3 spin = r.frozen_spin[static_cast<std::size_t>(pi)];
        const float rate = spin.Length();
        o = f;
        if (rate > 1e-4f) o.rot = (JPH::Quat::sRotation(spin / rate, rate * s) * f.rot).Normalized();
        if (pd.parent_part >= 0) {
            const int pb = r.tmpl->parts[static_cast<std::size_t>(pd.parent_part)].studio_bone;
            const BoneTRS l = trs_local(r.frozen[static_cast<std::size_t>(pb)], f);
            o.pos = out[static_cast<std::size_t>(pb)].pos + out[static_cast<std::size_t>(pb)].rot * l.pos;
        } else {
            o.pos = f.pos + r.frozen_vel * s;
        }
    }
    attach_passive_bones(r, out);
}

// Every bone that is not simulated rides on its nearest simulated ancestor.
// v0.7.1: for dead bodies with rest-pose data, passive trunk bridge bones (Spine1, Neck) track half the live Jolt bend
// between their parent and child simulated parts (and clavicles follow Neck), faded in smoothly after death so a bent
// death-frame pose never stays permanently kinked in the drawn neck or mid-back.
void PhysicsWorld::attach_passive_bones(const ActiveRagdoll& r, std::vector<BoneTRS>& out) {
    const int total = r.tmpl->total_studio_bones;
    for (int b = 0; b < total; ++b) {
        if (r.tmpl->bone_to_part[static_cast<std::size_t>(b)] >= 0) continue;
        const int anchor_pi = r.tmpl->bone_anchor_part[static_cast<std::size_t>(b)];
        const int anchor_sb = r.tmpl->parts[static_cast<std::size_t>(anchor_pi)].studio_bone;
        out[static_cast<std::size_t>(b)] =
            trs_apply(out[static_cast<std::size_t>(anchor_sb)], r.child_local[static_cast<std::size_t>(b)]);
    }
    // v0.7.2: elbow / knee helper bones turn with `share` of the joint's bend since the body was made (all modes).
    const std::size_t nh = std::min(r.tmpl->limb_helpers.size(), r.helper_rel0.size());
    for (std::size_t k = 0; k < nh; ++k) {
        const LimbHelperBone& h = r.tmpl->limb_helpers[k];
        const BoneTRS& par = out[static_cast<std::size_t>(r.tmpl->parts[static_cast<std::size_t>(h.parent_part)].studio_bone)];
        const BoneTRS& ch = out[static_cast<std::size_t>(r.tmpl->parts[static_cast<std::size_t>(h.child_part)].studio_bone)];
        JPH::Quat bend = ((par.rot.Conjugated() * ch.rot) * r.helper_rel0[k].Conjugated()).Normalized();
        if (bend.GetW() < 0.0f) bend = -bend;
        BoneTRS local = r.child_local[static_cast<std::size_t>(h.studio_bone)];
        local.rot = (quat_fraction(bend, h.share) * local.rot).Normalized();
        out[static_cast<std::size_t>(h.studio_bone)] = trs_apply(par, local);
    }
    // v0.8.0: a dead hand's fingers go from the death pose to a loose curl (each relative to its parent, parents first).
    if (r.mode == RagdollMode::Dead && r.finger_fade > 0.0f) {
        const float ft = smootherstep01(std::clamp(r.finger_fade, 0.0f, 1.0f));
        for (const FingerBone& f : r.tmpl->fingers) {
            const std::size_t b = static_cast<std::size_t>(f.studio_bone), p = static_cast<std::size_t>(f.parent);
            if (b >= static_cast<std::size_t>(total) || p >= b) continue;
            // Both child_local entries are relative to the same anchor part (or the parent is that part).
            const BoneTRS local0 = (r.tmpl->bone_to_part[p] >= 0) ? r.child_local[b] : trs_local(r.child_local[p], r.child_local[b]);
            BoneTRS l = local0;
            if (f.curl) {
                BoneTRS target = local0;
                target.rot = JPH::Quat(f.relax_rot[0], f.relax_rot[1], f.relax_rot[2], f.relax_rot[3]).Normalized();
                l = trs_blend(local0, target, ft);
            }
            out[b] = trs_apply(out[p], l);
        }
    }
    if (r.mode != RagdollMode::Dead || r.relax_fade <= 0.0f || r.tmpl->trunk_bridges.empty()) return;
    const float t = std::clamp(r.relax_fade, 0.0f, 1.0f);
    for (const TrunkBridgeBone& br : r.tmpl->trunk_bridges) {
        const int parent_sb = r.tmpl->parts[static_cast<std::size_t>(br.parent_part)].studio_bone;
        const int child_sb = r.tmpl->parts[static_cast<std::size_t>(br.child_part)].studio_bone;
        const BoneTRS& par = out[static_cast<std::size_t>(parent_sb)];
        const BoneTRS& ch = out[static_cast<std::size_t>(child_sb)];
        const JPH::Quat q_rest_rel(br.rest_child_rel[0], br.rest_child_rel[1], br.rest_child_rel[2], br.rest_child_rel[3]);
        const JPH::Quat q_rest_br(br.rest_rot[0], br.rest_rot[1], br.rest_rot[2], br.rest_rot[3]);
        const JPH::Quat q_live_rel = (par.rot.Conjugated() * ch.rot).Normalized();
        JPH::Quat q_bend = (q_live_rel * q_rest_rel.Conjugated()).Normalized();
        if (q_bend.GetW() < 0.0f) q_bend = -q_bend;
        const JPH::Quat q_half = JPH::Quat::sIdentity().SLERP(q_bend, br.weight).Normalized();
        BoneTRS target_local;
        target_local.pos = JPH::Vec3(br.rest_pos[0], br.rest_pos[1], br.rest_pos[2]);
        target_local.rot = (q_half * q_rest_br).Normalized();
        target_local.scale = r.child_local[static_cast<std::size_t>(br.studio_bone)].scale;
        const BoneTRS blended = trs_blend(r.child_local[static_cast<std::size_t>(br.studio_bone)], target_local, t);
        out[static_cast<std::size_t>(br.studio_bone)] = trs_apply(par, blended);
    }
    for (const TrunkBridgeChild& bc : r.tmpl->trunk_children) {
        BoneTRS local;
        local.pos = JPH::Vec3(bc.rest_pos[0], bc.rest_pos[1], bc.rest_pos[2]);
        local.rot = JPH::Quat(bc.rest_rot[0], bc.rest_rot[1], bc.rest_rot[2], bc.rest_rot[3]).Normalized();
        local.scale = r.child_local[static_cast<std::size_t>(bc.studio_bone)].scale;
        const BoneTRS target_world = trs_apply(out[static_cast<std::size_t>(bc.bridge_studio_bone)], local);
        out[static_cast<std::size_t>(bc.studio_bone)] =
            trs_blend(out[static_cast<std::size_t>(bc.studio_bone)], target_world, t);
    }
}

// Swing limbs that would pass through the floor about their hip or shoulder until they lie on it. The direction a limb is
// swung out to is remembered and turns at a limited speed, so a limb that comes close to straight down does not flip sides.
void PhysicsWorld::keep_legs_above_ground(ActiveRagdoll& r, const std::vector<BoneTRS>& rag, const std::vector<BoneTRS>& anim,
                                           std::vector<BoneTRS>& out, float w, float ground, float lowered) {
    const int total = r.tmpl->total_studio_bones;
    const std::size_t np = r.tmpl->parts.size();
    if (r.limb_out.size() != np) {
        r.limb_out.assign(np, JPH::Vec3::sZero());
        r.limb_time = r.last_seen;
    }
    const float dt = std::clamp(static_cast<float>(r.last_seen - r.limb_time), 0.0f, 0.1f);
    r.limb_time = r.last_seen;

    for (std::size_t pi = 0; pi < np; ++pi) {
        const auto& pd = r.tmpl->parts[pi];
        if (pd.kind != LimbKind::Thigh) continue;
        const int j = pd.studio_bone;
        // The limb's bones (parents come first in the studio bone list).
        std::vector<std::uint8_t>& in = done_scratch_;
        in.assign(static_cast<std::size_t>(total), 0);
        in[static_cast<std::size_t>(j)] = 1;
        for (int b = j + 1; b < total; ++b) {
            const int p = r.tmpl->studio_parent[static_cast<std::size_t>(b)];
            in[static_cast<std::size_t>(b)] = (p >= 0 && p < b) ? in[static_cast<std::size_t>(p)] : 0;
        }
        // Soft lowest point below the joint, and where it is.
        auto lowest = [&](const std::vector<BoneTRS>& pose, JPH::Vec3* where) {
            float lo = 1e30f;
            for (int b = j + 1; b < total; ++b) {
                if (in[static_cast<std::size_t>(b)]) lo = std::min(lo, pose[static_cast<std::size_t>(b)].pos.GetZ());
            }
            if (lo > 1e29f) return lo;
            float sum = 0.0f;
            JPH::Vec3 at = JPH::Vec3::sZero();
            for (int b = j + 1; b < total; ++b) {
                if (!in[static_cast<std::size_t>(b)]) continue;
                const float f = std::exp((lo - pose[static_cast<std::size_t>(b)].pos.GetZ()) / 2.0f);
                sum += f;
                at += pose[static_cast<std::size_t>(b)].pos * f;
            }
            at = at / sum;
            if (where) *where = at;
            return at.GetZ();
        };
        JPH::Vec3 at;
        const float lo_out = lowest(out, &at);
        if (lo_out > 1e29f) continue;
        const float lo_rag = lowest(rag, nullptr), lo_anim = lowest(anim, nullptr);
        const float floor_z = std::min(ground + 2.0f, lo_anim + (lo_rag - lo_anim) * w); // never in the way of either pose
        const JPH::Vec3 joint = out[static_cast<std::size_t>(j)].pos;
        const JPH::Vec3 v = at - joint;
        JPH::Vec3 h(v.GetX(), v.GetY(), 0.0f);
        const float hl = h.Length();
        JPH::Vec3& u = r.limb_out[pi];
        if (hl > 1e-3f) h = h / hl;
        float below = std::min(floor_z - lo_out, lowered);
        below = (below > 0.0f) ? below * below / (below + 2.0f) : below; // eases in
        if (!(below > 0.0f) || u.IsNearZero()) {
            if (hl > 1e-3f) u = h;
            if (!(below > 0.0f)) continue;
        } else if (hl > 1e-3f) {
            const float angle = std::atan2(u.GetX() * h.GetY() - u.GetY() * h.GetX(), u.Dot(h));
            const float turn = std::clamp(angle, -6.0f * dt, 6.0f * dt);
            u = (JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), turn) * u).Normalized();
        }
        if (u.IsNearZero()) continue;
        const float px = v.Dot(u);
        const float reach = std::sqrt(px * px + v.GetZ() * v.GetZ());
        if (reach < 1.0f) continue;
        const float swing = std::asin(std::clamp((v.GetZ() + below) / reach, -0.95f, 0.95f)) - std::atan2(v.GetZ(), px);
        if (!(swing > 0.0f) || !std::isfinite(swing)) continue;
        const JPH::Quat q = JPH::Quat::sRotation(u.Cross(JPH::Vec3::sAxisZ()), std::min(swing, 2.5f * below / reach));
        for (int b = j; b < total; ++b) {
            if (!in[static_cast<std::size_t>(b)]) continue;
            BoneTRS& o = out[static_cast<std::size_t>(b)];
            o.pos = joint + q * (o.pos - joint);
            o.rot = (q * o.rot).Normalized();
        }
    }
}

// Write the pose between animation (weight 0) and ragdoll (weight 1).
// The blend is hierarchical: the pelvis is blended in world space and every other bone by its transform relative to its
// parent, so limbs swing around their joints at full length. (Blending each bone's world transform on its own, as before
// v0.5.0, moves a folded body through the air along straight lines and collapses the limbs on the way.)
// keep_grounded: the body's lowest point follows the ground instead of the straight line between both poses, so a body
// that gets up neither floats nor sinks.
void PhysicsWorld::write_ragdoll_bones(ActiveRagdoll& r, float* bones, int bone_count, float ragdoll_weight,
                                       float limb_weight, bool keep_grounded) {
    if (!r.tmpl || !r.ragdoll || !bones || r.tmpl->parts.empty()) return;
    const int total = r.tmpl->total_studio_bones;
    const int nb = std::min(bone_count, total);
    const float w = std::clamp(ragdoll_weight, 0.0f, 1.0f);
    const float wl = std::clamp(limb_weight, 0.0f, 1.0f); // the joints may be ahead of the body as a whole
    r.shown_weight = w;

    std::vector<BoneTRS>& rag = rag_scratch_;
    if (static_cast<int>(r.frozen.size()) == total) {
        frozen_ragdoll_world(r, rag);
    } else {
        compute_ragdoll_world(r, rag);
    }

    const bool have_anim = static_cast<int>(r.anim_world.size()) == total;
    if (!have_anim || (w >= 1.0f && wl >= 1.0f)) {
        for (int b = 0; b < nb; ++b) trs_to_mat3x4(rag[static_cast<std::size_t>(b)], bones + b * 12);
        return;
    }

    if (r.yaw_pending) {
        r.yaw_pending = false;
        r.yaw_start = measure_lying_yaw(r, rag);
        if (!std::isfinite(r.yaw_start) || std::fabs(r.yaw_start) < 0.02f) r.yaw_start = 0.0f;
        r.yaw_now = r.yaw_start;
    }
    std::vector<BoneTRS>& anim = anim_scratch_;
    anim = r.anim_world;
    if (r.yaw_now != 0.0f) { // turn the whole animation about the vertical through its pelvis
        const JPH::Quat turn = JPH::Quat::sRotation(JPH::Vec3::sAxisZ(), r.yaw_now);
        const JPH::Vec3 pivot = anim[static_cast<std::size_t>(r.tmpl->parts[0].studio_bone)].pos;
        for (auto& t : anim) {
            t.pos = pivot + turn * (t.pos - pivot);
            t.rot = (turn * t.rot).Normalized();
        }
    }
    std::vector<BoneTRS>& out = out_scratch_;
    out.assign(static_cast<std::size_t>(total), BoneTRS{});

    auto parent_of = [&](int b) {
        const int p = r.tmpl->studio_parent[static_cast<std::size_t>(b)];
        return (p >= 0 && p < b) ? p : -1;
    };
    if (static_cast<int>(r.arcs.size()) != total) r.arcs.assign(static_cast<std::size_t>(total), BlendArc{});
    auto blended_local = [&](int b, int p, int arc) {
        const BoneTRS rl = trs_local(rag[static_cast<std::size_t>(p)], rag[static_cast<std::size_t>(b)]);
        const BoneTRS al = trs_local(anim[static_cast<std::size_t>(p)], anim[static_cast<std::size_t>(b)]);
        return trs_blend(al, rl, wl, &r.arcs[static_cast<std::size_t>(arc)]);
    };

    // 1. The pelvis, in world space.
    const int root = r.tmpl->parts[0].studio_bone;
    out[static_cast<std::size_t>(root)] =
        trs_blend(anim[static_cast<std::size_t>(root)], rag[static_cast<std::size_t>(root)], w,
                  &r.arcs[static_cast<std::size_t>(root)]);

    // 2. Its ancestors (Bip01), from the pelvis upwards.
    std::vector<std::uint8_t>& done = done_scratch_;
    done.assign(static_cast<std::size_t>(total), 0);
    done[static_cast<std::size_t>(root)] = 1;
    for (int c = root, p = parent_of(root); p >= 0; c = p, p = parent_of(p)) {
        const JPH::Vec3 scale =
            trs_blend(anim[static_cast<std::size_t>(p)], rag[static_cast<std::size_t>(p)], wl).scale;
        out[static_cast<std::size_t>(p)] = trs_parent_of(out[static_cast<std::size_t>(c)], blended_local(c, p, p), scale);
        done[static_cast<std::size_t>(p)] = 1;
    }

    // 3. Everything else from its parent (bones outside the hierarchy ride on the pelvis).
    for (int b = 0; b < total; ++b) {
        if (done[static_cast<std::size_t>(b)]) continue;
        const int p = parent_of(b);
        const int from = (p >= 0) ? p : root;
        out[static_cast<std::size_t>(b)] = trs_apply(out[static_cast<std::size_t>(from)], blended_local(b, from, b));
        done[static_cast<std::size_t>(b)] = 1;
    }

    // 4. Keep the lowest point on the ground.
    if (keep_grounded) {
        // A soft minimum: which bone is lowest changes during the blend, and a hard minimum would give the body a kick then.
        auto lowest = [&](const std::vector<BoneTRS>& pose) {
            float lo = 1e30f;
            for (int b = 0; b < total; ++b) {
                if (r.tmpl->ground_bone[static_cast<std::size_t>(b)]) lo = std::min(lo, pose[static_cast<std::size_t>(b)].pos.GetZ());
            }
            if (lo > 1e29f) return lo;
            float sum = 0.0f;
            for (int b = 0; b < total; ++b) {
                if (r.tmpl->ground_bone[static_cast<std::size_t>(b)]) sum += std::exp((lo - pose[static_cast<std::size_t>(b)].pos.GetZ()) / 2.0f);
            }
            return lo - 2.0f * std::log(sum);
        };
        const float lo_rag = lowest(rag), lo_anim = lowest(anim), lo_out = lowest(out);
        const float ground = lo_anim + (lo_rag - lo_anim) * w;
        float lift = ground - lo_out;
        if (lo_out < 1e29f && std::isfinite(lift)) {
            // A leg that hangs under a rolling body must not carry it into the air: past the higher one of both pelvis
            // heights the body only rises a little, and the leg is swung out of the floor instead.
            const std::size_t rb = static_cast<std::size_t>(root);
            const float cap = std::max(rag[rb].pos.GetZ(), anim[rb].pos.GetZ());
            const float excess = out[rb].pos.GetZ() + lift - cap;
            const float lowered = (excess > 0.0f) ? excess - kMaxHump * excess / (kMaxHump + excess) : 0.0f;
            lift -= lowered;
            const JPH::Vec3 up(0.0f, 0.0f, lift);
            for (int b = 0; b < total; ++b) out[static_cast<std::size_t>(b)].pos += up;
            keep_legs_above_ground(r, rag, anim, out, w, ground, lowered);
        }
    }

    for (int b = 0; b < nb; ++b) trs_to_mat3x4(out[static_cast<std::size_t>(b)], bones + b * 12);
}

void PhysicsWorld::record_pose_history(std::int32_t entity_index, std::uint32_t entity_handle, const void* studio_hdr,
                                       const float* bones, int bone_count, double now_seconds) {
    constexpr std::size_t kMaxPoseHistory = 128;
    auto it = pose_history_.find(entity_index);
    if (it == pose_history_.end()) {
        if (pose_history_.size() >= kMaxPoseHistory) {
            auto oldest = pose_history_.begin();
            for (auto p = pose_history_.begin(); p != pose_history_.end(); ++p) {
                if (p->second.curr.time < oldest->second.curr.time) oldest = p;
            }
            pose_history_.erase(oldest);
        }
        it = pose_history_.emplace(entity_index, PoseHistory{}).first;
    }
    auto& h = it->second;
    const bool handle_changed = (entity_handle != 0xFFFFFFFFu && h.entity_handle != 0xFFFFFFFFu && h.entity_handle != entity_handle);
    const bool hdr_changed = (studio_hdr != nullptr && h.studio_hdr != nullptr && h.studio_hdr != studio_hdr);
    if (handle_changed || hdr_changed || now_seconds < h.curr.time) h = PoseHistory{};
    if (entity_handle != 0xFFFFFFFFu) h.entity_handle = entity_handle;
    if (studio_hdr != nullptr) h.studio_hdr = studio_hdr;
    if (h.curr.bone_count > 0 && now_seconds - h.curr.time < 0.008) return; // at most ~120 Hz snapshots
    std::swap(h.prev, h.curr);
    h.curr.time = now_seconds;
    h.curr.bone_count = bone_count;
    h.curr.matrices.resize(static_cast<std::size_t>(bone_count) * 12);
    std::memcpy(h.curr.matrices.data(), bones, h.curr.matrices.size() * sizeof(float));
}

void PhysicsWorld::on_client_bones(
    std::int32_t entity_index,
    std::uint32_t entity_handle,
    void* client_entity,
    const void* studio_hdr,
    float* bones,
    std::int32_t bone_count,
    double now_seconds,
    const std::uint32_t* computed_bits)
{
    if (!initialized_ || entity_index <= 1 || !bones || bone_count <= 0) return;

    // 1. If already ragdolled, manage active mode (Dead / Knockback / Recovering).
    for (std::size_t i = 0; i < ragdolls_.size(); ++i) {
        ActiveRagdoll& r = ragdolls_[i];
        if (r.entity_index != entity_index) continue;
        // Handle changed => entity slot was reused by a new entity; release old ragdoll.
        if (entity_handle != 0xFFFFFFFFu && r.entity_handle != 0xFFFFFFFFu && r.entity_handle != entity_handle) {
            remove_ragdoll_at(i);
            break;
        }
        if (client_entity) r.client_entity = client_entity;
        r.last_seen = now_seconds;
        r.unseen = 0.0f;
        if (r.mode == RagdollMode::Dead) {
            write_ragdoll_bones(r, bones, bone_count, 1.0f, 1.0f, false);
            apply_corpse_shudder(r, bones, bone_count, now_seconds);
            return;
        }
        if (r.mode_start_time < 0.0) r.mode_start_time = now_seconds;
        update_anim_pose(r, bones, bone_count, computed_bits, now_seconds);

        const double elapsed = now_seconds - r.mode_start_time;
        float weight = 1.0f, limb_weight = 1.0f;
        bool finished = false;

        if (r.mode == RagdollMode::Knockback) {
            const bool min_done = elapsed >= static_cast<double>(tuning_.knockback_min_time);
            // v0.8.4: never snap a flying ragdoll back to standing/shooting while the Jolt body is still mid-air
            // (ignore kb_grounded here because the server entity can stop moving mid-air while the ragdoll is still falling).
            const bool still_airborne = r.air_was_airborne && !r.air_impacted && r.air_height > 0.55f && elapsed < 2.2;
            if (r.end_requested && min_done && !still_airborne) {
                // The game already moved on: no get-up animation left to blend into, rise straight into the new one.
                begin_recovery(r, now_seconds, tuning_.knockback_blend_time, 0.0f);
            } else if (r.kb_down && min_done && !still_airborne) {
                const float d = r.kb_down_duration;
                const float t = static_cast<float>(now_seconds - r.kb_down_time);
                if (t >= d * tuning_.getup_latest || (t >= d * tuning_.getup_start && is_settled(r))) {
                    // Be on the animation before its character stands up (about 80% of the sequence).
                    const float blend = std::clamp(d * tuning_.getup_blend, 0.40f, 1.20f);
                    begin_recovery(r, now_seconds, std::min(blend, std::max(0.35f, 0.80f * d - t)), 0.92f * d - t);
                }
            } else if (elapsed >= static_cast<double>(tuning_.knockback_max_time)) {
                begin_recovery(r, now_seconds, tuning_.knockback_blend_time, 0.0f);
            }
        }

        if (r.mode == RagdollMode::Recovering) {
            const float dur = std::max(0.05f, r.blend_duration);
            const float t = static_cast<float>((now_seconds - r.mode_start_time) / static_cast<double>(dur));
            weight = r.blend_start_weight * (1.0f - smootherstep01(t));
            // First the limbs unfold, then the body rolls over and rises: rolling over folded legs would lift it.
            limb_weight = r.blend_start_weight * (1.0f - smootherstep01(t / 0.75f));
            weight = r.blend_start_weight * (1.0f - smootherstep01((t - 0.15f) / 0.85f));
            finished = t >= 1.0f;
            {
                const float ty = static_cast<float>((now_seconds - r.mode_start_time) / static_cast<double>(std::max(dur, r.yaw_duration)));
                r.yaw_now = r.yaw_start * (1.0f - smootherstep01(ty));
                // Turned the right way: no need to wait for the rest of the turn.
                finished = finished && (ty >= 1.0f || r.yaw_start == 0.0f);
            }
        }
        write_ragdoll_bones(r, bones, bone_count, weight, limb_weight, r.mode == RagdollMode::Recovering);
        // Getting up, the body is a living one again: it reacts to hits, and the game's change of animation under the
        // blend is smoothed too. (Every bone was just written, so all of them are this pass's.)
        if (r.mode == RagdollMode::Recovering) {
            apply_live(entity_index, entity_handle, client_entity, studio_hdr, bones, bone_count, now_seconds, nullptr);
        }

        if (r.promote) {
            // Hit while a blend was shown: the new ragdoll starts from exactly that pose (velocity from its history).
            const RagdollMode mode = r.promote_mode;
            const KnockbackKind kind = r.kb_kind;
            const bool down = r.kb_down;
            const bool ended = r.end_requested;
            const double down_time = r.kb_down_time;
            const float down_duration = r.kb_down_duration;
            KillEvent ev = r.promote_ev;
            if (ev.entity_handle == 0xFFFFFFFFu) ev.entity_handle = entity_handle;
            std::shared_ptr<const RagdollTemplate> tmpl = r.tmpl;
            const std::vector<BoneTRS> anim_local = r.anim_local;
            remove_ragdoll_at(i);
            live_.remove(entity_index);
            instantiate_ragdoll_with_template(ev, client_entity, studio_hdr, std::move(tmpl), bones, bone_count, now_seconds, mode, kind,
                                              nullptr, false);
            if (ActiveRagdoll* n = find_ragdoll(entity_index)) {
                n->kb_down = down;
                n->kb_down_time = down_time;
                n->kb_down_duration = down_duration;
                n->end_requested = ended && mode == RagdollMode::Knockback;
                n->anim_local = anim_local; // the animation, not the blend the ragdoll was started from
                n->anim_root_time = -1.0;
            }
            return;
        }
        if (finished) {
            remove_ragdoll_at(i); // hand control back to VTMB's live animation (weight 0 was just written)
            record_pose_history(entity_index, entity_handle, studio_hdr, bones, bone_count, now_seconds);
            return;
        }
        if (r.mode != RagdollMode::Knockback) record_pose_history(entity_index, entity_handle, studio_hdr, bones, bone_count, now_seconds);
        return;
    }

    // v0.8.0: a burning vampire's skeleton shows its vampire's ragdoll (or gets one of its own).
    if (tuning_.skeleton_ragdolls && studio_hdr && is_burn_skeleton(studio_hdr) &&
        drive_burn_skeleton(entity_index, entity_handle, client_entity, studio_hdr, bones, bone_count, now_seconds, computed_bits)) {
        return;
    }

    // 2. Pending kill takes highest priority -> Dead ragdoll.
    auto pk = pending_kills_.find(entity_index);
    if (pk != pending_kills_.end()) {
        KillEvent ev = pk->second;
        if (ev.entity_handle == 0xFFFFFFFFu) ev.entity_handle = entity_handle;
        pending_kills_.erase(pk);
        pending_knockbacks_.erase(entity_index);
        // The body starts from what is on screen: a running hit reaction or transition included.
        if (live_.size() != 0) apply_live(entity_index, entity_handle, client_entity, studio_hdr, bones, bone_count, now_seconds, computed_bits);
        live_.remove(entity_index);
        instantiate_ragdoll(ev, client_entity, studio_hdr, bones, bone_count, now_seconds, RagdollMode::Dead, KnockbackKind::Flight,
                            computed_bits);
        if (ActiveRagdoll* r = find_ragdoll(entity_index)) write_ragdoll_bones(*r, bones, bone_count, 1.0f, 1.0f, false);
        return;
    }

    // 3. Pending knockback -> Knockback ragdoll.
    auto pkb = pending_knockbacks_.find(entity_index);
    if (pkb != pending_knockbacks_.end()) {
        PendingKnockback k = pkb->second;
        if (k.ev.entity_handle == 0xFFFFFFFFu) k.ev.entity_handle = entity_handle;
        pending_knockbacks_.erase(pkb);
        live_.drop_queued_hits(entity_index);
        if (live_.size() != 0) apply_live(entity_index, entity_handle, client_entity, studio_hdr, bones, bone_count, now_seconds, computed_bits);
        live_.remove(entity_index);
        instantiate_ragdoll(k.ev, client_entity, studio_hdr, bones, bone_count, now_seconds, RagdollMode::Knockback, k.kind,
                            computed_bits);
        if (ActiveRagdoll* r = find_ragdoll(entity_index)) {
            r->kb_down = k.down;
            r->kb_down_time = k.down_time;
            r->kb_down_duration = k.down_duration;
            write_ragdoll_bones(*r, bones, bone_count, 1.0f, 1.0f, false);
        }
        return;
    }

    // 5. Fallback safety net: if an NPC we already saw alive turned into a VTMB client ragdoll (m_nRenderFX == 23 &&
    // m_pRagdoll != 0) without a kill event (e.g. stealth kill, feeding drain, or scripted death bypassing TakeDamage),
    // adopt it immediately as a Dead Jolt ragdoll from its live pose. Pre-placed map corpses were never seen alive.
    if (pose_history_.count(entity_index) != 0 && is_client_ragdoll(client_entity)) {
        KillEvent ev;
        ev.entity_index = entity_index;
        ev.entity_handle = entity_handle;
        pending_knockbacks_.erase(entity_index);
        live_.remove(entity_index);
        instantiate_ragdoll(ev, client_entity, studio_hdr, bones, bone_count, now_seconds, RagdollMode::Dead, KnockbackKind::Flight,
                            computed_bits);
        if (ActiveRagdoll* r = find_ragdoll(entity_index)) write_ragdoll_bones(*r, bones, bone_count, 1.0f, 1.0f, false);
        return;
    }

    // 6. Otherwise, capture a lightweight 2-frame pose history for velocity handoff (cap map size at 64 entities), and
    // (v0.7.2) which bones this pass really built.
    if (studio_hdr) {
        auto pit = bone_parents_.find(studio_hdr);
        if (pit == bone_parents_.end() && bone_parents_.size() < 512) {
            std::vector<int> parents;
            if (!read_studio_parents(studio_hdr, parents)) parents.clear();
            pit = bone_parents_.emplace(studio_hdr, std::move(parents)).first;
        }
        if (pit != bone_parents_.end()) {
            note_built_bones(entity_index, entity_handle, studio_hdr, bones, bone_count, computed_bits, pit->second, now_seconds);
        }
    }
    // v0.8.1: hit reactions and smooth stumbles (after note_built_bones, which wants the game's own matrices; before the
    // pose history, so a body that starts now moves the way it was seen to move).
    apply_live(entity_index, entity_handle, client_entity, studio_hdr, bones, bone_count, now_seconds, computed_bits);
    record_pose_history(entity_index, entity_handle, studio_hdr, bones, bone_count, now_seconds);
}

// ---- v0.6.0: interactive corpses, the player's body, impact sounds ----

std::uint32_t PhysicsWorld::next_random() {
    rng_ ^= rng_ << 13;
    rng_ ^= rng_ >> 17;
    rng_ ^= rng_ << 5;
    return rng_;
}

std::uint8_t PhysicsWorld::compute_flags(const ActiveRagdoll& r) const {
    if (!r.ragdoll || !r.in_world) return 0;
    const CorpseTuning& c = tuning_.corpse;
    // v0.7.0: a body the player keeps walking into is shoved until its center has travelled player_push_distance, then
    // waded through (no bulldozing across the room). The allowance comes back over time, also while the player stands in
    // or walks over the body, so stepping over it always kicks the limbs again (v0.6.0 waited until the player stood
    // clear, which locked a body out for as long as the player walked or crouched on it).
    const std::uint8_t push = static_cast<std::uint8_t>(kFlagPlayer | (r.shove_locked ? kFlagLimbsOnly : kFlagPushNow));
    if (r.mode == RagdollMode::Dead) {
        if (drag_.active && r.entity_index == drag_.entity_index) {
            return static_cast<std::uint8_t>(kFlagSound | kFlagCorpse);
        }
        return static_cast<std::uint8_t>(kFlagSound | kFlagCorpse | (c.player_nudge ? push : 0));
    }
    if (r.mode == RagdollMode::Knockback) {
        const bool lying = r.kb_down || r.kb_grounded;
        return static_cast<std::uint8_t>(kFlagSound | (c.player_nudge && c.nudge_knockdowns && lying ? push : 0));
    }
    return 0; // flinching / getting up: the game's animation is in charge
}

void PhysicsWorld::refresh_contact_flags() {
    if (contact_flags_.size() != static_cast<std::size_t>(kMaxEntities)) contact_flags_.assign(static_cast<std::size_t>(kMaxEntities), 0);
    if (contact_limb_kg_.size() != static_cast<std::size_t>(kMaxEntities)) contact_limb_kg_.assign(static_cast<std::size_t>(kMaxEntities), 0.0f);
    if (contact_hand_mask_.size() != static_cast<std::size_t>(kMaxEntities)) contact_hand_mask_.assign(static_cast<std::size_t>(kMaxEntities), 0u);
    for (std::int32_t idx : flagged_entities_) {
        contact_flags_[static_cast<std::size_t>(idx)] = 0;
        contact_hand_mask_[static_cast<std::size_t>(idx)] = 0u;
    }
    flagged_entities_.clear();
    for (const auto& r : ragdolls_) {
        if (r.entity_index <= 1 || r.entity_index >= kMaxEntities) continue;
        const std::uint8_t f = compute_flags(r);
        if (!f) continue;
        contact_flags_[static_cast<std::size_t>(r.entity_index)] = f;
        flagged_entities_.push_back(r.entity_index);
        std::uint32_t hands = 0;
        if (r.tmpl) {
            for (std::size_t pi = 0; pi < r.tmpl->parts.size() && pi < 32; ++pi) {
                if (r.tmpl->parts[pi].kind == LimbKind::Hand) hands |= 1u << pi;
            }
        }
        contact_hand_mask_[static_cast<std::size_t>(r.entity_index)] = hands;
        if ((f & kFlagLimbsOnly) && r.tmpl && r.ragdoll) {
            // Half the heaviest part, read from the live bodies (the mass scale may have changed since the spawn).
            float heaviest = 0.0f;
            const JPH::BodyLockInterface& li = physics_->GetBodyLockInterface();
            const int np = static_cast<int>(r.tmpl->parts.size());
            for (int pi = 0; pi < np; ++pi) {
                JPH::BodyLockRead lock(li, r.ragdoll->GetBodyID(pi));
                if (!lock.Succeeded() || !lock.GetBody().IsDynamic()) continue;
                const float inv = lock.GetBody().GetMotionProperties()->GetInverseMass();
                if (inv > 0.0f) heaviest = std::max(heaviest, 1.0f / inv);
            }
            contact_limb_kg_[static_cast<std::size_t>(r.entity_index)] = 0.5f * heaviest + 1e-3f;
        }
    }
}

bool PhysicsWorld::player_can_push(std::int32_t entity_index) const {
    for (const auto& r : ragdolls_) {
        if (r.entity_index == entity_index) return (compute_flags(r) & kFlagPlayer) != 0;
    }
    return false;
}

void PhysicsWorld::set_player(const PlayerProxy& p) {
    player_target_ = p;
    if (!std::isfinite(p.origin[0]) || !std::isfinite(p.origin[1]) || !std::isfinite(p.origin[2]) || !std::isfinite(p.height)) {
        player_target_.valid = false;
    }
}

void PhysicsWorld::remove_player_body() {
    if (!physics_ || player_body_.IsInvalid()) return;
    JPH::BodyInterface& bi = physics_->GetBodyInterface();
    bi.RemoveBody(player_body_);
    bi.DestroyBody(player_body_);
    player_body_ = JPH::BodyID();
    player_half_height_ = 0.0f;
}

// The player as an upright kinematic cylinder from just above the feet to the top of the head. Jolt's cylinder is along Y,
// the body is turned so it stands along Z. Within a frame the body moves on a straight line to where the player is now,
// split over the frame's substeps (its velocity is the player's real one), never faster than player_nudge_max_speed: the
// rest is a jump without velocity, which the contact listener turns into passing through limbs instead of hitting them.
void PhysicsWorld::drive_player(int substep, int substeps, float dt) {
    player_move_vel_ = JPH::Vec3::sZero();
    const CorpseTuning& c = tuning_.corpse;
    if (!initialized_ || !player_target_.valid || !c.player_nudge) {
        remove_player_body();
        return;
    }
    JPH::BodyInterface& bi = physics_->GetBodyInterface();
    const JPH::Quat upright = JPH::Quat::sRotation(JPH::Vec3::sAxisX(), 0.5f * JPH::JPH_PI);
    const float radius = c.player_radius * kSourceToJolt;
    const float lift = c.player_lift * kSourceToJolt;
    const float height = std::clamp(player_target_.height, 24.0f, 96.0f) * kSourceToJolt;
    const float half = std::max(0.10f, 0.5f * (height - lift));
    const JPH::RVec3 target = JPH::RVec3(source_pos_to_jolt(player_target_.origin)) + JPH::RVec3(0.0f, 0.0f, lift + half);

    // A sharp lower rim (convex radius 5 mm): a rounded one meets limbs lying flat with a downward contact normal.
    if (player_body_.IsInvalid()) {
        JPH::RefConst<JPH::Shape> shape = new JPH::CylinderShape(half, radius, 0.005f);
        JPH::BodyCreationSettings bcs(shape, target, upright, JPH::EMotionType::Kinematic, Layers::PLAYER);
        bcs.mUserData = kPlayerUserData;
        bcs.mFriction = 0.35f;
        bcs.mRestitution = 0.0f;
        player_body_ = bi.CreateAndAddBody(bcs, JPH::EActivation::DontActivate);
        player_half_height_ = half;
        player_radius_m_ = radius;
        player_from_ = target;
        return;
    }
    if (std::fabs(half - player_half_height_) > 0.025f || std::fabs(radius - player_radius_m_) > 1e-3f) { // crouched / stood up
        bi.SetShape(player_body_, new JPH::CylinderShape(half, radius, 0.005f), false, JPH::EActivation::DontActivate);
        player_half_height_ = half;
        player_radius_m_ = radius;
    }
    const float f = substeps > 0 ? static_cast<float>(substep) / static_cast<float>(substeps) : 1.0f;
    const JPH::RVec3 goal = player_from_ + (target - player_from_) * f;
    const JPH::RVec3 cur = bi.GetPosition(player_body_);
    const JPH::Vec3 d = JPH::Vec3(goal - cur);
    const float dist = d.Length();
    if (dt <= 0.0f || !std::isfinite(dist) || dist > 1.2f) { // no step, a teleport, a level change
        bi.SetPositionAndRotation(player_body_, goal, upright, JPH::EActivation::DontActivate);
        bi.SetLinearVelocity(player_body_, JPH::Vec3::sZero());
        return;
    }
    JPH::Vec3 hvel(d.GetX() / dt, d.GetY() / dt, 0.0f);
    const float hspd = hvel.Length();
    if (std::isfinite(hspd) && hspd > 1e-3f) {
        if (hspd > c.player_nudge_max_speed) hvel *= c.player_nudge_max_speed / hspd;
        player_move_vel_ = hvel;
    }
    const float max_step = c.player_nudge_max_speed * dt;
    if (dist > max_step) {
        bi.SetPosition(player_body_, goal - JPH::RVec3(d * (max_step / dist)), JPH::EActivation::DontActivate);
    }
    bi.MoveKinematic(player_body_, goal, upright, dt);
}

// v0.8.1: how the player's legs move each part of a dead body. A shin that meets a forearm flicks it aside; the same shin
// barely drags a chest: `share` of the walking speed the part may reach, its top speed (m/s) and how hard it can be driven
// (m/s^2; on the floor friction takes about 6 m/s^2 of that).
struct NudgeFeel {
    float share, top, accel;
};

static NudgeFeel nudge_feel(LimbKind k) {
    switch (k) {
    case LimbKind::Forearm: return {0.60f, 2.00f, 50.0f};
    case LimbKind::UpperArm: return {0.48f, 1.60f, 38.0f};
    case LimbKind::Calf: return {0.48f, 1.60f, 38.0f};
    case LimbKind::Thigh: return {0.36f, 1.10f, 26.0f};
    case LimbKind::Head: return {0.40f, 1.30f, 30.0f};
    case LimbKind::Spine: return {0.27f, 0.85f, 20.0f};
    case LimbKind::Pelvis: return {0.25f, 0.80f, 20.0f};
    default: return {0.40f, 1.30f, 30.0f};
    }
}

// All the force the player's legs put into one body at once (N). A grown body on the floor takes about 450 N to drag.
constexpr float kLegForce = 700.0f;

// Foot/leg sweep across corpses: the player's body is a sensor for them (see ContactRelay), and this is what moves them:
// every part the legs overlap is driven horizontally (limbs with a slight lift, so they slide over the floor and are never
// pressed into it) towards a speed that depends on what it is, with limited force, so walking into a body moves its arms
// and legs, rocks the rest, and only slowly drags the weight of the trunk.
void PhysicsWorld::nudge_corpses_under_player(float dt) {
    const CorpseTuning& c = tuning_.corpse;
    if (!initialized_ || !c.player_nudge || !player_target_.valid || player_body_.IsInvalid() || dt <= 0.0f) return;
    const float pspd = player_move_vel_.Length();
    if (!std::isfinite(pspd) || pspd < 0.15f) return;

    const JPH::Vec3 move_dir = player_move_vel_ / pspd;
    JPH::BodyInterface& bi = physics_->GetBodyInterface();
    const JPH::RVec3 body_pos = bi.GetPosition(player_body_);
    const float px = static_cast<float>(body_pos.GetX()), py = static_cast<float>(body_pos.GetY());
    const float feet_z = static_cast<float>(body_pos.GetZ()) - player_half_height_ - c.player_lift * kSourceToJolt;
    const float head_z = static_cast<float>(body_pos.GetZ()) + player_half_height_;
    const float pr = player_radius_m_ + 0.06f; // 6 cm boot reach around the cylinder rim

    const JPH::BodyLockInterface& li = physics_->GetBodyLockInterface();
    const float mass_scale = std::clamp(tuning_.ragdoll.mass_scale, 0.2f, 5.0f);

    for (auto& r : ragdolls_) {
        if (!r.ragdoll || !r.in_world || !r.tmpl) continue;
        if (r.entity_index <= 1 || r.entity_index >= kMaxEntities) continue;
        const std::uint8_t flags = contact_flags_[static_cast<std::size_t>(r.entity_index)];
        if ((flags & kFlagPlayer) == 0) continue;
        const bool limbs_only = (flags & kFlagLimbsOnly) != 0 && (flags & kFlagPushNow) == 0;
        const float max_limb_kg = limbs_only ? contact_limb_kg_[static_cast<std::size_t>(r.entity_index)] : 1e9f;

        bool overlapped = false;
        bool pushed_any = false;
        const float heavy = std::clamp(c.weight, 0.25f, 4.0f);
        // A running leg meets a body harder, though for a shorter time. And the first moment a leg meets it is a bump:
        // harder than the steady push that follows.
        const float hurry = std::clamp(pspd / 2.5f, 1.0f, 1.5f) * (sim_time_ - r.impact_time < 0.16 ? 1.6f : 1.0f);
        struct Push {
            JPH::BodyID body;
            JPH::Vec3 impulse;
        };
        Push list[32];
        int pushes = 0;
        float force = 0.0f; // N, all parts together
        const int np = static_cast<int>(r.tmpl->parts.size());
        for (int pi = 0; pi < np; ++pi) {
            const JPH::BodyID bid = r.ragdoll->GetBodyID(pi);
            const auto& pd = r.tmpl->parts[static_cast<std::size_t>(pi)];
            if (pd.kind == LimbKind::Hand) continue; // hands follow their forearm on the wrist (matches ContactRelay::player_may_touch)
            const JPH::RVec3 bpos = bi.GetCenterOfMassPosition(bid);
            const float bz = static_cast<float>(bpos.GetZ());
            if (bz < feet_z - 0.12f || bz > head_z + 0.05f) continue;

            const float dx = static_cast<float>(bpos.GetX()) - px;
            const float dy = static_cast<float>(bpos.GetY()) - py;
            const float d2 = dx * dx + dy * dy;
            const float part_r = std::max(pd.half_extents[0], std::max(pd.half_extents[1], pd.half_extents[2]));
            const float reach = pr + part_r;
            if (d2 > reach * reach) continue;

            overlapped = true;
            float part_mass = pd.mass_kg * mass_scale;
            {
                JPH::BodyLockRead lock(li, bid);
                if (!lock.Succeeded() || !lock.GetBody().IsDynamic()) continue;
                const float inv = lock.GetBody().GetMotionProperties()->GetInverseMass();
                if (inv > 0.0f) part_mass = 1.0f / inv;
            }
            if (limbs_only && part_mass > max_limb_kg) continue;

            const float d = std::sqrt(d2);
            const JPH::Vec3 out_dir = (d > 0.02f) ? JPH::Vec3(dx / d, dy / d, 0.0f) : move_dir;
            const float ahead = out_dir.Dot(move_dir);
            // Ahead/beside the foot: push mostly along the walk direction plus outward; underfoot/behind: sweep sideways aside
            // (v0.8.1: never back against the walk, which cancelled the push on a body the player was half way over).
            const float w_move = (ahead >= 0.0f) ? 0.65f : 0.40f;
            const JPH::Vec3 aside = ahead >= 0.0f ? out_dir : out_dir - move_dir * ahead;
            JPH::Vec3 push = move_dir * w_move + aside * (1.0f - w_move);
            push.SetZ(0.0f);
            const float pl = push.Length();
            push = (pl > 1e-3f) ? (push / pl) : move_dir;
            const bool trunk = pd.kind == LimbKind::Pelvis || pd.kind == LimbKind::Spine;
            push.SetZ(trunk ? 0.06f : 0.12f); // a slight lift so limbs slide over floor friction and are never pressed down
            push = push.Normalized();

            const NudgeFeel feel = nudge_feel(pd.kind);
            const float slow = limbs_only ? 0.65f : 1.0f;
            const float want = std::min({pspd * feel.share, feel.top, c.player_nudge_max_speed * 0.9f}) * slow / heavy;
            const float cur_along = bi.GetLinearVelocity(bid).Dot(push);
            if (cur_along < want && pushes < 32) {
                const float dv = std::min(want - cur_along, feel.accel * hurry / heavy * dt);
                list[pushes++] = {bid, push * (part_mass * dv)};
                force += part_mass * dv / dt;
            }
        }
        if (pushes > 0) {
            const float limit = kLegForce * hurry / heavy;
            const float scale = force > limit ? limit / force : 1.0f;
            r.ragdoll->Activate();
            for (int k = 0; k < pushes; ++k) bi.AddImpulse(list[k].body, list[k].impulse * scale);
            pushed_any = true;
        }
        if (overlapped || pushed_any) {
            std::lock_guard<std::mutex> lock(contact_mutex_);
            if (overlapped && player_overlap_.size() < 64) player_overlap_.push_back(r.entity_index);
            if (pushed_any && player_touched_.size() < 64) player_touched_.push_back(r.entity_index);
        }
    }
}

void PhysicsWorld::clamp_ragdoll_speed(ActiveRagdoll& r, float max_linear, float max_angular) {
    if (!r.tmpl || !r.ragdoll || !r.in_world) return;
    JPH::BodyInterface& bi = physics_->GetBodyInterface();
    const int np = static_cast<int>(r.tmpl->parts.size());
    for (int pi = 0; pi < np; ++pi) {
        const JPH::BodyID bid = r.ragdoll->GetBodyID(pi);
        JPH::Vec3 v = bi.GetLinearVelocity(bid);
        JPH::Vec3 w = bi.GetAngularVelocity(bid);
        const float lv = v.Length(), av = w.Length();
        bool changed = false;
        if (!std::isfinite(lv)) { v = JPH::Vec3::sZero(); changed = true; }
        else if (lv > max_linear) { v *= max_linear / lv; changed = true; }
        if (!std::isfinite(av)) { w = JPH::Vec3::sZero(); changed = true; }
        else if (av > max_angular) { w *= max_angular / av; changed = true; }
        if (changed) bi.SetLinearAndAngularVelocity(bid, v, w);
    }
}

// After every substep: corpses the player pushed keep a walking pace, and the impacts recorded by the listener become sounds
// when they are fast enough and the body (and the world) has been quiet long enough.
void PhysicsWorld::process_contacts() {
    raw_scratch_.clear();
    touched_scratch_.clear();
    overlap_scratch_.clear();
    {
        std::lock_guard<std::mutex> lock(contact_mutex_);
        raw_scratch_.swap(raw_impacts_);
        touched_scratch_.swap(player_touched_);
        overlap_scratch_.swap(player_overlap_);
    }

    auto unique = [](std::vector<std::int32_t>& v) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    };
    unique(overlap_scratch_);
    unique(touched_scratch_);
    // The shove allowance of every corpse the player can push: spent by the distance its center travels while the player
    // pushes it, refilled at half the allowance a second when clear of it, a tenth while still in it (wading, standing).
    const CorpseTuning& ct = tuning_.corpse;
    const float allowance = ct.player_push_distance;
    const float cap = std::max(1.0f, 1.2f * ct.player_nudge_max_speed);
    constexpr float kFixedDt = 1.0f / 60.0f;
    // v0.7.1: where the player is and goes (inches, horizontal), for the push strokes below.
    const bool have_player = !player_body_.IsInvalid() && player_target_.valid;
    JPH::Vec3 ppos = JPH::Vec3::sZero();
    if (have_player) ppos = JPH::Vec3(physics_->GetBodyInterface().GetPosition(player_body_)) * kJoltToSource;
    JPH::Vec3 pvel = player_move_vel_;
    pvel.SetZ(0.0f);
    const float pspd = pvel.Length();
    const bool moving = have_player && std::isfinite(pspd) && pspd > 0.12f;
    const JPH::Vec3 pdir = moving ? pvel / pspd : JPH::Vec3::sZero();
    for (auto& r : ragdolls_) {
        if (!r.ragdoll || !r.in_world || !r.tmpl) { r.shove_com_valid = false; continue; }
        if (r.shove_left < 0.0f || r.shove_left > allowance) r.shove_left = allowance;
        const bool touched = std::binary_search(touched_scratch_.begin(), touched_scratch_.end(), r.entity_index);
        const bool overlapped = std::binary_search(overlap_scratch_.begin(), overlap_scratch_.end(), r.entity_index);
        if (touched) r.last_nudge = sim_time_;
        // v0.7.1: push strokes. v0.7.0 refilled a used-up allowance at a tenth of it a second while the player stood in the
        // body, so stepping back (S) and in again (W) found it locked for up to 5 s (and the trunk a sensor meanwhile). A new
        // stroke - the player turns towards the body again (even a brief slow S reversal), or walks into it after standing
        // still - gives back half the allowance at once. Walking on in one direction never starts one, so a body is still
        // never carried across a room.
        bool pushing_in = false;
        if (have_player && (touched || overlapped || r.shove_locked || r.shove_left < allowance)) {
            const JPH::Vec3 com_now = ragdoll_com_inches(r);
            JPH::Vec3 to_body = com_now - ppos;
            to_body.SetZ(0.0f);
            const float near_len = to_body.Length();
            if (moving && near_len < 90.0f) {
                const bool toward = touched || overlapped || near_len < 24.0f || pdir.Dot(to_body) > 0.0f;
                const bool new_stroke = r.stroke_dir.LengthSq() < 0.25f || pdir.Dot(r.stroke_dir) < 0.35f ||
                                        (r.still_since >= 0.0 && sim_time_ - r.still_since >= 0.2);
                // The turn usually comes a step before the contact: the stroke waits for it (and is dropped on turning away).
                if (new_stroke) r.stroke_fresh = toward;
                else if (!toward) r.stroke_fresh = false;
                pushing_in = (touched || overlapped) && toward;
                if (r.stroke_fresh && pushing_in) {
                    r.stroke_fresh = false;
                    r.impact_time = sim_time_;
                    if (r.shove_locked || r.shove_left < 0.5f * allowance) {
                        r.shove_left = 0.5f * allowance;
                        r.shove_locked = false;
                        r.shove_com_valid = false; // measure this stroke from here
                    }
                }
                r.stroke_dir = pdir;
                r.still_since = -1.0;
            } else if (!moving && r.still_since < 0.0) {
                r.still_since = sim_time_;
            }
        }
        if (!touched && r.shove_left >= allowance && !r.shove_locked) { r.shove_com_valid = false; continue; }
        const JPH::Vec3 com = ragdoll_com_inches(r);
        if (touched && r.shove_locked) {
            // Only limbs are swung aside now; slow them to half the nudge speed, refill as if standing in the body.
            r.shove_left = std::min(allowance, r.shove_left + 0.1f * allowance * kFixedDt);
            if (r.shove_left >= 0.5f * allowance) r.shove_locked = false;
            if (sim_time_ - r.last_hit > 0.35) clamp_ragdoll_speed(r, 0.5f * cap, 8.0f);
        } else if (touched) {
            if (r.shove_com_valid) {
                const JPH::Vec3 d = com - r.shove_com;
                const float moved = std::sqrt(d.GetX() * d.GetX() + d.GetY() * d.GetY());
                if (std::isfinite(moved)) r.shove_left -= std::min(moved, 12.0f);
            }
            if (r.shove_left <= 0.0f) { r.shove_left = 0.0f; r.shove_locked = true; }
            if (sim_time_ - r.last_hit > 0.35) clamp_ragdoll_speed(r, cap, 10.0f); // a fresh shot keeps its speed
        } else {
            // Walking on into the body it comes back slowly; standing in it, stepping back or clear of it quickly.
            const float rate = (overlapped && pushing_in) ? 0.1f : 0.5f;
            r.shove_left = std::min(allowance, r.shove_left + rate * allowance * kFixedDt);
            if (r.shove_locked && r.shove_left >= 0.5f * allowance) r.shove_locked = false;
        }
        r.shove_com = com;
        r.shove_com_valid = true;
    }

    const ImpactSoundTuning& it = tuning_.impact;
    if (raw_scratch_.empty() || !it.enabled) return;
    std::sort(raw_scratch_.begin(), raw_scratch_.end(), [](const RawImpact& a, const RawImpact& b) { return a.speed > b.speed; });
    for (const RawImpact& ri : raw_scratch_) {
        if (ri.speed < it.min_speed) break; // sorted: the rest is slower
        if (sounds_this_frame_ >= it.max_per_frame) break;
        if (sim_time_ - last_global_sound_ < static_cast<double>(it.global_cooldown)) break;
        ActiveRagdoll* r = find_ragdoll(ri.entity_index);
        if (!r || sim_time_ - r->last_sound < static_cast<double>(it.cooldown)) continue;
        ImpactSound s;
        jolt_pos_to_source(ri.pos, s.pos);
        s.speed = ri.speed;
        s.hard = ri.speed >= it.hard_speed;
        const float span = std::max(0.1f, 1.5f * it.hard_speed - it.min_speed);
        const float t = std::clamp((ri.speed - it.min_speed) / span, 0.0f, 1.0f);
        s.volume = it.volume * (0.35f + 0.65f * t);
        s.pitch = 92 + static_cast<int>(next_random() % 17u); // 92..108
        s.variant = next_random();
        s.entity_index = ri.entity_index;
        s.time = sim_time_;
        r->last_sound = sim_time_;
        last_global_sound_ = sim_time_;
        ++sounds_this_frame_;
        if (impact_sounds_.size() < 32) impact_sounds_.push_back(s);
    }
}

JPH::Vec3 PhysicsWorld::ragdoll_com_inches(const ActiveRagdoll& r) const {
    if (!r.tmpl || !r.ragdoll) return JPH::Vec3::sZero();
    const JPH::BodyInterface& bi = physics_->GetBodyInterface();
    float mass = 0.0f;
    JPH::Vec3 com = JPH::Vec3::sZero();
    const int np = static_cast<int>(r.tmpl->parts.size());
    for (int pi = 0; pi < np; ++pi) {
        const float m = r.tmpl->parts[static_cast<std::size_t>(pi)].mass_kg;
        mass += m;
        com += JPH::Vec3(bi.GetCenterOfMassPosition(r.ragdoll->GetBodyID(pi))) * m;
    }
    return mass > 0.0f ? com * (kJoltToSource / mass) : JPH::Vec3::sZero();
}

void PhysicsWorld::take_impact_sounds(std::vector<ImpactSound>& out) {
    out.clear();
    out.swap(impact_sounds_);
}

PhysicsWorld::ActiveRagdoll* PhysicsWorld::ragdoll_of_body(const JPH::BodyID& id, int* part_out) {
    if (id.IsInvalid()) return nullptr;
    const JPH::uint64 u = physics_->GetBodyInterface().GetUserData(id);
    if (u <= 1 || u >= static_cast<JPH::uint64>(kMaxEntities)) return nullptr;
    ActiveRagdoll* r = find_ragdoll(static_cast<std::int32_t>(u));
    if (!r || !r->tmpl || !r->ragdoll) return nullptr;
    const int np = static_cast<int>(r->tmpl->parts.size());
    for (int pi = 0; pi < np; ++pi) {
        if (r->ragdoll->GetBodyID(pi) == id) {
            if (part_out) *part_out = pi;
            return r;
        }
    }
    return nullptr;
}

// The first thing on the ray counts: a wall, a door or a live NPC's ragdoll in front of a corpse shields it. When the exact
// ray reaches no corpse, a thin sphere (shot_radius) is swept along the same line up to the first thing the ray hit, so a
// shot that grazes a thin arm lying on the floor still catches it (the game's bullets hit its own, coarser hit boxes).
// v0.7.1: like the game's bullets (MASK_SHOT, no CONTENTS_GRATE) the ray passes grates, and a solid the ray starts inside
// (the camera in a door's or a prop's box, a third-person camera pressed into a wall) does not stop it: v0.7.0 treated such
// a box as hit at distance 0, so every shot from there missed every corpse.
bool PhysicsWorld::cast_corpse_ray(const JPH::RVec3& from, const JPH::Vec3& dir_unit, float range_m, CorpseRayHit& out, bool record_trace) {
    out = CorpseRayHit{};
    if (record_trace) ++shot_trace_.rays;
    const JPH::RRayCast ray(from, dir_unit * range_m);
    JPH::RayCastSettings rs;
    rs.mTreatConvexAsSolid = false;
    rs.SetBackFaceMode(JPH::EBackFaceMode::IgnoreBackFaces);
    JPH::AllHitCollisionCollector<JPH::CastRayCollector> col;
    const RayLayerFilter layers;
    physics_->GetNarrowPhaseQuery().CastRay(ray, rs, col, JPH::BroadPhaseLayerFilter(), layers);
    col.Sort();
    float clear = 1.0f; // fraction of the ray that is free
    const JPH::BodyLockInterfaceNoLock& bli = physics_->GetBodyLockInterfaceNoLock();
    for (const JPH::RayCastResult& hit : col.mHits) {
        int part = -1;
        ActiveRagdoll* r = ragdoll_of_body(hit.mBodyID, &part);
        int blocker = ShotTrace::Other, blocker_entity = -1;
        if (r && part >= 0) {
            if (r->mode == RagdollMode::Dead && r->in_world) {
                out.r = r;
                out.part = part;
                out.at = ray.GetPointOnRay(hit.mFraction);
                if (record_trace) ++shot_trace_.hits;
                return true;
            }
            blocker = ShotTrace::LiveRagdoll;
            blocker_entity = r->entity_index;
        } else {
            const JPH::Body* b = bli.TryGetBody(hit.mBodyID);
            if (b && hit.mBodyID == world_body_id_) {
                if (b->GetShape()->GetMaterial(hit.mSubShapeID2) == shot_through_material()) {
                    if (record_trace) ++shot_trace_.passed;
                    continue; // a grate: the bullet flies on
                }
                blocker = ShotTrace::World;
            } else if (b && (b->GetUserData() & 0xFFFFFFFF00000000ull) == kPropUserDataTag) {
                blocker = ShotTrace::Prop;
                blocker_entity = static_cast<int>(b->GetUserData() & 0xFFFFFFFFull);
            }
        }
        clear = hit.mFraction;
        if (record_trace && shot_trace_.blocker == ShotTrace::None) {
            shot_trace_.blocker = blocker;
            shot_trace_.blocker_entity = blocker_entity;
            shot_trace_.blocker_dist = hit.mFraction * range_m * kJoltToSource;
        }
        break;
    }
    const float radius = tuning_.corpse.shot_radius * kSourceToJolt;
    const float sweep_len = clear * range_m;
    if (radius <= 1e-3f || sweep_len <= 0.05f) return false;
    class RagdollsOnly final : public JPH::ObjectLayerFilter {
    public:
        bool ShouldCollide(JPH::ObjectLayer l) const override { return l == Layers::MOVING; }
    } ragdolls;
    const JPH::RefConst<JPH::Shape> sphere = new JPH::SphereShape(radius);
    const JPH::RShapeCast cast = JPH::RShapeCast::sFromWorldTransform(
        sphere.GetPtr(), JPH::Vec3::sReplicate(1.0f), JPH::RMat44::sTranslation(from), dir_unit * sweep_len);
    JPH::ShapeCastSettings settings;
    JPH::ClosestHitCollisionCollector<JPH::CastShapeCollector> collector;
    physics_->GetNarrowPhaseQuery().CastShape(cast, settings, JPH::RVec3::sZero(), collector, JPH::BroadPhaseLayerFilter(), ragdolls);
    if (!collector.HadHit()) return false;
    int part = -1;
    ActiveRagdoll* r = ragdoll_of_body(collector.mHit.mBodyID2, &part);
    if (!r || r->mode != RagdollMode::Dead || !r->in_world || part < 0) return false;
    out.r = r;
    out.part = part;
    out.at = JPH::RVec3(collector.mHit.mContactPointOn2);
    if (record_trace) ++shot_trace_.hits;
    return true;
}

// ---- v0.8.6: Skyrim-style body dragging ----
JPH::RVec3 PhysicsWorld::clamp_drag_target(const JPH::RVec3& eye_m, const JPH::Vec3& dir_unit, float hold_dist_m, float feet_z_m) const {
    JPH::RVec3 desired = eye_m + JPH::RVec3(dir_unit * hold_dist_m);
    const float min_z = feet_z_m + 0.35f;
    const float max_z = std::max(min_z + 0.10f, static_cast<float>(eye_m.GetZ()) + 0.65f);
    desired.SetZ(std::clamp(static_cast<float>(desired.GetZ()), min_z, max_z));

    const JPH::Vec3 span = JPH::Vec3(desired - eye_m);
    const float span_len = span.Length();
    if (!physics_ || !std::isfinite(span_len) || span_len < 0.05f) return desired;

    const JPH::RRayCast ray(eye_m, span);
    JPH::RayCastSettings rs;
    rs.mTreatConvexAsSolid = false;
    rs.SetBackFaceMode(JPH::EBackFaceMode::IgnoreBackFaces);
    JPH::AllHitCollisionCollector<JPH::CastRayCollector> col;
    const RayLayerFilter layers;
    physics_->GetNarrowPhaseQuery().CastRay(ray, rs, col, JPH::BroadPhaseLayerFilter(), layers);
    col.Sort();

    const JPH::BodyLockInterfaceNoLock& bli = physics_->GetBodyLockInterfaceNoLock();
    for (const JPH::RayCastResult& hit : col.mHits) {
        const JPH::Body* b = bli.TryGetBody(hit.mBodyID);
        if (!b) continue;
        // Skip ragdoll bodies so other corpses don't pull the hand target back.
        if (entity_of(*b) > 1) continue;
        const float hit_dist = hit.mFraction * span_len;
        const float safe_dist = std::max(0.35f, hit_dist - 0.24f);
        JPH::RVec3 safe = eye_m + JPH::RVec3(span * (safe_dist / span_len));
        // Only lift above floor if the wall/obstacle is not a low ceiling directly overhead.
        if (static_cast<float>(safe.GetZ()) < min_z && span.GetZ() <= 0.1f) {
            safe.SetZ(min_z);
        }
        return safe;
    }
    return desired;
}

bool PhysicsWorld::start_drag_corpse(const float eye[3], const float dir[3], const float feet[3], DragTargetInfo* out) {
    if (!initialized_ || !tuning_.corpse.drag_corpses || !eye || !dir || !feet) return false;
    for (int k = 0; k < 3; ++k) {
        if (!std::isfinite(eye[k]) || !std::isfinite(dir[k]) || !std::isfinite(feet[k])) return false;
    }
    JPH::Vec3 d(dir[0], dir[1], dir[2]);
    const float dlen = d.Length();
    if (!std::isfinite(dlen) || dlen < 1e-4f) return false;
    d /= dlen;

    const JPH::RVec3 eye_m(source_pos_to_jolt(eye));
    const float reach_m = tuning_.corpse.drag_reach * kSourceToJolt;
    CorpseRayHit hit;
    if (!cast_corpse_ray(eye_m, d, reach_m, hit, false)) return false;
    if (!hit.r || hit.r->mode != RagdollMode::Dead || !hit.r->in_world || !hit.r->tmpl || !hit.r->ragdoll) return false;

    int part = hit.part;
    const int np = static_cast<int>(hit.r->tmpl->parts.size());
    if (part < 0 || part >= np) return false;
    // Promote Hand grabs to parent Forearm (anchored at wrist end) so 2 kg hands never tear off wrists.
    if (hit.r->tmpl->parts[static_cast<std::size_t>(part)].kind == LimbKind::Hand) {
        const int par = hit.r->tmpl->parts[static_cast<std::size_t>(part)].parent_part;
        if (par >= 0 && par < np) part = par;
    }

    const JPH::BodyInterface& bi = physics_->GetBodyInterface();
    const JPH::BodyID bid = hit.r->ragdoll->GetBodyID(part);
    const JPH::RVec3 com = bi.GetCenterOfMassPosition(bid);
    const JPH::Quat rot = bi.GetRotation(bid);
    JPH::Vec3 local_anchor = rot.Conjugated() * JPH::Vec3(hit.at - com);
    const auto& pd = hit.r->tmpl->parts[static_cast<std::size_t>(part)];
    const float max_r = std::max(pd.half_extents[0], std::max(pd.half_extents[1], pd.half_extents[2])) * 0.75f;
    const float alen = local_anchor.Length();
    if (!std::isfinite(alen)) {
        local_anchor = JPH::Vec3::sZero();
    } else if (alen > max_r && max_r > 1e-3f) {
        local_anchor *= max_r / alen;
    }

    const float hit_dist_m = JPH::Vec3(hit.at - eye_m).Length();
    const float hold_dist_m = std::clamp(hit_dist_m, 0.90f, std::min(1.50f, std::max(0.95f, reach_m * 0.85f)));
    const float feet_z_m = feet[2] * kSourceToJolt;

    drag_.active = true;
    drag_.entity_index = hit.r->entity_index;
    drag_.entity_handle = hit.r->entity_handle;
    drag_.part = part;
    drag_.local_anchor = local_anchor;
    drag_.hold_dist_m = hold_dist_m;
    drag_.feet_z_m = feet_z_m;
    drag_.target_m = clamp_drag_target(eye_m, d, hold_dist_m, feet_z_m);

    hit.r->ragdoll->Activate();
    hit.r->floor_checked_asleep = false;
    hit.r->last_nudge = sim_time_;

    if (out) {
        out->entity_index = drag_.entity_index;
        out->entity_handle = drag_.entity_handle;
        out->part = drag_.part;
        const JPH::RVec3 grab_world = com + JPH::RVec3(rot * drag_.local_anchor);
        jolt_pos_to_source(grab_world, out->grab_pos);
        jolt_pos_to_source(bi.GetCenterOfMassPosition(hit.r->ragdoll->GetBodyID(0)), out->pelvis_pos);
    }
    return true;
}

bool PhysicsWorld::update_drag_corpse(const float eye[3], const float dir[3], const float feet[3], DragTargetInfo* out) {
    if (!drag_.active || !initialized_ || !tuning_.corpse.drag_corpses) {
        stop_drag_corpse();
        return false;
    }
    ActiveRagdoll* r = find_ragdoll(drag_.entity_index);
    if (!r || !r->ragdoll || !r->in_world || !r->tmpl || r->mode != RagdollMode::Dead ||
        drag_.part < 0 || drag_.part >= static_cast<int>(r->tmpl->parts.size())) {
        stop_drag_corpse();
        return false;
    }
    if (!eye || !dir || !feet) { stop_drag_corpse(); return false; }
    for (int k = 0; k < 3; ++k) {
        if (!std::isfinite(eye[k]) || !std::isfinite(dir[k]) || !std::isfinite(feet[k])) {
            stop_drag_corpse();
            return false;
        }
    }
    JPH::Vec3 d(dir[0], dir[1], dir[2]);
    const float dlen = d.Length();
    if (!std::isfinite(dlen) || dlen < 1e-4f) { stop_drag_corpse(); return false; }
    d /= dlen;

    const JPH::RVec3 eye_m(source_pos_to_jolt(eye));
    drag_.feet_z_m = feet[2] * kSourceToJolt;
    drag_.target_m = clamp_drag_target(eye_m, d, drag_.hold_dist_m, drag_.feet_z_m);

    const JPH::BodyInterface& bi = physics_->GetBodyInterface();
    const JPH::BodyID bid = r->ragdoll->GetBodyID(drag_.part);
    const JPH::RVec3 com = bi.GetCenterOfMassPosition(bid);
    const JPH::Quat rot = bi.GetRotation(bid);
    const JPH::RVec3 grab_world = com + JPH::RVec3(rot * drag_.local_anchor);
    const float stretch_m = JPH::Vec3(drag_.target_m - grab_world).Length();
    if (!std::isfinite(stretch_m) || stretch_m > tuning_.corpse.drag_break_distance * kSourceToJolt) {
        stop_drag_corpse();
        return false;
    }

    if (out) {
        out->entity_index = drag_.entity_index;
        out->entity_handle = r->entity_handle;
        out->part = drag_.part;
        jolt_pos_to_source(grab_world, out->grab_pos);
        jolt_pos_to_source(bi.GetCenterOfMassPosition(r->ragdoll->GetBodyID(0)), out->pelvis_pos);
    }
    return true;
}

void PhysicsWorld::stop_drag_corpse() {
    if (drag_.active && initialized_ && physics_) {
        if (ActiveRagdoll* r = find_ragdoll(drag_.entity_index)) {
            r->drag_released_at = sim_time_;
            if (r->ragdoll && r->in_world && r->tmpl) {
                JPH::BodyInterface& bi = physics_->GetBodyInterface();
                const int np = static_cast<int>(r->tmpl->parts.size());
                for (int pi = 0; pi < np; ++pi) {
                    const JPH::BodyID bid = r->ragdoll->GetBodyID(pi);
                    JPH::Vec3 v = bi.GetLinearVelocity(bid);
                    JPH::Vec3 w = bi.GetAngularVelocity(bid);
                    const float lv = v.Length();
                    if (!std::isfinite(lv)) v = JPH::Vec3::sZero();
                    else if (lv > 1.4f) v *= 1.4f / lv;
                    if (!std::isfinite(w.LengthSq())) w = JPH::Vec3::sZero();
                    else w *= 0.40f;
                    bi.SetLinearAndAngularVelocity(bid, v, w);
                }
            }
        }
    }
    drag_ = CorpseDragState{};
}

void PhysicsWorld::step_drag_corpse(float dt) {
    if (!drag_.active || !initialized_ || !tuning_.corpse.drag_corpses || dt <= 0.0f) return;
    ActiveRagdoll* r = find_ragdoll(drag_.entity_index);
    if (!r || !r->ragdoll || !r->in_world || !r->tmpl || r->mode != RagdollMode::Dead ||
        drag_.part < 0 || drag_.part >= static_cast<int>(r->tmpl->parts.size())) {
        stop_drag_corpse();
        return;
    }

    r->ragdoll->Activate();
    r->floor_checked_asleep = false;

    JPH::BodyInterface& bi = physics_->GetBodyInterface();
    const JPH::BodyLockInterface& li = physics_->GetBodyLockInterface();
    const float mass_scale = std::clamp(tuning_.ragdoll.mass_scale, 0.2f, 5.0f);
    auto body_mass = [&](int pi) -> float {
        float m = r->tmpl->parts[static_cast<std::size_t>(pi)].mass_kg * mass_scale;
        JPH::BodyLockRead lock(li, r->ragdoll->GetBodyID(pi));
        if (lock.Succeeded() && lock.GetBody().IsDynamic()) {
            const float inv = lock.GetBody().GetMotionProperties()->GetInverseMass();
            if (inv > 0.0f) m = 1.0f / inv;
        }
        return std::max(m, 0.5f);
    };

    const JPH::BodyID bid = r->ragdoll->GetBodyID(drag_.part);
    const JPH::RVec3 com = bi.GetCenterOfMassPosition(bid);
    const JPH::Quat rot = bi.GetRotation(bid);
    const JPH::Vec3 vel = bi.GetLinearVelocity(bid);
    const JPH::Vec3 ang_vel = bi.GetAngularVelocity(bid);
    const JPH::Vec3 r_arm = rot * drag_.local_anchor;
    const JPH::RVec3 grab_world = com + JPH::RVec3(r_arm);
    const JPH::Vec3 err = JPH::Vec3(drag_.target_m - grab_world);
    const float err_len = err.Length();
    if (!std::isfinite(err_len) || err_len > tuning_.corpse.drag_break_distance * kSourceToJolt) {
        stop_drag_corpse();
        return;
    }

    const float strength = std::clamp(tuning_.corpse.drag_strength, 0.25f, 3.0f);
    const float grav = 9.81f * tuning_.gravity_scale;
    const float part_mass = body_mass(drag_.part);
    const JPH::Vec3 point_vel = vel + ang_vel.Cross(r_arm);

    // Critically-damped spring on the grabbed part (with gravity compensation so the held limb lifts smoothly).
    const float stiff = 36.0f * strength;
    const float damp = 10.5f * std::sqrt(strength);
    JPH::Vec3 a_part = err * stiff - point_vel * damp + JPH::Vec3(0.0f, 0.0f, grav);
    const float max_accel = 48.0f * strength;
    const float alen = a_part.Length();
    if (std::isfinite(alen) && alen > max_accel) a_part *= max_accel / alen;
    JPH::Vec3 f_part = a_part * part_mass;
    const float max_f = (650.0f + 22.0f * part_mass) * strength;
    const float flen = f_part.Length();
    if (std::isfinite(flen) && flen > max_f) f_part *= max_f / flen;
    if (std::isfinite(f_part.LengthSq())) {
        bi.AddImpulse(bid, f_part * dt, com + JPH::RVec3(r_arm * 0.35f));
    }

    // Smooth angular damping across the whole carried body so limbs hang heavy and never wind up spin/twist
    // that rebounds into twitching when dropped.
    const int np = static_cast<int>(r->tmpl->parts.size());
    const float grab_ang_damp = std::exp(-7.0f * dt);
    const float limb_ang_damp = std::exp(-3.5f * dt);
    for (int pi = 0; pi < np; ++pi) {
        const JPH::BodyID pbid = r->ragdoll->GetBodyID(pi);
        const JPH::Vec3 pw = bi.GetAngularVelocity(pbid);
        if (std::isfinite(pw.LengthSq())) {
            bi.SetAngularVelocity(pbid, pw * (pi == drag_.part ? grab_ang_damp : limb_ang_damp));
        }
    }

    // Gentle trailing assist on the heavy trunk (pelvis/spine) proportional strictly to drag lag `err`,
    // never hoisting a stationary pelvis upward into the chest when the player holds the body still.
    const float h_err_len = std::hypot(err.GetX(), err.GetY());
    const float move_factor = std::clamp(h_err_len / 0.10f, 0.0f, 1.0f);
    const float lift_share = std::max(move_factor * 0.65f, std::clamp(err.GetZ() / 0.22f, 0.0f, 0.72f));
    for (int pi = 0; pi < np; ++pi) {
        if (pi == drag_.part) continue;
        const LimbKind k = r->tmpl->parts[static_cast<std::size_t>(pi)].kind;
        if (k != LimbKind::Pelvis && k != LimbKind::Spine) continue;
        const JPH::BodyID tbid = r->ragdoll->GetBodyID(pi);
        const JPH::RVec3 tcom = bi.GetCenterOfMassPosition(tbid);
        const JPH::Vec3 tvel = bi.GetLinearVelocity(tbid);
        const float tmass = body_mass(pi);
        JPH::Vec3 a_trunk(err.GetX() * (20.0f * strength) - tvel.GetX() * (5.5f * std::sqrt(strength)),
                          err.GetY() * (20.0f * strength) - tvel.GetY() * (5.5f * std::sqrt(strength)),
                          0.0f);
        if (lift_share > 0.02f && static_cast<float>(drag_.target_m.GetZ() - tcom.GetZ()) > 0.12f) {
            const float lift = std::clamp(lift_share * grav - tvel.GetZ() * 4.5f, 0.0f, grav * 0.75f);
            a_trunk.SetZ(lift);
        }
        const float t_max = 22.0f * strength;
        const float tal = a_trunk.Length();
        if (std::isfinite(tal) && tal > t_max) a_trunk *= t_max / tal;
        if (std::isfinite(a_trunk.LengthSq())) {
            bi.AddImpulse(tbid, a_trunk * (tmass * dt));
        }
    }
}

// v0.7.1: a body lying against a wall (or slumped in a corner) and shot from the front was pushed straight into the wall:
// the contact ate the whole push and the body did not react at all. Whatever of the push goes into a wall right behind the
// part now goes along the wall, with a small rebound and a lift, so the hit always shows.
JPH::Vec3 PhysicsWorld::deflect_from_walls(const JPH::BodyID& part, float part_radius, JPH::Vec3 push) const {
    JPH::Vec3 h(push.GetX(), push.GetY(), 0.0f);
    const float hl = h.Length();
    if (!std::isfinite(hl) || hl < 0.2f) return push;
    h /= hl;
    class SolidOnly final : public JPH::ObjectLayerFilter {
    public:
        bool ShouldCollide(JPH::ObjectLayer l) const override { return l == Layers::NON_MOVING; }
    } solid;
    const JPH::RVec3 c = physics_->GetBodyInterface().GetCenterOfMassPosition(part);
    const JPH::RRayCast ray(c, h * (part_radius + 0.15f));
    JPH::RayCastSettings rs;
    rs.mTreatConvexAsSolid = false;
    JPH::ClosestHitCollisionCollector<JPH::CastRayCollector> col;
    physics_->GetNarrowPhaseQuery().CastRay(ray, rs, col, JPH::BroadPhaseLayerFilter(), solid);
    if (!col.HadHit()) return push;
    JPH::Vec3 n = JPH::Vec3::sZero();
    {
        JPH::BodyLockRead lock(physics_->GetBodyLockInterface(), col.mHit.mBodyID);
        if (!lock.Succeeded()) return push;
        n = lock.GetBody().GetWorldSpaceSurfaceNormal(col.mHit.mSubShapeID2, ray.GetPointOnRay(col.mHit.mFraction));
    }
    n.SetZ(0.0f); // a wall: only its horizontal facing counts (the floor is handled by the caller's lift)
    const float nl = n.Length();
    if (!std::isfinite(nl) || nl < 0.3f) return push;
    n /= nl;
    const float into = push.Dot(n);
    if (into >= 0.0f) return push;
    JPH::Vec3 out = push - n * into + n * (0.25f * -into);
    out.SetZ(std::max(out.GetZ(), 0.0f) + 0.45f * -into);
    const float ol = out.Length();
    return (std::isfinite(ol) && ol > 1e-3f) ? out / ol : push;
}

// v0.8.1: what a hit does to a part of a dead body. A bullet or a blade brings about the same momentum wherever it lands,
// so what moves depends on how much there is to move: a hand is whipped away, a forearm and a shin jump, the head rolls, a
// thigh shifts, and the chest and hips only take a dull jolt (the flesh takes most of it). `inertia` is what the blow has to
// set moving (kg, the part with what hangs on it), `top` the fastest one pistol bullet may make it (m/s).
struct ShotFeel {
    float inertia, top, rebound; // rebound: how much of a push into the floor comes back up (light parts hop, heavy ones don't)
};

static ShotFeel shot_feel(LimbKind k) {
    switch (k) {
    case LimbKind::Hand: return {2.4f, 3.6f, 0.40f};
    case LimbKind::Forearm: return {2.4f, 4.2f, 0.42f};
    case LimbKind::UpperArm: return {3.5f, 3.0f, 0.35f};
    case LimbKind::Calf: return {3.0f, 3.6f, 0.46f};
    case LimbKind::Head: return {5.0f, 2.2f, 0.25f};
    case LimbKind::Thigh: return {7.5f, 1.7f, 0.22f};
    case LimbKind::Spine: return {13.0f, 0.95f, 0.10f};
    case LimbKind::Pelvis: return {16.0f, 0.80f, 0.08f};
    default: return {8.0f, 1.5f, 0.20f};
    }
}

// How much of the struck part's new speed its neighbour takes with it. A limb swings as one: what hangs further out follows
// almost fully, the segment above partly, the trunk not at all. A blow to the trunk moves the trunk's segments together
// (otherwise its neighbours hold the one struck segment still), but never flings the arms or legs.
static float shot_carry(LimbKind struck, LimbKind other, bool other_is_child) {
    auto trunk = [](LimbKind k) { return k == LimbKind::Spine || k == LimbKind::Pelvis; };
    if (trunk(struck)) {
        if (trunk(other)) return 0.7f;
        return other == LimbKind::Head ? 0.3f : 0.0f;
    }
    if (struck == LimbKind::Head) return trunk(other) ? 0.12f : 0.0f;
    if (trunk(other)) return 0.0f;
    if (struck == LimbKind::Hand) return 0.30f; // the hand alone takes most of it, turning at the wrist
    return other_is_child ? 0.85f : 0.5f;
}

// The struck part gets the push, partly off its center so it also turns. Shots at a body on the floor come from above: the
// floor takes what goes into it, so the push turns sideways with a small rebound (never a hop into the air).
void PhysicsWorld::kick_corpse_part(ActiveRagdoll& r, int part, JPH::Vec3 dir, float impulse, const JPH::RVec3& at, float max_dv) {
    if (!r.tmpl || !r.ragdoll || part < 0 || part >= static_cast<int>(r.tmpl->parts.size())) return;
    if (!std::isfinite(impulse) || impulse <= 0.0f) return;
    if (!std::isfinite(dir.LengthSq()) || dir.LengthSq() < 1e-8f) return;
    JPH::BodyInterface& bi = physics_->GetBodyInterface();
    r.ragdoll->Activate();
    const CorpseTuning& c = tuning_.corpse;
    const auto& pd = r.tmpl->parts[static_cast<std::size_t>(part)];
    const JPH::BodyID body = r.ragdoll->GetBodyID(part);
    dir = dir.Normalized();
    const ShotFeel feel = shot_feel(pd.kind);
    JPH::Vec3 push = dir;
    if (push.GetZ() < 0.0f) {
        push.SetZ(0.0f);
        const float hlen = push.Length();
        if (hlen < 0.25f) {
            // Straight down: the part rolls away from the body's middle.
            const JPH::Vec3 com = ragdoll_com_inches(r) * kSourceToJolt;
            JPH::Vec3 rad = JPH::Vec3(at) - com;
            rad.SetZ(0.0f);
            const float rl = rad.Length();
            push = (rl > 1e-3f) ? (rad / rl) : JPH::Vec3(1.0f, 0.0f, 0.0f);
            push.SetZ(feel.rebound + 0.10f);
        } else {
            push /= hlen;
            push.SetZ(feel.rebound);
        }
    }
    push = push.Normalized();
    push = deflect_from_walls(body, std::max(pd.half_extents[0], std::max(pd.half_extents[1], pd.half_extents[2])), push);

    // How hard this blow is next to one pistol bullet: shotguns, blades and Potence may also move things faster.
    const float one = std::max(c.bullet_impulse, 1.0f);
    const float power = std::sqrt(std::clamp(impulse / one, 1.0f, 6.0f));
    const float mass_scale = std::clamp(tuning_.ragdoll.mass_scale, 0.2f, 5.0f);
    const float top = std::min(feel.top * power, std::max(max_dv, c.min_kick));
    const float dv = std::clamp(impulse / (feel.inertia * mass_scale), std::min(c.min_kick, top), top);
    float mass = pd.mass_kg * mass_scale;
    {
        JPH::BodyLockRead lock(physics_->GetBodyLockInterface(), body);
        if (lock.Succeeded() && lock.GetBody().IsDynamic()) {
            const float inv = lock.GetBody().GetMotionProperties()->GetInverseMass();
            if (inv > 0.0f) mass = 1.0f / inv;
        }
    }
    const JPH::RVec3 com = bi.GetCenterOfMassPosition(body);
    bi.AddImpulse(body, push * (mass * dv), com + (at - com) * 0.6f);
    for (int other = 0; other < static_cast<int>(r.tmpl->parts.size()); ++other) {
        const auto& od = r.tmpl->parts[static_cast<std::size_t>(other)];
        const bool child = od.parent_part == part;
        if (other == part || (!child && pd.parent_part != other)) continue;
        const float share = shot_carry(pd.kind, od.kind, child);
        if (share <= 0.0f) continue;
        float other_mass = od.mass_kg * mass_scale;
        {
            JPH::BodyLockRead lock(physics_->GetBodyLockInterface(), r.ragdoll->GetBodyID(other));
            if (!lock.Succeeded() || !lock.GetBody().IsDynamic()) continue;
            const float inv = lock.GetBody().GetMotionProperties()->GetInverseMass();
            if (inv > 0.0f) other_mass = 1.0f / inv;
        }
        bi.AddImpulse(r.ragdoll->GetBodyID(other), push * (other_mass * dv * share));
    }
    if (c.shudder > 0.0f) {
        ReactHit h;
        h.style = ReactStyle::Shudder;
        const JPH::Vec3 p = JPH::Vec3(at) * kJoltToSource;
        for (int k = 0; k < 3; ++k) {
            h.point[k] = p[static_cast<JPH::uint>(k)];
            h.dir[k] = dir[static_cast<JPH::uint>(k)];
        }
        h.has_point = true;
        h.strength = c.shudder * std::min(power, 1.8f);
        if (r.shudder_hits.size() < 8) r.shudder_hits.push_back(h);
    }
    r.last_hit = sim_time_;
    clamp_ragdoll_speed(r, c.max_speed, 30.0f);
}

bool PhysicsWorld::hit_corpse_ray(const float origin[3], const float dir[3], float range, float impulse, CorpseHit* out) {
    if (!initialized_ || ragdolls_.empty() || !origin || !dir) return false;
    JPH::Vec3 d(dir[0], dir[1], dir[2]);
    const float len = d.Length();
    if (!std::isfinite(len) || len < 1e-4f || !std::isfinite(range) || range <= 0.0f) return false;
    d /= len;
    shot_trace_ = ShotTrace{};
    std::memcpy(shot_trace_.from, origin, sizeof(shot_trace_.from));
    CorpseRayHit h;
    if (!cast_corpse_ray(JPH::RVec3(source_pos_to_jolt(origin)), d, range * kSourceToJolt, h)) return false;
    kick_corpse_part(*h.r, h.part, d, impulse, h.at, tuning_.corpse.max_kick);
    if (out) {
        out->entity_index = h.r->entity_index;
        out->part = h.part;
        jolt_pos_to_source(h.at, out->pos);
    }
    return true;
}

// A swing strikes the corpse part nearest the aim within melee_cone and melee_range of the eyes, if no wall is between: a
// body lying at the player's feet is hit by looking down at it (v0.6.0 cast five rays within 7 degrees of the view, which
// missed a body on the floor unless the crosshair was exactly on a limb).
int PhysicsWorld::corpse_melee(const CorpseAttack& a, std::vector<CorpseHit>* hits) {
    const CorpseTuning& c = tuning_.corpse;
    JPH::Vec3 fwd(a.dir[0], a.dir[1], a.dir[2]);
    const float fl = fwd.Length();
    if (!std::isfinite(fl) || fl < 1e-4f) return 0;
    fwd /= fl;
    const float* from_src = a.has_melee_origin ? a.melee_origin : a.origin;
    const JPH::Vec3 from(from_src[0], from_src[1], from_src[2]);
    if (!std::isfinite(from.LengthSq())) return 0;
    const float cos_cone = std::cos(c.melee_cone * (JPH::JPH_PI / 180.0f));
    const JPH::BodyInterface& bi = physics_->GetBodyInterface();
    ActiveRagdoll* best_r = nullptr;
    int best_part = -1;
    float best_score = 1e30f;
    JPH::Vec3 best_pos = JPH::Vec3::sZero();
    for (auto& r : ragdolls_) {
        if (r.mode != RagdollMode::Dead || !r.in_world || !r.tmpl || !r.ragdoll) continue;
        const int np = static_cast<int>(r.tmpl->parts.size());
        for (int pi = 0; pi < np; ++pi) {
            const JPH::Vec3 pos = JPH::Vec3(bi.GetCenterOfMassPosition(r.ragdoll->GetBodyID(pi))) * kJoltToSource;
            const JPH::Vec3 v = pos - from;
            const float dist = v.Length();
            const auto& pd = r.tmpl->parts[static_cast<std::size_t>(pi)];
            const float reach = std::max(pd.half_extents[0], std::max(pd.half_extents[1], pd.half_extents[2])) * kJoltToSource;
            if (!std::isfinite(dist) || dist < 1e-3f || dist - reach > c.melee_range) continue;
            const float cosang = v.Dot(fwd) / dist;
            if (cosang < cos_cone) continue;
            const float score = (1.0f - cosang) * 100.0f + dist * 0.05f;
            if (score < best_score) { best_score = score; best_r = &r; best_part = pi; best_pos = pos; }
        }
    }
    if (!best_r) return 0;
    // A wall or a door between the eyes and the body blocks the swing.
    class SolidOnly final : public JPH::ObjectLayerFilter {
    public:
        bool ShouldCollide(JPH::ObjectLayer l) const override { return l == Layers::NON_MOVING; }
    } solid;
    const JPH::Vec3 to = (best_pos - from) * kSourceToJolt;
    JPH::RayCastSettings rs;
    rs.mTreatConvexAsSolid = false; // eyes inside a door's or a prop's box are not walled off by it (v0.7.1)
    JPH::ClosestHitCollisionCollector<JPH::CastRayCollector> wall;
    physics_->GetNarrowPhaseQuery().CastRay(JPH::RRayCast(JPH::RVec3(from * kSourceToJolt), to), rs, wall, JPH::BroadPhaseLayerFilter(), solid);
    if (wall.HadHit() && wall.mHit.mFraction < 0.9f) {
        return 0;
    }
    const float mult = std::isfinite(a.mult) ? std::clamp(a.mult, 0.0f, 8.0f) : 1.0f;
    const JPH::Vec3 dir = (fwd * 0.6f + (best_pos - from).Normalized() * 0.4f).Normalized();
    const JPH::RVec3 at = JPH::RVec3(best_pos * kSourceToJolt);
    kick_corpse_part(*best_r, best_part, dir, c.melee_impulse * mult, at, c.max_kick * std::max(1.0f, std::sqrt(mult)));
    if (hits) {
        CorpseHit h;
        h.entity_index = best_r->entity_index;
        h.part = best_part;
        h.pos[0] = best_pos.GetX(); h.pos[1] = best_pos.GetY(); h.pos[2] = best_pos.GetZ();
        hits->push_back(h);
    }
    return 1;
}

int PhysicsWorld::corpse_attack(const CorpseAttack& a, std::vector<CorpseHit>* hits) {
    const CorpseTuning& c = tuning_.corpse;
    if (!initialized_ || ragdolls_.empty() || !c.shoot_corpses) return 0;
    if (a.kind == HitKind::Melee || a.kind == HitKind::Potence) return corpse_melee(a, hits);
    JPH::Vec3 fwd(a.dir[0], a.dir[1], a.dir[2]);
    const float fl = fwd.Length();
    if (!std::isfinite(fl) || fl < 1e-4f) return 0;
    fwd /= fl;
    const JPH::Vec3 right = (std::fabs(fwd.GetZ()) < 0.95f ? fwd.Cross(JPH::Vec3::sAxisZ()) : fwd.Cross(JPH::Vec3::sAxisX())).Normalized();
    const JPH::Vec3 up = right.Cross(fwd).Normalized();
    const float mult = std::isfinite(a.mult) ? std::clamp(a.mult, 0.0f, 8.0f) : 1.0f;
    constexpr float kDeg = JPH::JPH_PI / 180.0f;
    const bool shotgun = a.kind == HitKind::Shotgun;
    const int n = shotgun ? std::clamp(a.shots > 1 ? a.shots : 8, 1, 16) : std::clamp(a.shots, 1, 8);
    const float spread = (shotgun ? 4.5f : (n > 1 ? 1.5f : 0.0f)) * kDeg;
    const float each = shotgun ? c.shotgun_impulse * mult / static_cast<float>(n) : c.bullet_impulse * mult;
    // v0.7.1: a third-person camera behind the player: start where the camera ray passes the player's eyes.
    JPH::Vec3 start(a.origin[0], a.origin[1], a.origin[2]);
    if (a.has_shooter_eye) {
        const JPH::Vec3 eye(a.shooter_eye[0], a.shooter_eye[1], a.shooter_eye[2]);
        const float t = (eye - start).Dot(fwd);
        if (std::isfinite(t) && t > 12.0f && t < 400.0f && std::isfinite(eye.LengthSq())) start += fwd * (t - 12.0f);
    }
    shot_trace_ = ShotTrace{};
    shot_trace_.from[0] = start.GetX(); shot_trace_.from[1] = start.GetY(); shot_trace_.from[2] = start.GetZ();
    const JPH::RVec3 from = JPH::RVec3(start * kSourceToJolt);
    // Pellets that strike the same part push it together (the minimum kick counts once per part, not once per pellet).
    struct PartPush {
        ActiveRagdoll* r;
        int part;
        float impulse;
        JPH::Vec3 dir;
        JPH::Vec3 at;
        int pellets;
    };
    std::vector<PartPush> pushes;
    int count = 0;
    for (int i = 0; i < n; ++i) {
        float yaw = 0.0f, pitch = 0.0f;
        if (n > 1 && spread > 0.0f) { // a sunflower pattern: even, and the same every time
            const float rr = spread * std::sqrt((static_cast<float>(i) + 0.5f) / static_cast<float>(n));
            const float th = 2.3999632f * static_cast<float>(i);
            yaw = rr * std::cos(th);
            pitch = rr * std::sin(th);
        }
        const JPH::Vec3 v = (fwd + right * std::tan(yaw) + up * std::tan(pitch)).Normalized();
        CorpseRayHit h;
        if (!cast_corpse_ray(from, v, 4096.0f * kSourceToJolt, h)) continue;
        ++count;
        if (hits) {
            CorpseHit ch;
            ch.entity_index = h.r->entity_index;
            ch.part = h.part;
            jolt_pos_to_source(h.at, ch.pos);
            hits->push_back(ch);
        }
        auto it = std::find_if(pushes.begin(), pushes.end(), [&](const PartPush& p) { return p.r == h.r && p.part == h.part; });
        if (it == pushes.end()) {
            pushes.push_back({h.r, h.part, each, v, JPH::Vec3(h.at), 1});
        } else {
            it->impulse += each;
            it->dir += v;
            it->at += JPH::Vec3(h.at);
            ++it->pellets;
        }
    }
    const float max_dv = c.max_kick * (shotgun ? 1.25f : 1.0f) * std::max(1.0f, std::sqrt(mult));
    for (const auto& p : pushes) {
        kick_corpse_part(*p.r, p.part, p.dir.Normalized(), p.impulse, JPH::RVec3(p.at / static_cast<float>(p.pellets)), max_dv);
    }
    return count;
}

int PhysicsWorld::blast_corpses(const float center[3], float magnitude_mult) {
    const CorpseTuning& c = tuning_.corpse;
    if (!initialized_ || !c.shoot_corpses || ragdolls_.empty() || !center) return 0;
    const float mult = std::isfinite(magnitude_mult) ? std::clamp(magnitude_mult, 0.0f, 4.0f) : 1.0f;
    if (mult <= 0.0f || c.blast_impulse <= 0.0f) return 0;
    const JPH::RVec3 ctr = JPH::RVec3(source_pos_to_jolt(center)) + JPH::RVec3(0.0f, 0.0f, 4.0f * kSourceToJolt);
    if (!std::isfinite(ctr.Length())) return 0;
    const float radius = c.blast_radius * kSourceToJolt;
    JPH::BodyInterface& bi = physics_->GetBodyInterface();
    class StaticOnly final : public JPH::ObjectLayerFilter {
    public:
        bool ShouldCollide(JPH::ObjectLayer l) const override { return l == Layers::NON_MOVING; }
    } walls;
    int moved = 0;
    for (auto& r : ragdolls_) {
        if (r.mode != RagdollMode::Dead || !r.in_world || !r.tmpl || !r.ragdoll) continue;
        const int np = static_cast<int>(r.tmpl->parts.size());
        float total = 0.0f;
        for (const auto& pd : r.tmpl->parts) total += pd.mass_kg;
        if (total <= 0.0f) continue;
        // A wall between the explosion and the body shields it.
        const JPH::RVec3 pelvis = bi.GetCenterOfMassPosition(r.ragdoll->GetBodyID(0));
        const JPH::Vec3 to = JPH::Vec3(pelvis - ctr);
        if (to.Length() > radius + 1.0f) continue;
        JPH::RayCastResult wall;
        if (to.Length() > 0.05f &&
            physics_->GetNarrowPhaseQuery().CastRay(JPH::RRayCast(ctr, to), wall, JPH::BroadPhaseLayerFilter(), walls) &&
            wall.mFraction < 0.98f) {
            continue;
        }
        bool any = false;
        for (int pi = 0; pi < np; ++pi) {
            const JPH::BodyID bid = r.ragdoll->GetBodyID(pi);
            const JPH::Vec3 d = JPH::Vec3(bi.GetCenterOfMassPosition(bid) - ctr);
            const float dist = d.Length();
            if (!std::isfinite(dist) || dist > radius) continue;
            JPH::Vec3 dir = dist > 1e-3f ? d / dist : JPH::Vec3::sAxisZ();
            dir.SetZ(dir.GetZ() + 0.35f); // explosions throw bodies up off the floor
            dir = dir.Normalized();
            const float falloff = 1.0f - dist / radius;
            const float share = r.tmpl->parts[static_cast<std::size_t>(pi)].mass_kg / total;
            bi.AddImpulse(bid, dir * (c.blast_impulse * mult * falloff * share));
            any = true;
        }
        if (!any) continue;
        r.ragdoll->Activate();
        r.last_hit = sim_time_;
        clamp_ragdoll_speed(r, c.max_speed, 30.0f);
        ++moved;
    }
    return moved;
}

bool PhysicsWorld::hit_corpse_entity(const KillEvent& ev) {
    if (!initialized_ || !tuning_.corpse.shoot_corpses) return false;
    ActiveRagdoll* r = find_ragdoll(ev.entity_index);
    if (!r || r->mode != RagdollMode::Dead || !r->in_world || !r->ragdoll) return false;
    if (ev.entity_handle != 0xFFFFFFFFu && r->entity_handle != 0xFFFFFFFFu && ev.entity_handle != r->entity_handle) return false;
    r->ragdoll->Activate();
    const HitKind kind = static_cast<HitKind>(ev.hit_kind);
    const JPH::Vec3 force(ev.force[0], ev.force[1], ev.force[2]);
    const float len = force.Length();
    if (kind == HitKind::Blast || !r->tmpl || !std::isfinite(len) || len < 1e-3f) {
        apply_hit_impulse(*r, ev, 1.0f);
        r->last_hit = sim_time_;
        return true;
    }
    // A blow like any other, on the part nearest to where it landed (no point given: the trunk).
    const JPH::BodyInterface& bi = physics_->GetBodyInterface();
    const JPH::Vec3 at_src(ev.hit_pos[0], ev.hit_pos[1], ev.hit_pos[2]);
    const bool has_point = std::isfinite(at_src.LengthSq()) && at_src.LengthSq() > 1e-4f;
    int part = torso_part(*r->tmpl);
    if (has_point) {
        float best = 1e30f;
        for (int pi = 0; pi < static_cast<int>(r->tmpl->parts.size()); ++pi) {
            const float d2 = (JPH::Vec3(bi.GetCenterOfMassPosition(r->ragdoll->GetBodyID(pi))) - at_src * kSourceToJolt).LengthSq();
            if (d2 < best) { best = d2; part = pi; }
        }
    }
    const CorpseTuning& c = tuning_.corpse;
    float impulse = c.bullet_impulse * 0.8f;
    if (kind == HitKind::Shotgun) impulse = c.shotgun_impulse;
    else if (kind == HitKind::Melee || kind == HitKind::Potence) impulse = c.melee_impulse;
    impulse *= tuning_.impulse_scale * std::clamp(ev.impulse_mult, 0.0f, 8.0f);
    const JPH::RVec3 at = has_point ? JPH::RVec3(at_src * kSourceToJolt) : bi.GetCenterOfMassPosition(r->ragdoll->GetBodyID(part));
    kick_corpse_part(*r, part, force / len, impulse, at, c.max_kick);
    r->last_hit = sim_time_;
    return true;
}

bool PhysicsWorld::probe_ragdoll(std::int32_t entity_index, RagdollProbe& out) const {
    out = RagdollProbe{};
    for (const auto& r : ragdolls_) {
        if (r.entity_index != entity_index || !r.tmpl || !r.ragdoll) continue;
        const JPH::BodyInterface& bi = physics_->GetBodyInterface();
        const JPH::BodyLockInterfaceNoLock& bli = physics_->GetBodyLockInterfaceNoLock();
        const int np = static_cast<int>(r.tmpl->parts.size());
        float mass = 0.0f;
        JPH::Vec3 com = JPH::Vec3::sZero();
        float min_z = 1e30f;
        for (int pi = 0; pi < np; ++pi) {
            const JPH::BodyID bid = r.ragdoll->GetBodyID(pi);
            const float m = r.tmpl->parts[static_cast<std::size_t>(pi)].mass_kg;
            mass += m;
            com += JPH::Vec3(bi.GetCenterOfMassPosition(bid)) * m;
            out.max_speed = std::max(out.max_speed, bi.GetLinearVelocity(bid).Length());
            out.awake = out.awake || bi.IsActive(bid);
            if (const JPH::Body* body = bli.TryGetBody(bid)) {
                const float z = body->GetWorldSpaceBounds().mMin.GetZ();
                if (z < min_z) { min_z = z; out.lowest_part = pi; }
            }
        }
        if (mass > 0.0f) com /= mass;
        jolt_pos_to_source(JPH::RVec3(com), out.center);
        out.min_z = min_z * kJoltToSource;
        out.parts = np;
        return true;
    }
    return false;
}

bool PhysicsWorld::ragdoll_part_position(std::int32_t entity_index, int part, float out[3]) const {
    for (const auto& r : ragdolls_) {
        if (r.entity_index != entity_index || !r.tmpl || !r.ragdoll) continue;
        if (part < 0 || part >= static_cast<int>(r.tmpl->parts.size())) return false;
        jolt_pos_to_source(physics_->GetBodyInterface().GetCenterOfMassPosition(r.ragdoll->GetBodyID(part)), out);
        return true;
    }
    return false;
}

bool PhysicsWorld::spawn_test_box(const float origin[3], const float forward[3], float speed_source_units) {
    if (!initialized_) return false;
    JPH::BodyInterface& bi = physics_->GetBodyInterface();
    if (test_bodies_.size() >= 32) {
        JPH::BodyID old = test_bodies_.front();
        test_bodies_.erase(test_bodies_.begin());
        bi.RemoveBody(old);
        bi.DestroyBody(old);
    }

    JPH::RefConst<JPH::Shape> box = new JPH::BoxShape(JPH::Vec3(0.20f, 0.20f, 0.20f));
    const JPH::RVec3 pos = source_pos_to_jolt(origin);
    JPH::BodyCreationSettings bcs(box, pos, JPH::Quat::sIdentity(), JPH::EMotionType::Dynamic, Layers::MOVING);
    bcs.mFriction = 0.6f;
    bcs.mRestitution = 0.25f;
    bcs.mLinearVelocity = JPH::Vec3(forward[0], forward[1], forward[2]) * (speed_source_units * kSourceToJolt);

    JPH::BodyID id = bi.CreateAndAddBody(bcs, JPH::EActivation::Activate);
    if (id.IsInvalid()) return false;
    test_bodies_.push_back(id);
    return true;
}

void PhysicsWorld::collect_debug_lines(const float cam_pos[3], int debug_level, std::vector<DebugLine>& out) const {
    out.clear();
    if (!initialized_ || debug_level <= 0) return;

    const JPH::BodyInterface& bi = physics_->GetBodyInterface();

    // Active ragdoll limbs (green = awake, cyan = sleeping).
    for (const auto& r : ragdolls_) {
        if (!r.tmpl || !r.ragdoll) continue;
        const int np = static_cast<int>(r.tmpl->parts.size());
        for (int pi = 0; pi < np; ++pi) {
            const JPH::BodyID bid = r.ragdoll->GetBodyID(pi);
            JPH::RVec3 pos; JPH::Quat rot;
            bi.GetPositionAndRotation(bid, pos, rot);
            const auto& pd = r.tmpl->parts[static_cast<std::size_t>(pi)];
            const JPH::Vec3 he(pd.half_extents[0], pd.half_extents[1], pd.half_extents[2]);
            const JPH::RVec3 center = pos + JPH::RVec3(rot * JPH::Vec3(pd.local_center[0], pd.local_center[1], pd.local_center[2]));
            std::uint32_t color = bi.IsActive(bid) ? 0xFF33FF66u : 0xFF3399FFu;
            if (r.mode == RagdollMode::Knockback) color = 0xFFFFCC00u;
            else if (r.mode == RagdollMode::Recovering) color = 0xFFAAFFFFu;
            append_box_wireframe(center, rot, he, color, out);
        }
        if (r.bounds_valid) {
            const JPH::RVec3 bcenter(
                0.5f * (r.world_mins[0] + r.world_maxs[0]) * kSourceToJolt,
                0.5f * (r.world_mins[1] + r.world_maxs[1]) * kSourceToJolt,
                0.5f * (r.world_mins[2] + r.world_maxs[2]) * kSourceToJolt);
            const JPH::Vec3 bhe(
                0.5f * (r.world_maxs[0] - r.world_mins[0]) * kSourceToJolt,
                0.5f * (r.world_maxs[1] - r.world_mins[1]) * kSourceToJolt,
                0.5f * (r.world_maxs[2] - r.world_mins[2]) * kSourceToJolt);
            append_box_wireframe(bcenter, JPH::Quat::sIdentity(), bhe, 0x88FFFF33u, out);
        }
    }

    // Test boxes (orange = awake, grey = sleeping).
    for (JPH::BodyID bid : test_bodies_) {
        JPH::RVec3 pos; JPH::Quat rot;
        bi.GetPositionAndRotation(bid, pos, rot);
        const std::uint32_t color = bi.IsActive(bid) ? 0xFFFFAA33u : 0xFF888888u;
        append_box_wireframe(pos, rot, JPH::Vec3(0.20f, 0.20f, 0.20f), color, out);
    }

    // Kinematic doors (cyan) and solid props (magenta).
    for (const auto& kv : kinematic_props_) {
        const auto& kp = kv.second;
        JPH::RVec3 pos; JPH::Quat rot;
        bi.GetPositionAndRotation(kp.body_id, pos, rot);
        const std::uint32_t color = kp.is_door ? 0xFF00EEFFu : 0xFFFF66CCu;
        append_box_wireframe(pos, rot, JPH::Vec3(kp.half_extents[0], kp.half_extents[1], kp.half_extents[2]), color, out);
    }

    // The player's body (white): the cylinder drawn as its bounding box.
    if (!player_body_.IsInvalid()) {
        append_box_wireframe(bi.GetPosition(player_body_), JPH::Quat::sIdentity(),
                             JPH::Vec3(player_radius_m_, player_radius_m_, player_half_height_), 0xFFFFFFFFu, out);
    }

    // Level 2: nearby static world triangles within 400 Source units (~10 m) of camera.
    if (debug_level >= 2 && cam_pos) {
        const float cx = cam_pos[0] * kSourceToJolt;
        const float cy = cam_pos[1] * kSourceToJolt;
        const float cz = cam_pos[2] * kSourceToJolt;
        constexpr float kMaxDistSq = 10.0f * 10.0f;
        constexpr std::size_t kMaxWorldLines = 6000;
        for (const auto& t : debug_world_tris_) {
            if (out.size() >= kMaxWorldLines) break;
            const float mx = (t.mV[0].x + t.mV[1].x + t.mV[2].x) * (1.0f / 3.0f) - cx;
            const float my = (t.mV[0].y + t.mV[1].y + t.mV[2].y) * (1.0f / 3.0f) - cy;
            const float mz = (t.mV[0].z + t.mV[1].z + t.mV[2].z) * (1.0f / 3.0f) - cz;
            if (mx * mx + my * my + mz * mz > kMaxDistSq) continue;
            const float x0 = t.mV[0].x * kJoltToSource, y0 = t.mV[0].y * kJoltToSource, z0 = t.mV[0].z * kJoltToSource;
            const float x1 = t.mV[1].x * kJoltToSource, y1 = t.mV[1].y * kJoltToSource, z1 = t.mV[1].z * kJoltToSource;
            const float x2 = t.mV[2].x * kJoltToSource, y2 = t.mV[2].y * kJoltToSource, z2 = t.mV[2].z * kJoltToSource;
            out.push_back({x0, y0, z0, x1, y1, z1, 0x6644CCFFu});
            out.push_back({x1, y1, z1, x2, y2, z2, 0x6644CCFFu});
            out.push_back({x2, y2, z2, x0, y0, z0, 0x6644CCFFu});
        }
    }
}

// ---- v0.8.0: burning vampires' skeletons ----
// Verified in IDA (vampire.dll): CBaseCombatCharacter::CreateCorpse (vtable slot 301, 0x1032C0E0) makes a dead NPC a client
// ragdoll (CBaseAnimating::BecomeClientRagdoll 0x10090180, m_nRenderFX = 23) and, for a character that burns when it dies
// (vampires, sub_10207DF0), then calls CBaseAnimating::BurnModel (slot 243, 0x10090580) with GetSkeletonModelName (slot 244,
// 0x103408E0: models/character/npc/common/skeleton/skeleton_female.mdl or skeleton_male.mdl). BurnModel sets the body's
// m_nRenderFX (+0x168) to 27 (burning: it replaces the 23, so client.dll never makes a ragdoll of its own), its burn start
// (+0x5A4) to now and spawns a "dynamic_prop" (CDynamicProp) with the skeleton model: SetAimEnt(body) (m_hAimEnt +0x37C),
// MOVETYPE_FOLLOW (11), render fx 27 from 0.5 s later, removed after 3.5 s. client.dll: render fx 27 fades a model out over
// 2 s from its burn start (C_BaseAnimating::DrawModel 0x10092970), and BuildTransformations (0x1008FD00) of a MOVETYPE_FOLLOW
// entity makes the followed entity set up its bones and copies every bone whose name matches (bone merge). The skeleton
// therefore shows whatever the dead body's bones are: here it is made to show the body's Jolt ragdoll, bone by bone, and
// it gets a ragdoll of its own when there is none to follow.
bool PhysicsWorld::is_burn_skeleton(const void* studio_hdr) {
    if (!studio_hdr) return false;
    const auto it = skeleton_hdr_.find(studio_hdr);
    if (it != skeleton_hdr_.end()) return it->second;
    std::string name;
    bool hit = false;
    if (read_studio_model_name(studio_hdr, name)) {
        const std::string& list = tuning_.skeleton_models;
        std::size_t start = 0;
        while (start <= list.size() && !hit) {
            std::size_t comma = list.find(',', start);
            if (comma == std::string::npos) comma = list.size();
            std::string pat = list.substr(start, comma - start);
            while (!pat.empty() && std::isspace(static_cast<unsigned char>(pat.back()))) pat.pop_back();
            std::size_t lead = 0;
            while (lead < pat.size() && std::isspace(static_cast<unsigned char>(pat[lead]))) ++lead;
            pat.erase(0, lead);
            for (char& c : pat) {
                c = (c == '\\') ? '/' : static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            }
            hit = !pat.empty() && name.find(pat) != std::string::npos;
            start = comma + 1;
        }
    }
    if (skeleton_hdr_.size() > 512) skeleton_hdr_.clear();
    skeleton_hdr_[studio_hdr] = hit;
    return hit;
}

std::int32_t PhysicsWorld::skeleton_source(std::int32_t skeleton_index) const {
    for (const auto& l : skeleton_links_) {
        if (l.index == skeleton_index) return l.source;
    }
    return -1;
}

bool PhysicsWorld::take_skeleton_note(SkeletonNote& out) {
    if (skeleton_notes_.empty()) return false;
    out = skeleton_notes_.front();
    skeleton_notes_.erase(skeleton_notes_.begin());
    return true;
}

// The skeleton gets a Dead ragdoll of its own: from the pose shown last (its vampire's ragdoll is gone) or from the bones the
// game gives it (there never was one). The kill that is nearest in place and time gives it the push of the killing blow.
bool PhysicsWorld::skeleton_own_ragdoll(SkeletonLink& link, float* bones, int bone_count, double now_seconds, bool from_last,
                                        const std::uint32_t* computed_bits) {
    const int nb = std::min(bone_count, static_cast<int>(link.names.size()));
    if (from_last && static_cast<int>(link.last_out.size()) >= nb * 12) {
        std::memcpy(bones, link.last_out.data(), static_cast<std::size_t>(nb) * 12 * sizeof(float));
        // The motion it had: the history's last two snapshots, timed so that the newest is `now`.
        auto h = pose_history_.find(link.index);
        if (h != pose_history_.end() && h->second.prev.bone_count >= nb && h->second.curr.time > h->second.prev.time) {
            const double step = h->second.curr.time - h->second.prev.time;
            h->second.curr = h->second.prev;
            h->second.curr.time = now_seconds - step;
            h->second.prev.bone_count = 0;
        }
    }
    int pelvis = -1;
    for (int b = 0; b < nb && pelvis < 0; ++b) {
        if (link.names[static_cast<std::size_t>(b)].find("pelvis") != std::string::npos) pelvis = b;
    }
    const JPH::Vec3 at = trs_from_mat3x4(bones + std::max(pelvis, 0) * 12).pos;
    KillEvent ev;
    ev.entity_index = link.index;
    ev.entity_handle = link.handle;
    if (!from_last) {
        // Prefer the exact followed vampire's recent kill (works even when hit_pos is 0, e.g. stealth/scripted/blast kills).
        std::int32_t follow_idx = -1;
        std::uint32_t follow_handle = 0xFFFFFFFFu;
        const bool has_follow = read_follow_target(link.client_entity, follow_idx, follow_handle);
        bool exact_kill = false;
        if (has_follow) {
            for (auto it = recent_kills_.rbegin(); it != recent_kills_.rend(); ++it) {
                if (sim_time_ - it->time > static_cast<double>(tuning_.skeleton_link_window)) continue;
                if (it->ev.entity_index != follow_idx) continue;
                if (it->ev.entity_handle != 0xFFFFFFFFu && follow_handle != 0xFFFFFFFFu && it->ev.entity_handle != follow_handle) continue;
                ev = it->ev;
                ev.entity_index = link.index;
                ev.entity_handle = link.handle;
                exact_kill = true;
                break;
            }
        }
        if (!exact_kill) {
            float best = 128.0f;
            for (const RecentKill& k : recent_kills_) {
                if (sim_time_ - k.time > static_cast<double>(tuning_.skeleton_link_window)) continue;
                const JPH::Vec3 hp(k.ev.hit_pos[0], k.ev.hit_pos[1], k.ev.hit_pos[2]);
                if (hp.LengthSq() < 1e-4f) continue;
                const float d = (hp - at).Length();
                if (d < best) {
                    best = d;
                    ev = k.ev;
                    ev.entity_index = link.index;
                    ev.entity_handle = link.handle;
                }
            }
        }
    }
    instantiate_ragdoll(ev, link.client_entity, link.studio_hdr, bones, bone_count, now_seconds, RagdollMode::Dead,
                        KnockbackKind::Flight, from_last ? nullptr : computed_bits);
    ActiveRagdoll* created = find_ragdoll(link.index);
    SkeletonNote note;
    note.skeleton_index = link.index;
    note.own_ragdoll = created != nullptr;
    note.total_bones = nb;
    if (skeleton_notes_.size() < 32) skeleton_notes_.push_back(note);
    if (created) write_ragdoll_bones(*created, bones, bone_count, 1.0f, 1.0f, false);
    return created != nullptr;
}

bool PhysicsWorld::drive_burn_skeleton(std::int32_t entity_index, std::uint32_t entity_handle, void* client_entity,
                                       const void* studio_hdr, float* bones, int bone_count, double now_seconds,
                                       const std::uint32_t* computed_bits) {
    std::size_t li = skeleton_links_.size();
    for (std::size_t i = 0; i < skeleton_links_.size(); ++i) {
        SkeletonLink& l = skeleton_links_[i];
        if (l.index != entity_index) continue;
        const bool reused = (entity_handle != 0xFFFFFFFFu && l.handle != 0xFFFFFFFFu && l.handle != entity_handle) ||
                            l.studio_hdr != studio_hdr;
        if (reused) skeleton_links_.erase(skeleton_links_.begin() + static_cast<std::ptrdiff_t>(i));
        else li = i;
        break;
    }
    if (li == skeleton_links_.size()) {
        SkeletonLink n;
        n.index = entity_index;
        n.handle = entity_handle;
        n.studio_hdr = studio_hdr;
        n.first_seen = now_seconds;
        StudioModelDesc d;
        if (!read_studio_model_desc(studio_hdr, d) || static_cast<int>(d.bones.size()) > bone_count) return false;
        n.rest_local_pos.assign(d.bones.size() * 3, 0.0f);
        n.rest_local_rot.assign(d.bones.size() * 4, 0.0f);
        n.has_rest_local.assign(d.bones.size(), 0);
        for (std::size_t bi = 0; bi < d.bones.size(); ++bi) {
            const auto& b = d.bones[bi];
            std::string lc = b.name;
            for (char& c : lc) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            n.names.push_back(std::move(lc));
            n.parents.push_back(b.parent);
            if (b.has_rest) {
                std::memcpy(&n.rest_local_pos[bi * 3], b.rest_pos, 3 * sizeof(float));
                std::memcpy(&n.rest_local_rot[bi * 4], b.rest_quat, 4 * sizeof(float));
                n.has_rest_local[bi] = 1;
            }
        }
        if (skeleton_links_.size() >= 32) skeleton_links_.erase(skeleton_links_.begin());
        skeleton_links_.push_back(std::move(n));
        li = skeleton_links_.size() - 1;
    }
    SkeletonLink& link = skeleton_links_[li];
    link.client_entity = client_entity;
    link.unseen = 0.0f;
    if (link.failed) return false;
    const int nb = std::min(bone_count, static_cast<int>(link.names.size()));
    int pelvis = -1;
    for (int b = 0; b < nb && pelvis < 0; ++b) {
        if (link.names[static_cast<std::size_t>(b)].find("pelvis") != std::string::npos) pelvis = b;
    }
    const int pelvis_idx = std::max(pelvis, 0);
    const bool pelvis_built = !computed_bits || ((computed_bits[pelvis_idx >> 5] >> (pelvis_idx & 31)) & 1u) != 0;
    const JPH::Vec3 pelvis_in = trs_from_mat3x4(bones + pelvis_idx * 12).pos;

    // The dead vampire it belongs to: check the exact MOVETYPE_FOLLOW target (m_hAimEnt, +0x188) first so fast blasts
    // or piles of dying vampires never cross-link, then fall back to nearest recent dead ragdoll within skeleton_link_radius.
    ActiveRagdoll* src = nullptr;
    if (link.source >= 0) {
        src = find_ragdoll(link.source);
        if (src && (src->mode != RagdollMode::Dead || !src->tmpl || !src->ragdoll ||
                    (link.source_handle != 0xFFFFFFFFu && src->entity_handle != 0xFFFFFFFFu && src->entity_handle != link.source_handle))) {
            src = nullptr;
        }
        if (!src) { // it is gone (removed, evicted): go on with a ragdoll of its own from the pose shown last
            if (skeleton_own_ragdoll(link, bones, bone_count, now_seconds, true, computed_bits)) {
                skeleton_links_.erase(skeleton_links_.begin() + static_cast<std::ptrdiff_t>(li));
            } else {
                link.source = -1;
                link.failed = true;
            }
            return true;
        }
    } else {
        float best = tuning_.skeleton_link_radius;
        std::int32_t follow_idx = -1;
        std::uint32_t follow_handle = 0xFFFFFFFFu;
        const bool has_follow = read_follow_target(client_entity, follow_idx, follow_handle) && follow_idx != entity_index;
        bool follow_pending = false;
        if (has_follow) {
            if (ActiveRagdoll* f = find_ragdoll(follow_idx)) {
                const bool handle_ok = (follow_handle == 0xFFFFFFFFu || f->entity_handle == 0xFFFFFFFFu ||
                                        f->entity_handle == follow_handle);
                if (f->mode == RagdollMode::Dead && f->tmpl && f->ragdoll && f->in_world && handle_ok) {
                    src = f;
                    const JPH::RVec3 p = physics_->GetBodyInterface().GetPosition(f->ragdoll->GetBodyID(0));
                    best = pelvis_built ? (JPH::Vec3(p) * kJoltToSource - pelvis_in).Length() : 0.0f;
                } else if (handle_ok) {
                    follow_pending = true; // its vampire is promoting / transitioning: do not steal another corpse
                }
            } else if (pending_kills_.count(follow_idx) != 0) {
                follow_pending = true; // wait for its own vampire's kill to instantiate
            }
        }
        if (!src && !follow_pending && pelvis_built) {
            for (auto& r : ragdolls_) {
                if (r.mode != RagdollMode::Dead || !r.tmpl || !r.ragdoll || r.entity_index == entity_index || !r.in_world) continue;
                if (r.dead_since >= 0.0 && sim_time_ - r.dead_since > static_cast<double>(tuning_.skeleton_link_window)) continue;
                bool taken = false;
                for (const auto& o : skeleton_links_) taken = taken || (o.index != entity_index && o.source == r.entity_index);
                if (taken) continue;
                const JPH::RVec3 p = physics_->GetBodyInterface().GetPosition(r.ragdoll->GetBodyID(0));
                const float d = (JPH::Vec3(p) * kJoltToSource - pelvis_in).Length();
                if (d < best) { best = d; src = &r; }
            }
        }
        if (src) {
            link.source = src->entity_index;
            link.source_handle = src->entity_handle;
            link.map.assign(link.names.size(), -1);
            int mapped = 0;
            const auto& sn = src->tmpl->bone_names_lc;
            for (int b = 0; b < nb; ++b) {
                for (std::size_t s = 0; s < sn.size(); ++s) {
                    if (sn[s] == link.names[static_cast<std::size_t>(b)]) { link.map[static_cast<std::size_t>(b)] = static_cast<int>(s); ++mapped; break; }
                }
            }
            link.linked_at = now_seconds;
            SkeletonNote note;
            note.skeleton_index = entity_index;
            note.source_index = src->entity_index;
            note.pelvis_gap = best;
            note.mapped_bones = mapped;
            note.total_bones = nb;
            if (skeleton_notes_.size() < 32) skeleton_notes_.push_back(note);
        }
    }

    if (src) {
        std::vector<BoneTRS> rag;
        compute_ragdoll_world(*src, rag);
        std::vector<BoneTRS> in(static_cast<std::size_t>(nb)), out(static_cast<std::size_t>(nb));
        for (int b = 0; b < nb; ++b) in[static_cast<std::size_t>(b)] = trs_from_mat3x4(bones + b * 12);
        if (!link.merge_checked && link.linked_at >= 0.0 && now_seconds - link.linked_at >= 0.5) {
            // What the game itself gives the skeleton (debug note): the body's bones, or a pose of its own.
            link.merge_checked = true;
            SkeletonNote note;
            note.skeleton_index = entity_index;
            note.source_index = src->entity_index;
            note.total_bones = nb;
            note.merge_gap = 0.0f;
            for (int b = 0; b < nb; ++b) {
                if (computed_bits && ((computed_bits[b >> 5] >> (b & 31)) & 1u) == 0) continue;
                const int s = (static_cast<std::size_t>(b) < link.map.size()) ? link.map[static_cast<std::size_t>(b)] : -1;
                if (s < 0 || s >= static_cast<int>(rag.size())) continue;
                ++note.mapped_bones;
                note.merge_gap = std::max(note.merge_gap, (in[static_cast<std::size_t>(b)].pos - rag[static_cast<std::size_t>(s)].pos).Length());
            }
            if (skeleton_notes_.size() < 32) skeleton_notes_.push_back(note);
        }
        auto valid_scale = [](const JPH::Vec3& s) {
            return std::isfinite(s.GetX()) && std::isfinite(s.GetY()) && std::isfinite(s.GetZ()) &&
                   s.GetX() > 0.05f && s.GetX() < 10.0f && s.GetY() > 0.05f && s.GetY() < 10.0f && s.GetZ() > 0.05f && s.GetZ() < 10.0f;
        };
        for (int b = 0; b < nb; ++b) {
            const std::size_t ub = static_cast<std::size_t>(b);
            const int s = (ub < link.map.size()) ? link.map[ub] : -1;
            const int p = link.parents[ub];
            if (s >= 0 && s < static_cast<int>(rag.size())) {
                out[ub] = rag[static_cast<std::size_t>(s)]; // what the game's bone merge does with the body's bones
            } else if (p >= 0 && p < b) {
                const bool bit_b = !computed_bits || ((computed_bits[b >> 5] >> (b & 31)) & 1u) != 0;
                const bool bit_p = !computed_bits || ((computed_bits[p >> 5] >> (p & 31)) & 1u) != 0;
                const bool have_rest = ub < link.has_rest_local.size() && link.has_rest_local[ub] != 0;
                BoneTRS loc = trs_local(in[static_cast<std::size_t>(p)], in[ub]);
                bool use_rest = (!bit_b || !bit_p) || !valid_scale(loc.scale);
                if (!use_rest && have_rest) {
                    const JPH::Vec3 rp(link.rest_local_pos[ub * 3], link.rest_local_pos[ub * 3 + 1], link.rest_local_pos[ub * 3 + 2]);
                    const float rlen = rp.Length(), glen = loc.pos.Length();
                    if (!std::isfinite(glen) || std::fabs(glen - rlen) > std::max(2.0f, 0.5f * rlen)) use_rest = true;
                }
                if (use_rest && have_rest) {
                    loc.pos = JPH::Vec3(link.rest_local_pos[ub * 3], link.rest_local_pos[ub * 3 + 1], link.rest_local_pos[ub * 3 + 2]);
                    loc.rot = JPH::Quat(link.rest_local_rot[ub * 4], link.rest_local_rot[ub * 4 + 1],
                                        link.rest_local_rot[ub * 4 + 2], link.rest_local_rot[ub * 4 + 3]).Normalized();
                    loc.scale = JPH::Vec3::sReplicate(1.0f);
                }
                out[ub] = trs_apply(out[static_cast<std::size_t>(p)], loc);
            } else {
                out[ub] = in[ub];
            }
        }
        for (int b = 0; b < nb; ++b) trs_to_mat3x4(out[static_cast<std::size_t>(b)], bones + b * 12);
        link.last_out.assign(bones, bones + static_cast<std::size_t>(nb) * 12);
        record_pose_history(entity_index, entity_handle, studio_hdr, bones, nb, now_seconds);
        return true;
    }
    if (now_seconds - link.first_seen < static_cast<double>(tuning_.skeleton_wait)) {
        // Its vampire's ragdoll may start this frame (the kill message and the skeleton arrive together): the game's own
        // bones until then. Record built bones too in case we fall back to skeleton_own_ragdoll on a low-LOD pass.
        note_built_bones(entity_index, entity_handle, studio_hdr, bones, nb, computed_bits, link.parents, now_seconds);
        record_pose_history(entity_index, entity_handle, studio_hdr, bones, nb, now_seconds);
        return true;
    }
    if (skeleton_own_ragdoll(link, bones, bone_count, now_seconds, false, computed_bits)) {
        skeleton_links_.erase(skeleton_links_.begin() + static_cast<std::ptrdiff_t>(li));
    } else {
        link.failed = true;
    }
    return true;
}

const PhysicsWorld::ActiveRagdoll* PhysicsWorld::bounds_owner(const void* client_entity) const {
    if (!client_entity) return nullptr;
    for (const auto& r : ragdolls_) {
        if (r.client_entity == client_entity && r.bounds_valid) return &r;
    }
    // A burning vampire's skeleton is drawn where its vampire's ragdoll lies.
    for (const auto& l : skeleton_links_) {
        if (l.client_entity != client_entity || l.source < 0) continue;
        for (const auto& r : ragdolls_) {
            if (r.entity_index != l.source || r.mode != RagdollMode::Dead || !r.bounds_valid) continue;
            if (l.source_handle != 0xFFFFFFFFu && r.entity_handle != 0xFFFFFFFFu && r.entity_handle != l.source_handle) continue;
            return &r;
        }
    }
    return nullptr;
}

} // namespace jr
