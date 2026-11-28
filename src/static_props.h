#pragma once

#include "game_files.h"

#include <Jolt/Jolt.h>
#include <Jolt/Geometry/Triangle.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace jr {

// One convex piece of a model's collision, in the model's own space (Source inches).
struct CollisionHull {
    std::vector<JPH::Float3> points;
    std::vector<std::array<std::uint16_t, 3>> tris; // outward-facing (counter-clockwise seen from outside)
};

struct ModelCollision {
    std::vector<CollisionHull> hulls;
    float mins[3] = {};
    float maxs[3] = {};
    bool from_phy = false; // false: a box from the .mdl's hull (solid BBOX / OBB props without a .phy)
};

// Parses a VTMB .phy (the 2004 IVP format: a 16-byte header {size, id, solid count, checksum}, then per solid its size and
// an IVP compact surface whose ledge tree leads to convex ledges of triangles over a shared point array). IVP space is
// meters with Y down and Z forward; Source is (x, z, -y) * 39.37. Only the first solid (the whole prop) is used.
bool parse_phy(const std::uint8_t* data, std::size_t size, ModelCollision& out);

// VTMB .mdl (studio version 2531): hull_min at +180, hull_max at +192 (verified against the .phy bounds of
// yellowdumpster, sedan and bencha). False if it is not that format or the box is not sane.
bool read_mdl_hull_box(const std::uint8_t* data, std::size_t size, float mins[3], float maxs[3]);

// A box hull (8 points, 12 triangles) for solid BBOX / OBB props.
void make_box_hull(const float mins[3], const float maxs[3], ModelCollision& out);

struct StaticPropInstance {
    std::string model;
    float origin[3] = {};
    float angles[3] = {};
    int solid = 0; // 0 none, 2 bbox, 3 obb, 6 vphysics
};

// The game lump "sprp" (static props; VTMB uses version 4: 56 bytes a prop). Returns false if malformed.
bool parse_static_prop_lump(const std::uint8_t* data, std::size_t size, int version, std::vector<StaticPropInstance>& out);

struct StaticPropStats {
    int instances = 0;       // props in the lump
    int solid = 0;           // solid ones
    int loaded = 0;          // turned into collision
    int missing = 0;         // solid, but no collision model found
    int models = 0;          // distinct models read
    std::size_t triangles = 0;
};

// Appends the collision triangles (Jolt meters) of every solid static prop. Models are read once each through `reader`.
void append_static_prop_triangles(const std::vector<StaticPropInstance>& props, const GameFileReader& reader,
                                  JPH::TriangleList& out_tris, StaticPropStats& stats, std::size_t max_triangles = 250000);

// Source AngleMatrix (pitch, yaw, roll in degrees) as a row-major 3x3.
void source_angle_matrix(const float angles[3], float m[3][3]);

} // namespace jr
