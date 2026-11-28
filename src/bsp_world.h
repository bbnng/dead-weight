#pragma once

#include "game_files.h"
#include "static_props.h"

#include <Jolt/Jolt.h>
#include <Jolt/Geometry/Triangle.h>
#include <string>
#include <vector>

namespace jr {

struct BrushPlane {
    float nx, ny, nz;
    float dist;
};

// World-space box (Source inches) of a static brush entity that was built into the world mesh: the kinematic prop scan
// skips the client entity it belongs to, which would otherwise add its (coarser) bounding box again.
struct StaticBrushBox {
    float mins[3] = {};
    float maxs[3] = {};
};

struct MapCollisionOptions {
    bool include_displacements = true;
    bool include_static_props = true;   // prop_static (dumpsters, cars, benches...) from the "sprp" game lump
    bool include_brush_entities = true; // solid, never-moving brush entities (func_lod, func_wall, func_brush)
    GameFileReader read_file;           // reads the props' .phy / .mdl; empty: no static props
};

struct MapCollisionInfo {
    int world_brushes = 0;
    int displacements = 0;
    int brush_entities = 0;
    StaticPropStats props;
    std::vector<StaticBrushBox> brush_boxes;
};

// Brush contents that stop a body: CONTENTS_SOLID | CONTENTS_WINDOW | CONTENTS_GRATE (glass panes and chain-link fences are
// solid to physics in Source; player / monster clips are not).
constexpr int kContentsBlocksBodies = 0x1 | 0x2 | 0x8;
constexpr int kContentsWindow = 0x2;
constexpr int kContentsGrate = 0x8;
// v0.7.1: Jolt triangle material index of world triangles that stop bodies but let bullets through (grates).
constexpr unsigned kMaterialShotThrough = 1;

// The whole collision of a VTMB BSP v17 file: solid world brushes, displacements, static props and static brush entities.
bool extract_map_collision_from_bsp_file(
    const char* bsp_path,
    const MapCollisionOptions& options,
    JPH::TriangleList& out_tris,
    MapCollisionInfo& info,
    std::string& out_summary);

// maps/<map_name>.bsp in the running game's folders (-game dir, Unofficial_Patch, Vampire).
bool resolve_map_bsp_path(const char* map_name, std::string& out_path);

// The static props of a BSP file (the "sprp" game lump), for tools and tests.
bool read_bsp_static_props(const char* bsp_path, std::vector<StaticPropInstance>& out);

// Pure geometry helper (offline-testable): clips a convex set of half-spaces
// (n . p <= dist) into outward-facing Jolt triangles in meters.
void clip_brush_to_triangles(
    const BrushPlane* planes, int plane_count,
    JPH::TriangleList& out_tris);

// Reads engine.dll's already-loaded CCollisionBSPData (verified offsets for
// VTMB build vtmb-x86-80d73e74-9d00b2c1-c546f4de-2ce854dd) and extracts all
// solid worldspawn brushes as Jolt triangles in meters.
bool extract_world_triangles_from_engine(
    JPH::TriangleList& out_tris,
    std::string& out_map_name,
    std::string& out_summary);

// Parses a VTMB Source BSP v17 file directly from disk and extracts all
// solid worldspawn brushes (model 0) plus optional displacement terrain as Jolt triangles in meters.
bool extract_world_triangles_from_bsp_file(
    const char* bsp_path,
    JPH::TriangleList& out_tris,
    std::string& out_summary,
    bool include_displacements = true);

// Resolves `maps/<map_name>.bsp` in the running game directory (-game arg,
// Unofficial_Patch, Vampire) and extracts its solid worldspawn brushes + optional displacements.
bool extract_world_triangles_for_map_name(
    const char* map_name,
    JPH::TriangleList& out_tris,
    std::string& out_summary,
    bool include_displacements = true);

} // namespace jr
