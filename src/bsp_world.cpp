#include "bsp_world.h"
#include "math_util.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace jr {
namespace {

struct Vec3d {
    double x, y, z;
};

inline Vec3d v_add(Vec3d a, Vec3d b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3d v_sub(Vec3d a, Vec3d b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3d v_scale(Vec3d a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double v_dot(Vec3d a, Vec3d b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3d v_cross(Vec3d a, Vec3d b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double v_len(Vec3d a) { return std::sqrt(v_dot(a, a)); }

// Build a large base polygon on plane (n . p = d), counter-clockwise when viewed from +n.
void make_base_winding(const BrushPlane& p, std::vector<Vec3d>& poly) {
    poly.clear();
    const Vec3d n = {p.nx, p.ny, p.nz};
    const double nlen = v_len(n);
    if (nlen < 1e-6) return;
    const Vec3d nn = v_scale(n, 1.0 / nlen);

    // Choose an axis least aligned with nn.
    Vec3d up = (std::fabs(nn.z) < 0.9) ? Vec3d{0.0, 0.0, 1.0} : Vec3d{1.0, 0.0, 0.0};
    Vec3d right = v_cross(up, nn);
    const double rlen = v_len(right);
    if (rlen < 1e-6) return;
    right = v_scale(right, 1.0 / rlen);
    up = v_cross(nn, right);

    constexpr double kMaxCoord = 32768.0;
    const Vec3d org = v_scale(nn, static_cast<double>(p.dist) / nlen);
    const Vec3d rx = v_scale(right, kMaxCoord);
    const Vec3d ry = v_scale(up, kMaxCoord);

    // CCW when looking from +n: right x up = -nn? Wait: up = nn x right, so
    // (rx) x (ry) = right x (nn x right) = nn! Check: v1-v0 = 2*rx, v2-v0 = 2*rx + 2*ry -> cross = +4*nn.
    poly.push_back(v_sub(v_sub(org, rx), ry));
    poly.push_back(v_sub(v_add(org, rx), ry));
    poly.push_back(v_add(v_add(org, rx), ry));
    poly.push_back(v_add(v_sub(org, rx), ry));
}

// Clip polygon against half-space (n . p <= dist).
void clip_polygon(std::vector<Vec3d>& poly, const BrushPlane& clip) {
    if (poly.size() < 3) { poly.clear(); return; }
    constexpr double kEps = 0.01; // Source units (~0.25mm)
    const Vec3d n = {clip.nx, clip.ny, clip.nz};
    const double d = clip.dist;

    std::vector<double> dists(poly.size());
    int front = 0, back = 0;
    for (std::size_t i = 0; i < poly.size(); ++i) {
        const double dist = v_dot(poly[i], n) - d;
        dists[i] = dist;
        if (dist > kEps) ++front;
        else if (dist < -kEps) ++back;
    }
    if (front == 0) return;          // entirely inside
    if (back == 0) { poly.clear(); return; } // entirely outside

    std::vector<Vec3d> out;
    out.reserve(poly.size() + 2);
    for (std::size_t i = 0; i < poly.size(); ++i) {
        const std::size_t j = (i + 1) % poly.size();
        const Vec3d p0 = poly[i], p1 = poly[j];
        const double d0 = dists[i], d1 = dists[j];
        const bool in0 = d0 <= kEps;
        const bool in1 = d1 <= kEps;

        if (in0) out.push_back(p0);
        if (in0 != in1) {
            const double denom = d0 - d1;
            if (std::fabs(denom) > 1e-12) {
                const double t = d0 / denom;
                out.push_back(v_add(p0, v_scale(v_sub(p1, p0), t)));
            }
        }
    }
    poly.swap(out);
}

// Verified engine.dll offsets for VTMB build vtmb-x86-80d73e74-9d00b2c1-c546f4de-2ce854dd
// (image base 0x20000000; g_CollisionBSPData at 0x2034AAF0).
constexpr std::uintptr_t kRvaCollisionBspData = 0x34AAF0;
constexpr std::size_t kOffMapName       = 0x04;
constexpr std::size_t kOffNumBrushSides = 0x84;
constexpr std::size_t kOffBrushSides    = 0x88;      // 12 bytes each: +0 cplane_t*, +4 csurface_t*, +8 u16 bBevel
constexpr std::size_t kOffNumPlanes     = 0xC0088;
constexpr std::size_t kOffPlanes        = 0xC008C;   // 20 bytes each: float n[3], float dist, u8 type, u8 signbits
constexpr std::size_t kOffNumNodes      = 0x200104;
constexpr std::size_t kOffNodes         = 0x200108;  // 12 bytes each: +0 cplane_t*, +4 int children[2]
constexpr std::size_t kOffNumLeafs      = 0x2C0090;
constexpr std::size_t kOffLeafs         = 0x2C0094;  // 20 bytes each: +12 u16 firstleafbrush, +14 u16 numleafbrushes
constexpr std::size_t kOffNumLeafBrushes = 0x4001FC;
constexpr std::size_t kOffLeafBrushes   = 0x400200;  // u16[65536]
constexpr std::size_t kOffNumCModels    = 0x420160;
constexpr std::size_t kOffCModels       = 0x420164;  // 52 bytes each: +36 int headnode
constexpr std::size_t kOffNumBrushes    = 0x42D164;
constexpr std::size_t kOffBrushes       = 0x42D168;  // 24 bytes each: +0 contents, +4 numsides, +8 firstbrushside

constexpr int kContentsSolid = 0x1;

struct RawBrush {
    int contents;
    int numsides;
    int firstbrushside;
};

struct RawNode {
    int child0;
    int child1;
};

struct RawLeaf {
    std::uint16_t firstleafbrush;
    std::uint16_t numleafbrushes;
};

// SEH-guarded snapshot of engine.dll's CCollisionBSPData into plain vectors (no C++ unwinding inside __try).
struct BspSnapshot {
    char map_name[128] = {};
    int num_brushes = 0;
    int num_brushsides = 0;
    int num_nodes = 0;
    int num_leafs = 0;
    int num_leafbrushes = 0;
    int world_headnode = 0;
    bool ok = false;
};

bool read_bsp_header_seh(const unsigned char* bsp, BspSnapshot& out) {
    __try {
        std::memcpy(out.map_name, bsp + kOffMapName, sizeof(out.map_name) - 1);
        out.map_name[sizeof(out.map_name) - 1] = '\0';
        if (out.map_name[0] == '\0') return false;

        out.num_brushes     = *reinterpret_cast<const int*>(bsp + kOffNumBrushes);
        out.num_brushsides  = *reinterpret_cast<const int*>(bsp + kOffNumBrushSides);
        out.num_nodes       = *reinterpret_cast<const int*>(bsp + kOffNumNodes);
        out.num_leafs       = *reinterpret_cast<const int*>(bsp + kOffNumLeafs);
        out.num_leafbrushes = *reinterpret_cast<const int*>(bsp + kOffNumLeafBrushes);
        const int num_cmodels = *reinterpret_cast<const int*>(bsp + kOffNumCModels);
        if (out.num_brushes <= 0 || out.num_brushes > 8192 ||
            out.num_brushsides <= 0 || out.num_brushsides > 65536 ||
            out.num_nodes <= 0 || out.num_nodes > 65536 ||
            out.num_leafs <= 0 || out.num_leafs > 65536 ||
            out.num_leafbrushes <= 0 || out.num_leafbrushes > 65536 ||
            num_cmodels <= 0 || num_cmodels > 1024) {
            return false;
        }
        out.world_headnode = *reinterpret_cast<const int*>(bsp + kOffCModels + 36);
        out.ok = true;
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

bool read_bsp_arrays_seh(
    const unsigned char* bsp,
    const BspSnapshot& hdr,
    RawBrush* brushes,
    BrushPlane* side_planes,
    std::uint8_t* side_valid,
    RawNode* nodes,
    RawLeaf* leafs,
    std::uint16_t* leafbrushes)
{
    __try {
        for (int i = 0; i < hdr.num_brushes; ++i) {
            const unsigned char* b = bsp + kOffBrushes + static_cast<std::size_t>(i) * 24;
            brushes[i].contents       = *reinterpret_cast<const int*>(b + 0);
            brushes[i].numsides       = *reinterpret_cast<const int*>(b + 4);
            brushes[i].firstbrushside = *reinterpret_cast<const int*>(b + 8);
        }
        for (int i = 0; i < hdr.num_brushsides; ++i) {
            const unsigned char* s = bsp + kOffBrushSides + static_cast<std::size_t>(i) * 12;
            const auto* plane = *reinterpret_cast<const float* const*>(s + 0);
            const std::uint16_t bevel = *reinterpret_cast<const std::uint16_t*>(s + 8);
            if (!plane || bevel != 0) {
                side_valid[i] = 0;
                continue;
            }
            const float nx = plane[0], ny = plane[1], nz = plane[2], dist = plane[3];
            if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz) || !std::isfinite(dist)) {
                side_valid[i] = 0;
                continue;
            }
            side_planes[i] = {nx, ny, nz, dist};
            side_valid[i] = 1;
        }
        for (int i = 0; i < hdr.num_nodes; ++i) {
            const unsigned char* n = bsp + kOffNodes + static_cast<std::size_t>(i) * 12;
            nodes[i].child0 = *reinterpret_cast<const int*>(n + 4);
            nodes[i].child1 = *reinterpret_cast<const int*>(n + 8);
        }
        for (int i = 0; i < hdr.num_leafs; ++i) {
            const unsigned char* l = bsp + kOffLeafs + static_cast<std::size_t>(i) * 20;
            leafs[i].firstleafbrush = *reinterpret_cast<const std::uint16_t*>(l + 12);
            leafs[i].numleafbrushes = *reinterpret_cast<const std::uint16_t*>(l + 14);
        }
        std::memcpy(leafbrushes, bsp + kOffLeafBrushes, static_cast<std::size_t>(hdr.num_leafbrushes) * sizeof(std::uint16_t));
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

} // namespace

void clip_brush_to_triangles(
    const BrushPlane* planes, int plane_count,
    JPH::TriangleList& out_tris)
{
    if (!planes || plane_count < 4) return;
    std::vector<Vec3d> poly;
    poly.reserve(32);

    for (int i = 0; i < plane_count; ++i) {
        make_base_winding(planes[i], poly);
        for (int j = 0; j < plane_count && poly.size() >= 3; ++j) {
            if (j == i) continue;
            clip_polygon(poly, planes[j]);
        }
        if (poly.size() < 3) continue;

        // Fan-triangulate and scale to Jolt meters.
        const JPH::Float3 v0(
            static_cast<float>(poly[0].x * kSourceToJolt),
            static_cast<float>(poly[0].y * kSourceToJolt),
            static_cast<float>(poly[0].z * kSourceToJolt));
        for (std::size_t k = 1; k + 1 < poly.size(); ++k) {
            const JPH::Float3 v1(
                static_cast<float>(poly[k].x * kSourceToJolt),
                static_cast<float>(poly[k].y * kSourceToJolt),
                static_cast<float>(poly[k].z * kSourceToJolt));
            const JPH::Float3 v2(
                static_cast<float>(poly[k + 1].x * kSourceToJolt),
                static_cast<float>(poly[k + 1].y * kSourceToJolt),
                static_cast<float>(poly[k + 1].z * kSourceToJolt));
            // Skip degenerate slivers (< 1e-6 m^2).
            const JPH::Vec3 e1 = JPH::Vec3(v1) - JPH::Vec3(v0);
            const JPH::Vec3 e2 = JPH::Vec3(v2) - JPH::Vec3(v0);
            if (e1.Cross(e2).LengthSq() < 1e-10f) continue;
            out_tris.emplace_back(v0, v1, v2);
        }
    }
}

bool extract_world_triangles_from_engine(
    JPH::TriangleList& out_tris,
    std::string& out_map_name,
    std::string& out_summary)
{
    out_tris.clear();
    out_map_name.clear();
    out_summary.clear();

    HMODULE engine = GetModuleHandleW(L"engine.dll");
    if (!engine) {
        out_summary = "engine.dll not loaded";
        return false;
    }
    const auto* bsp = reinterpret_cast<const unsigned char*>(engine) + kRvaCollisionBspData;
    BspSnapshot hdr;
    if (!read_bsp_header_seh(bsp, hdr) || !hdr.ok) {
        out_summary = "g_CollisionBSPData empty or unrecognized";
        return false;
    }
    out_map_name = hdr.map_name;

    std::vector<RawBrush> brushes(static_cast<std::size_t>(hdr.num_brushes));
    std::vector<BrushPlane> side_planes(static_cast<std::size_t>(hdr.num_brushsides));
    std::vector<std::uint8_t> side_valid(static_cast<std::size_t>(hdr.num_brushsides), 0);
    std::vector<RawNode> nodes(static_cast<std::size_t>(hdr.num_nodes));
    std::vector<RawLeaf> leafs(static_cast<std::size_t>(hdr.num_leafs));
    std::vector<std::uint16_t> leafbrushes(static_cast<std::size_t>(hdr.num_leafbrushes));

    if (!read_bsp_arrays_seh(bsp, hdr, brushes.data(), side_planes.data(), side_valid.data(),
                             nodes.data(), leafs.data(), leafbrushes.data())) {
        out_summary = "failed reading CCollisionBSPData arrays";
        return false;
    }

    // Walk worldspawn's BSP tree (cmodels[0].headnode) to mark only worldspawn brushes.
    std::vector<std::uint8_t> world_brush_mark(static_cast<std::size_t>(hdr.num_brushes), 0);
    std::vector<int> stack;
    stack.reserve(1024);
    stack.push_back(hdr.world_headnode);
    int visited = 0;
    while (!stack.empty() && visited < 200000) {
        const int idx = stack.back();
        stack.pop_back();
        ++visited;
        if (idx < 0) {
            const int leaf_idx = ~idx;
            if (leaf_idx >= 0 && leaf_idx < hdr.num_leafs) {
                const RawLeaf& lf = leafs[static_cast<std::size_t>(leaf_idx)];
                for (int k = 0; k < lf.numleafbrushes; ++k) {
                    const int lb_i = static_cast<int>(lf.firstleafbrush) + k;
                    if (lb_i >= 0 && lb_i < hdr.num_leafbrushes) {
                        const int b_i = leafbrushes[static_cast<std::size_t>(lb_i)];
                        if (b_i >= 0 && b_i < hdr.num_brushes) {
                            world_brush_mark[static_cast<std::size_t>(b_i)] = 1;
                        }
                    }
                }
            }
        } else if (idx < hdr.num_nodes) {
            stack.push_back(nodes[static_cast<std::size_t>(idx)].child0);
            stack.push_back(nodes[static_cast<std::size_t>(idx)].child1);
        }
    }

    int solid_brushes = 0;
    std::vector<BrushPlane> bplanes;
    bplanes.reserve(32);
    out_tris.reserve(16384);

    for (int i = 0; i < hdr.num_brushes; ++i) {
        if (!world_brush_mark[static_cast<std::size_t>(i)]) continue;
        const RawBrush& b = brushes[static_cast<std::size_t>(i)];
        if ((b.contents & kContentsSolid) == 0) continue;
        if (b.numsides < 4 || b.firstbrushside < 0 || b.firstbrushside + b.numsides > hdr.num_brushsides) continue;

        bplanes.clear();
        for (int s = 0; s < b.numsides; ++s) {
            const int si = b.firstbrushside + s;
            if (side_valid[static_cast<std::size_t>(si)]) {
                bplanes.push_back(side_planes[static_cast<std::size_t>(si)]);
            }
        }
        if (bplanes.size() >= 4) {
            clip_brush_to_triangles(bplanes.data(), static_cast<int>(bplanes.size()), out_tris);
            ++solid_brushes;
        }
    }

    char buf[256];
    std::snprintf(buf, sizeof(buf), "engine BSP '%s': %d solid world brushes -> %u triangles",
                  hdr.map_name, solid_brushes, static_cast<unsigned>(out_tris.size()));
    out_summary = buf;
    return !out_tris.empty();
}

bool extract_world_triangles_from_bsp_file(
    const char* bsp_path,
    JPH::TriangleList& out_tris,
    std::string& out_summary,
    bool include_displacements)
{
    MapCollisionOptions o;
    o.include_displacements = include_displacements;
    o.include_static_props = false;
    o.include_brush_entities = false;
    MapCollisionInfo info;
    return extract_map_collision_from_bsp_file(bsp_path, o, out_tris, info, out_summary);
}

namespace {

// The entity lump as key/value maps (only what the collision needs: classname, model, origin, angles, flags).
std::vector<std::vector<std::pair<std::string, std::string>>> parse_entity_lump(const std::vector<std::uint8_t>& lump) {
    std::vector<std::vector<std::pair<std::string, std::string>>> ents;
    std::vector<std::pair<std::string, std::string>> cur;
    bool in_block = false;
    std::size_t i = 0;
    const std::size_t n = lump.size();
    auto read_quoted = [&](std::string& out) -> bool {
        out.clear();
        ++i; // opening quote
        while (i < n && lump[i] != '"') out.push_back(static_cast<char>(lump[i++]));
        if (i >= n) return false;
        ++i;
        return true;
    };
    std::string key, value;
    while (i < n) {
        const char c = static_cast<char>(lump[i]);
        if (c == '{') { in_block = true; cur.clear(); ++i; continue; }
        if (c == '}') { if (in_block) ents.push_back(cur); in_block = false; ++i; continue; }
        if (c == '"' && in_block) {
            if (!read_quoted(key)) break;
            while (i < n && lump[i] != '"' && lump[i] != '}') ++i;
            if (i >= n || lump[i] != '"' || !read_quoted(value)) break;
            cur.emplace_back(key, value);
            continue;
        }
        if (c == '\0') break;
        ++i;
    }
    return ents;
}

const std::string* kv_find(const std::vector<std::pair<std::string, std::string>>& e, const char* key) {
    for (const auto& kv : e) if (_stricmp(kv.first.c_str(), key) == 0) return &kv.second;
    return nullptr;
}

bool kv_is(const std::vector<std::pair<std::string, std::string>>& e, const char* key, const char* value) {
    const std::string* v = kv_find(e, key);
    return v && _stricmp(v->c_str(), value) == 0;
}

// A brush entity that never moves and stops bodies for the whole level.
bool is_static_solid_brush_entity(const std::vector<std::pair<std::string, std::string>>& e) {
    const std::string* cls = kv_find(e, "classname");
    if (!cls) return false;
    if (kv_find(e, "parentname") || kv_is(e, "StartHidden", "1")) return false;
    if (_stricmp(cls->c_str(), "func_lod") == 0) return !kv_is(e, "Solid", "1"); // 0 = solid, 1 = not solid
    if (_stricmp(cls->c_str(), "func_wall") == 0) return true;
    if (_stricmp(cls->c_str(), "func_brush") == 0) {
        // Solidity: 0 toggles with Enable/Disable, 1 never solid, 2 always solid.
        if (kv_is(e, "Solidity", "2")) return true;
        if (kv_is(e, "Solidity", "1")) return false;
        return !kv_is(e, "StartDisabled", "1") && !kv_find(e, "targetname"); // a named toggle may switch off later
    }
    return false;
}

bool parse_vec3(const std::string* s, float out[3]) {
    out[0] = out[1] = out[2] = 0.0f;
    if (!s) return false;
    return sscanf_s(s->c_str(), "%f %f %f", &out[0], &out[1], &out[2]) == 3 &&
           std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]);
}

} // namespace

bool resolve_map_bsp_path(const char* map_name, std::string& out_path) {
    out_path.clear();
    if (!map_name || !*map_name) return false;
    std::string base;
    std::vector<std::string> dirs;
    if (!DiskGameFiles::running_game(base, dirs)) return false;
    for (const auto& gd : dirs) {
        std::string path = base + "\\" + gd + "\\maps\\" + map_name + ".bsp";
        if (GetFileAttributesA(path.c_str()) != INVALID_FILE_ATTRIBUTES) {
            out_path = path;
            return true;
        }
    }
    return false;
}

bool read_bsp_static_props(const char* bsp_path, std::vector<StaticPropInstance>& out) {
    out.clear();
    std::FILE* f = nullptr;
    if (!bsp_path || fopen_s(&f, bsp_path, "rb") != 0 || !f) return false;
    struct LumpEntry { std::int32_t fileofs, filelen, version; char fourcc[4]; };
    struct BspHeader { char ident[4]; std::int32_t version; LumpEntry lumps[64]; };
    BspHeader hdr = {};
    bool ok = std::fread(&hdr, sizeof(hdr), 1, f) == 1 && std::memcmp(hdr.ident, "VBSP", 4) == 0 && hdr.version == 17;
    std::vector<std::uint8_t> game, sprp;
    int version = 0;
    if (ok) {
        const LumpEntry& l = hdr.lumps[35];
        ok = l.fileofs > 0 && l.filelen >= 4 && l.filelen < (1 << 20);
        if (ok) {
            game.resize(static_cast<std::size_t>(l.filelen));
            ok = std::fseek(f, l.fileofs, SEEK_SET) == 0 && std::fread(game.data(), 1, game.size(), f) == game.size();
        }
    }
    if (ok) {
        ok = false;
        std::int32_t count = 0;
        std::memcpy(&count, game.data(), 4);
        for (std::int32_t g = 0; g < count && g < 64 && 4u + 16u * static_cast<std::size_t>(g + 1) <= game.size(); ++g) {
            const std::uint8_t* gl = game.data() + 4 + 16 * g;
            if (std::memcmp(gl, "prps", 4) != 0) continue;
            std::uint16_t v = 0;
            std::int32_t fileofs = 0, filelen = 0;
            std::memcpy(&v, gl + 6, 2);
            std::memcpy(&fileofs, gl + 8, 4);
            std::memcpy(&filelen, gl + 12, 4);
            if (fileofs <= 0 || filelen <= 0 || filelen > 32 * 1024 * 1024) break;
            sprp.resize(static_cast<std::size_t>(filelen));
            ok = std::fseek(f, fileofs, SEEK_SET) == 0 && std::fread(sprp.data(), 1, sprp.size(), f) == sprp.size();
            version = v;
            break;
        }
    }
    std::fclose(f);
    return ok && parse_static_prop_lump(sprp.data(), sprp.size(), version, out);
}

bool extract_map_collision_from_bsp_file(
    const char* bsp_path,
    const MapCollisionOptions& options,
    JPH::TriangleList& out_tris,
    MapCollisionInfo& info,
    std::string& out_summary)
{
    const bool include_displacements = options.include_displacements;
    out_tris.clear();
    out_summary.clear();
    info = MapCollisionInfo{};
    if (!bsp_path || !*bsp_path) { out_summary = "empty bsp path"; return false; }

    std::FILE* f = nullptr;
    if (fopen_s(&f, bsp_path, "rb") != 0) f = nullptr;
    if (!f) { out_summary = std::string("cannot open ") + bsp_path; return false; }

    struct LumpEntry { std::int32_t fileofs, filelen, version; char fourcc[4]; };
    struct BspHeader { char ident[4]; std::int32_t version; LumpEntry lumps[64]; };
    BspHeader hdr = {};
    if (std::fread(&hdr, sizeof(hdr), 1, f) != 1 ||
        std::memcmp(hdr.ident, "VBSP", 4) != 0 || hdr.version != 17) {
        std::fclose(f);
        out_summary = std::string("not a VTMB BSP v17 file: ") + bsp_path;
        return false;
    }

    auto read_lump = [&](int idx, std::vector<std::uint8_t>& buf) -> bool {
        const LumpEntry& l = hdr.lumps[idx];
        if (l.fileofs < 0 || l.filelen <= 0 || l.filelen > 64 * 1024 * 1024) return false;
        buf.resize(static_cast<std::size_t>(l.filelen));
        if (std::fseek(f, l.fileofs, SEEK_SET) != 0) return false;
        return std::fread(buf.data(), 1, buf.size(), f) == buf.size();
    };

    std::vector<std::uint8_t> b_planes, b_nodes, b_leafs, b_models, b_leafbrushes, b_brushes, b_brushsides;
    const bool ok =
        read_lump(1, b_planes) &&
        read_lump(5, b_nodes) &&
        read_lump(10, b_leafs) &&
        read_lump(14, b_models) &&
        read_lump(17, b_leafbrushes) &&
        read_lump(18, b_brushes) &&
        read_lump(19, b_brushsides);

    // Optional displacement terrain lumps (LUMP_VERTEXES=3, LUMP_FACES=7, LUMP_EDGES=12, LUMP_SURFEDGES=13, LUMP_DISPINFO=26, LUMP_DISP_VERTS=33).
    std::vector<std::uint8_t> b_verts, b_faces, b_edges, b_surfedges, b_dispinfo, b_dispverts;
    bool has_disps = false;
    if (ok && include_displacements && hdr.lumps[26].filelen > 0 && hdr.lumps[33].filelen > 0) {
        has_disps =
            read_lump(3, b_verts) &&
            read_lump(7, b_faces) &&
            read_lump(12, b_edges) &&
            read_lump(13, b_surfedges) &&
            read_lump(26, b_dispinfo) &&
            read_lump(33, b_dispverts);
    }
    // Brush entities (the entity lump) and static props (the "sprp" game lump; its offsets are from the file's start).
    std::vector<std::uint8_t> b_entities, b_sprp;
    int sprp_version = 0;
    if (ok && options.include_brush_entities) read_lump(0, b_entities);
    if (ok && options.include_static_props && options.read_file) {
        std::vector<std::uint8_t> b_game;
        if (read_lump(35, b_game) && b_game.size() >= 4) {
            std::int32_t count = 0;
            std::memcpy(&count, b_game.data(), 4);
            for (std::int32_t g = 0; g < count && g < 64 && 4u + 16u * static_cast<std::size_t>(g + 1) <= b_game.size(); ++g) {
                const std::uint8_t* gl = b_game.data() + 4 + 16 * g;
                std::int32_t fileofs = 0, filelen = 0;
                std::uint16_t version = 0;
                std::memcpy(&version, gl + 6, 2);
                std::memcpy(&fileofs, gl + 8, 4);
                std::memcpy(&filelen, gl + 12, 4);
                if (std::memcmp(gl, "prps", 4) != 0) continue; // 'sprp' stored little-endian
                if (fileofs <= 0 || filelen <= 0 || filelen > 32 * 1024 * 1024) break;
                b_sprp.resize(static_cast<std::size_t>(filelen));
                if (std::fseek(f, fileofs, SEEK_SET) != 0 || std::fread(b_sprp.data(), 1, b_sprp.size(), f) != b_sprp.size()) b_sprp.clear();
                sprp_version = version;
                break;
            }
        }
    }
    std::fclose(f);
    if (!ok) {
        out_summary = std::string("missing required BSP lumps in ") + bsp_path;
        return false;
    }

    const int num_planes      = static_cast<int>(b_planes.size() / 20);
    const int num_nodes       = static_cast<int>(b_nodes.size() / 32);
    const int num_leafs       = static_cast<int>(b_leafs.size() / 32);
    const int num_models      = static_cast<int>(b_models.size() / 48);
    const int num_leafbrushes = static_cast<int>(b_leafbrushes.size() / 2);
    const int num_brushes     = static_cast<int>(b_brushes.size() / 12);
    const int num_brushsides  = static_cast<int>(b_brushsides.size() / 8);
    if (num_planes <= 0 || num_nodes <= 0 || num_leafs <= 0 || num_models <= 0 || num_brushes <= 0 || num_brushsides <= 0) {
        out_summary = "empty BSP lump counts";
        return false;
    }

    // dmodel_t (48 bytes): +0 mins, +12 maxs, +24 origin, +36 headnode (verified in CMod_LoadSubmodels 0x20033640).
    const auto* leafbrushes = reinterpret_cast<const std::uint16_t*>(b_leafbrushes.data());
    std::vector<int> stack;
    stack.reserve(1024);
    // Marks the brushes below one model's BSP tree.
    auto mark_model_brushes = [&](int model, std::vector<std::uint8_t>& mark) {
        std::int32_t headnode = 0;
        std::memcpy(&headnode, b_models.data() + static_cast<std::size_t>(model) * 48 + 36, sizeof(headnode));
        stack.clear();
        stack.push_back(headnode);
        int visited = 0;
        while (!stack.empty() && visited < 200000) {
            const int idx = stack.back();
            stack.pop_back();
            ++visited;
            if (idx < 0) {
                const int leaf_idx = ~idx;
                if (leaf_idx >= 0 && leaf_idx < num_leafs) {
                    // dleaf_t (32 bytes): +24 u16 firstleafbrush, +26 u16 numleafbrushes (verified in CMod_LoadLeafs 0x200331a0).
                    const std::uint8_t* lf = b_leafs.data() + static_cast<std::size_t>(leaf_idx) * 32;
                    std::uint16_t first_lb = 0, num_lb = 0;
                    std::memcpy(&first_lb, lf + 24, 2);
                    std::memcpy(&num_lb, lf + 26, 2);
                    for (int k = 0; k < num_lb; ++k) {
                        const int lb_i = static_cast<int>(first_lb) + k;
                        if (lb_i >= 0 && lb_i < num_leafbrushes) {
                            const int b_i = leafbrushes[lb_i];
                            if (b_i >= 0 && b_i < num_brushes) mark[static_cast<std::size_t>(b_i)] = 1;
                        }
                    }
                }
            } else if (idx < num_nodes) {
                // dnode_t (32 bytes): +4 int children[2] (verified in CMod_LoadNodes 0x20033730).
                const std::uint8_t* nd = b_nodes.data() + static_cast<std::size_t>(idx) * 32;
                std::int32_t c0 = 0, c1 = 0;
                std::memcpy(&c0, nd + 4, 4);
                std::memcpy(&c1, nd + 8, 4);
                stack.push_back(c0);
                stack.push_back(c1);
            }
        }
    };

    std::vector<BrushPlane> bplanes;
    bplanes.reserve(32);
    out_tris.reserve(16384);
    // Clips every marked brush that stops bodies into triangles; returns how many brushes were added.
    auto add_marked_brushes = [&](const std::vector<std::uint8_t>& mark) {
        int added = 0;
        for (int i = 0; i < num_brushes; ++i) {
            if (!mark[static_cast<std::size_t>(i)]) continue;
            // dbrush_t (12 bytes): +0 firstside, +4 numsides, +8 contents (verified in CMod_LoadBrushes 0x200334a0).
            const std::uint8_t* br = b_brushes.data() + static_cast<std::size_t>(i) * 12;
            std::int32_t firstside = 0, numsides = 0, contents = 0;
            std::memcpy(&firstside, br + 0, 4);
            std::memcpy(&numsides,  br + 4, 4);
            std::memcpy(&contents,  br + 8, 4);
            if ((contents & kContentsBlocksBodies) == 0) continue;
            if (numsides < 4 || firstside < 0 || firstside + numsides > num_brushsides) continue;

            bplanes.clear();
            for (int s = 0; s < numsides; ++s) {
                // dbrushside_t (8 bytes): +0 u16 planenum, +2 i16 texinfo, +4 i16 dispinfo, +6 i16 bevel.
                const std::uint8_t* bs = b_brushsides.data() + static_cast<std::size_t>(firstside + s) * 8;
                std::uint16_t planenum = 0;
                std::int16_t bevel = 0;
                std::memcpy(&planenum, bs + 0, 2);
                std::memcpy(&bevel, bs + 6, 2);
                if (bevel != 0 || planenum >= static_cast<std::uint16_t>(num_planes)) continue;
                const std::uint8_t* pl = b_planes.data() + static_cast<std::size_t>(planenum) * 20;
                float vals[4];
                std::memcpy(vals, pl, sizeof(vals));
                if (!std::isfinite(vals[0]) || !std::isfinite(vals[1]) || !std::isfinite(vals[2]) || !std::isfinite(vals[3])) continue;
                bplanes.push_back({vals[0], vals[1], vals[2], vals[3]});
            }
            if (bplanes.size() >= 4) {
                const std::size_t first = out_tris.size();
                clip_brush_to_triangles(bplanes.data(), static_cast<int>(bplanes.size()), out_tris);
                // v0.7.1: grates (fences, cages, vents) stop bodies but not bullets (the game's MASK_SHOT 0x46004003, verified
                // in vampire.dll sub_10267B60, has no CONTENTS_GRATE): marked so corpse shots pass them.
                if ((contents & (kContentsSolid | kContentsWindow)) == 0 && (contents & kContentsGrate) != 0) {
                    for (std::size_t t = first; t < out_tris.size(); ++t) out_tris[t].mMaterialIndex = kMaterialShotThrough;
                }
                ++added;
            }
        }
        return added;
    };

    std::vector<std::uint8_t> brush_mark(static_cast<std::size_t>(num_brushes), 0);
    mark_model_brushes(0, brush_mark);
    const int solid_brushes = add_marked_brushes(brush_mark);
    info.world_brushes = solid_brushes;

    // Brush entities that never move and are always solid: their own model's brushes, placed at the entity.
    if (!b_entities.empty()) {
        for (const auto& e : parse_entity_lump(b_entities)) {
            if (!is_static_solid_brush_entity(e)) continue;
            const std::string* model = kv_find(e, "model");
            if (!model || model->size() < 2 || (*model)[0] != '*') continue;
            const int mi = std::atoi(model->c_str() + 1);
            if (mi <= 0 || mi >= num_models) continue;
            float origin[3], angles[3];
            parse_vec3(kv_find(e, "origin"), origin);
            parse_vec3(kv_find(e, "angles"), angles);
            std::fill(brush_mark.begin(), brush_mark.end(), static_cast<std::uint8_t>(0));
            mark_model_brushes(mi, brush_mark);
            const std::size_t first_tri = out_tris.size();
            if (add_marked_brushes(brush_mark) == 0) continue;
            const bool moved = origin[0] != 0.0f || origin[1] != 0.0f || origin[2] != 0.0f ||
                               angles[0] != 0.0f || angles[1] != 0.0f || angles[2] != 0.0f;
            if (moved) {
                float m[3][3];
                source_angle_matrix(angles, m);
                for (std::size_t t = first_tri; t < out_tris.size(); ++t) {
                    for (auto& v : out_tris[t].mV) {
                        const float lx = v.x * kJoltToSource, ly = v.y * kJoltToSource, lz = v.z * kJoltToSource;
                        v.x = (m[0][0] * lx + m[0][1] * ly + m[0][2] * lz + origin[0]) * kSourceToJolt;
                        v.y = (m[1][0] * lx + m[1][1] * ly + m[1][2] * lz + origin[1]) * kSourceToJolt;
                        v.z = (m[2][0] * lx + m[2][1] * ly + m[2][2] * lz + origin[2]) * kSourceToJolt;
                    }
                }
            }
            StaticBrushBox box;
            float mn[3], mx[3];
            std::memcpy(mn, b_models.data() + static_cast<std::size_t>(mi) * 48, 12);
            std::memcpy(mx, b_models.data() + static_cast<std::size_t>(mi) * 48 + 12, 12);
            for (int k = 0; k < 3; ++k) { box.mins[k] = mn[k] + origin[k]; box.maxs[k] = mx[k] + origin[k]; }
            info.brush_boxes.push_back(box);
            ++info.brush_entities;
        }
    }

    // Tessellate solid BSP displacements (VTMB BSP v17: ddispinfo_t = 176 bytes, dface_t = 104 bytes, CDispVert = 20 bytes).
    int disp_count = 0;
    std::size_t disp_tris = 0;
    if (has_disps) {
        const int num_verts     = static_cast<int>(b_verts.size() / 12);
        const int num_faces     = static_cast<int>(b_faces.size() / 104);
        const int num_edges     = static_cast<int>(b_edges.size() / 4);
        const int num_surfedges = static_cast<int>(b_surfedges.size() / 4);
        const int num_disps     = static_cast<int>(b_dispinfo.size() / 176);
        const int num_dverts    = static_cast<int>(b_dispverts.size() / 20);

        std::vector<JPH::Float3> grid;
        for (int di = 0; di < num_disps; ++di) {
            const std::uint8_t* dp = b_dispinfo.data() + static_cast<std::size_t>(di) * 176;
            float start_pos[3];
            std::int32_t vstart = 0, power = 0, contents = 0;
            std::uint16_t mapface = 0;
            std::memcpy(start_pos, dp + 0, 12);
            std::memcpy(&vstart,   dp + 12, 4);
            std::memcpy(&power,    dp + 20, 4);
            std::memcpy(&contents, dp + 32, 4);
            std::memcpy(&mapface,  dp + 36, 2);

            if (power < 2 || power > 4) continue;
            if (contents != 0 && (contents & kContentsSolid) == 0) continue;
            if (mapface >= static_cast<std::uint16_t>(num_faces)) continue;

            const int side = (1 << power) + 1;
            const int nverts = side * side;
            if (vstart < 0 || vstart + nverts > num_dverts) continue;

            // VTMB BSP v17 dface_t (104 bytes): +36 int32 firstedge, +40 int16 numedges.
            const std::uint8_t* fp = b_faces.data() + static_cast<std::size_t>(mapface) * 104;
            std::int32_t firstedge = 0;
            std::int16_t numedges = 0;
            std::memcpy(&firstedge, fp + 36, 4);
            std::memcpy(&numedges,  fp + 40, 2);
            if (numedges != 4 || firstedge < 0 || firstedge + 4 > num_surfedges) continue;

            float corners[4][3] = {};
            bool valid_face = true;
            for (int e = 0; e < 4; ++e) {
                std::int32_t se = 0;
                std::memcpy(&se, b_surfedges.data() + static_cast<std::size_t>(firstedge + e) * 4, 4);
                const int eidx = (se >= 0) ? se : -se;
                if (eidx < 0 || eidx >= num_edges) { valid_face = false; break; }
                std::uint16_t v0 = 0, v1 = 0;
                std::memcpy(&v0, b_edges.data() + static_cast<std::size_t>(eidx) * 4 + 0, 2);
                std::memcpy(&v1, b_edges.data() + static_cast<std::size_t>(eidx) * 4 + 2, 2);
                const int vi = (se >= 0) ? static_cast<int>(v0) : static_cast<int>(v1);
                if (vi < 0 || vi >= num_verts) { valid_face = false; break; }
                std::memcpy(corners[e], b_verts.data() + static_cast<std::size_t>(vi) * 12, 12);
            }
            if (!valid_face) continue;

            // Rotate corners so c[0] is closest to startPosition (Source CDispInfo convention).
            int best_c = 0;
            float best_d2 = 1e30f;
            for (int c = 0; c < 4; ++c) {
                const float dx = corners[c][0] - start_pos[0];
                const float dy = corners[c][1] - start_pos[1];
                const float dz = corners[c][2] - start_pos[2];
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best_d2) { best_d2 = d2; best_c = c; }
            }
            float c[4][3];
            for (int k = 0; k < 4; ++k) {
                std::memcpy(c[k], corners[(best_c + k) & 3], 12);
            }

            grid.resize(static_cast<std::size_t>(nverts));
            const float inv_s = 1.0f / static_cast<float>(side - 1);
            bool valid_grid = true;
            for (int y = 0; y < side; ++y) {
                const float v = static_cast<float>(y) * inv_s;
                float left[3], right[3];
                for (int a = 0; a < 3; ++a) {
                    left[a]  = c[0][a] + (c[1][a] - c[0][a]) * v;
                    right[a] = c[3][a] + (c[2][a] - c[3][a]) * v;
                }
                for (int x = 0; x < side; ++x) {
                    const float u = static_cast<float>(x) * inv_s;
                    const std::uint8_t* dv = b_dispverts.data() + static_cast<std::size_t>(vstart + y * side + x) * 20;
                    float vec[3], dist = 0.0f;
                    std::memcpy(vec, dv + 0, 12);
                    std::memcpy(&dist, dv + 12, 4);
                    const float px = (left[0] + (right[0] - left[0]) * u + vec[0] * dist) * kSourceToJolt;
                    const float py = (left[1] + (right[1] - left[1]) * u + vec[1] * dist) * kSourceToJolt;
                    const float pz = (left[2] + (right[2] - left[2]) * u + vec[2] * dist) * kSourceToJolt;
                    if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) { valid_grid = false; break; }
                    grid[static_cast<std::size_t>(y * side + x)] = JPH::Float3(px, py, pz);
                }
                if (!valid_grid) break;
            }
            if (!valid_grid) continue;

            for (int y = 0; y < side - 1; ++y) {
                for (int x = 0; x < side - 1; ++x) {
                    const JPH::Float3& p00 = grid[static_cast<std::size_t>(y * side + x)];
                    const JPH::Float3& p10 = grid[static_cast<std::size_t>(y * side + x + 1)];
                    const JPH::Float3& p01 = grid[static_cast<std::size_t>((y + 1) * side + x)];
                    const JPH::Float3& p11 = grid[static_cast<std::size_t>((y + 1) * side + x + 1)];
                    auto emit = [&](const JPH::Float3& a, const JPH::Float3& b, const JPH::Float3& d) {
                        const JPH::Vec3 e1 = JPH::Vec3(b) - JPH::Vec3(a);
                        const JPH::Vec3 e2 = JPH::Vec3(d) - JPH::Vec3(a);
                        if (e1.Cross(e2).LengthSq() >= 1e-10f) {
                            out_tris.emplace_back(a, b, d);
                            ++disp_tris;
                        }
                    };
                    if (((x + y) & 1) == 0) {
                        emit(p00, p01, p11);
                        emit(p00, p11, p10);
                    } else {
                        emit(p00, p01, p10);
                        emit(p10, p01, p11);
                    }
                }
            }
            ++disp_count;
        }
    }

    info.displacements = disp_count;

    // Static props: every solid prop_static's collision model, placed where the map puts it.
    if (!b_sprp.empty()) {
        std::vector<StaticPropInstance> props;
        if (parse_static_prop_lump(b_sprp.data(), b_sprp.size(), sprp_version, props)) {
            append_static_prop_triangles(props, options.read_file, out_tris, info.props);
        }
    }

    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "BSP file '%s': %d solid brushes + %d disps (%u disp tris) + %d brush entities + %d/%d static props "
                  "(%d models, %d without collision, %u tris) -> %u total triangles",
                  bsp_path, solid_brushes, disp_count, static_cast<unsigned>(disp_tris), info.brush_entities,
                  info.props.loaded, info.props.solid, info.props.models, info.props.missing,
                  static_cast<unsigned>(info.props.triangles), static_cast<unsigned>(out_tris.size()));
    out_summary = buf;
    return !out_tris.empty();
}

bool extract_world_triangles_for_map_name(
    const char* map_name,
    JPH::TriangleList& out_tris,
    std::string& out_summary,
    bool include_displacements)
{
    if (!map_name || !*map_name) { out_summary = "empty map name"; return false; }
    std::string path;
    if (!resolve_map_bsp_path(map_name, path)) {
        out_summary = std::string("maps/") + map_name + ".bsp not found on disk";
        return false;
    }
    return extract_world_triangles_from_bsp_file(path.c_str(), out_tris, out_summary, include_displacements);
}

} // namespace jr
