#include "static_props.h"
#include "math_util.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace jr {
namespace {

constexpr float kMetersToInches = 39.3700787f;

template <typename T>
bool rd(const std::uint8_t* d, std::size_t size, std::size_t off, T& out) {
    if (off > size || size - off < sizeof(T)) return false;
    std::memcpy(&out, d + off, sizeof(T));
    return true;
}

// Every triangle of a convex piece faces away from its middle.
void orient_outward(CollisionHull& h) {
    if (h.points.empty()) return;
    JPH::Vec3 c = JPH::Vec3::sZero();
    for (const auto& p : h.points) c += JPH::Vec3(p);
    c /= static_cast<float>(h.points.size());
    for (auto& t : h.tris) {
        const JPH::Vec3 a(h.points[t[0]]), b(h.points[t[1]]), d(h.points[t[2]]);
        const JPH::Vec3 n = (b - a).Cross(d - a);
        if (n.Dot(a - c) < 0.0f) std::swap(t[1], t[2]);
    }
}

void grow_bounds(ModelCollision& m, const JPH::Float3& p, bool& first) {
    const float v[3] = {p.x, p.y, p.z};
    for (int k = 0; k < 3; ++k) {
        if (first || v[k] < m.mins[k]) m.mins[k] = v[k];
        if (first || v[k] > m.maxs[k]) m.maxs[k] = v[k];
    }
    first = false;
}

bool parse_ledge(const std::uint8_t* d, std::size_t size, std::size_t ledge, CollisionHull& hull) {
    std::int32_t point_off = 0;
    std::int16_t ntri = 0;
    if (!rd(d, size, ledge, point_off) || !rd(d, size, ledge + 12, ntri)) return false;
    if (ntri <= 0 || ntri > 4096) return false;
    const std::int64_t points_at = static_cast<std::int64_t>(ledge) + point_off;
    if (points_at < 0 || points_at >= static_cast<std::int64_t>(size)) return false;
    std::unordered_map<std::uint32_t, std::uint16_t> remap;
    hull.points.clear();
    hull.tris.clear();
    for (int t = 0; t < ntri; ++t) {
        std::array<std::uint16_t, 3> tri{};
        bool ok = true;
        for (int e = 0; e < 3 && ok; ++e) {
            std::uint32_t edge = 0;
            if (!rd(d, size, ledge + 16 + 16 * static_cast<std::size_t>(t) + 4 + 4 * static_cast<std::size_t>(e), edge)) return false;
            const std::uint32_t pi = edge & 0xFFFFu;
            auto it = remap.find(pi);
            if (it == remap.end()) {
                float v[4];
                const std::size_t at = static_cast<std::size_t>(points_at) + 16u * pi;
                if (!rd(d, size, at, v)) return false;
                if (!std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2])) return false;
                if (std::fabs(v[0]) > 200.0f || std::fabs(v[1]) > 200.0f || std::fabs(v[2]) > 200.0f) return false;
                if (hull.points.size() >= 0xFFFFu) return false;
                const std::uint16_t ni = static_cast<std::uint16_t>(hull.points.size());
                hull.points.emplace_back(v[0] * kMetersToInches, v[2] * kMetersToInches, -v[1] * kMetersToInches);
                it = remap.emplace(pi, ni).first;
            }
            tri[static_cast<std::size_t>(e)] = it->second;
        }
        if (tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2]) continue;
        hull.tris.push_back(tri);
    }
    if (hull.points.size() < 4 || hull.tris.size() < 4) return false;
    orient_outward(hull);
    return true;
}

} // namespace

void source_angle_matrix(const float angles[3], float m[3][3]) {
    constexpr float kDeg2Rad = 3.14159265358979323846f / 180.0f;
    const float sp = std::sin(angles[0] * kDeg2Rad), cp = std::cos(angles[0] * kDeg2Rad);
    const float sy = std::sin(angles[1] * kDeg2Rad), cy = std::cos(angles[1] * kDeg2Rad);
    const float sr = std::sin(angles[2] * kDeg2Rad), cr = std::cos(angles[2] * kDeg2Rad);
    m[0][0] = cp * cy; m[1][0] = cp * sy; m[2][0] = -sp;
    m[0][1] = sr * sp * cy - cr * sy; m[1][1] = sr * sp * sy + cr * cy; m[2][1] = sr * cp;
    m[0][2] = cr * sp * cy + sr * sy; m[1][2] = cr * sp * sy - sr * cy; m[2][2] = cr * cp;
}

bool parse_phy(const std::uint8_t* d, std::size_t size, ModelCollision& out) {
    out = ModelCollision{};
    std::int32_t hsize = 0, nsolid = 0;
    if (!d || !rd(d, size, 0, hsize) || !rd(d, size, 8, nsolid)) return false;
    if (hsize < 16 || hsize > 256 || nsolid <= 0 || nsolid > 128) return false;
    std::int32_t ssize = 0;
    std::size_t o = static_cast<std::size_t>(hsize);
    if (!rd(d, size, o, ssize) || ssize <= 48 || static_cast<std::size_t>(ssize) > size - o - 4) return false;
    std::size_t surf = o + 4;
    const std::size_t surf_end = surf + static_cast<std::size_t>(ssize);
    if (size >= surf + 4 && std::memcmp(d + surf, "VPHY", 4) == 0) surf += 28; // the later format's extra header
    std::int32_t root = 0;
    if (!rd(d, surf_end, surf + 32, root) || root <= 0 || surf + static_cast<std::size_t>(root) + 28 > surf_end) return false;

    bool first = true;
    std::vector<std::size_t> stack;
    stack.push_back(surf + static_cast<std::size_t>(root));
    int visited = 0;
    while (!stack.empty() && visited < 4096) {
        const std::size_t node = stack.back();
        stack.pop_back();
        ++visited;
        std::int32_t right = 0, ledge_off = 0;
        if (!rd(d, surf_end, node, right) || !rd(d, surf_end, node + 4, ledge_off)) return false;
        if (right == 0) {
            const std::int64_t ledge = static_cast<std::int64_t>(node) + ledge_off;
            if (ledge < static_cast<std::int64_t>(surf) || ledge >= static_cast<std::int64_t>(surf_end)) continue;
            CollisionHull h;
            if (!parse_ledge(d, surf_end, static_cast<std::size_t>(ledge), h)) continue;
            for (const auto& p : h.points) grow_bounds(out, p, first);
            out.hulls.push_back(std::move(h));
            if (out.hulls.size() > 512) break;
        } else {
            const std::int64_t r = static_cast<std::int64_t>(node) + right;
            if (r <= static_cast<std::int64_t>(node) || r + 28 > static_cast<std::int64_t>(surf_end)) return false;
            stack.push_back(node + 28);
            stack.push_back(static_cast<std::size_t>(r));
        }
    }
    out.from_phy = true;
    return !out.hulls.empty();
}

bool read_mdl_hull_box(const std::uint8_t* d, std::size_t size, float mins[3], float maxs[3]) {
    std::int32_t version = 0;
    if (!d || size < 204 || std::memcmp(d, "IDST", 4) != 0 || !rd(d, size, 4, version) || version != 2531) return false;
    float b[6];
    std::memcpy(b, d + 180, sizeof(b));
    for (int k = 0; k < 3; ++k) {
        if (!std::isfinite(b[k]) || !std::isfinite(b[k + 3])) return false;
        if (b[k + 3] - b[k] < 1.0f || b[k + 3] - b[k] > 4096.0f) return false;
        mins[k] = b[k];
        maxs[k] = b[k + 3];
    }
    return true;
}

void make_box_hull(const float mn[3], const float mx[3], ModelCollision& out) {
    out = ModelCollision{};
    CollisionHull h;
    for (int i = 0; i < 8; ++i) {
        h.points.emplace_back((i & 1) ? mx[0] : mn[0], (i & 2) ? mx[1] : mn[1], (i & 4) ? mx[2] : mn[2]);
    }
    static const std::uint16_t faces[6][4] = {{0, 2, 6, 4}, {1, 5, 7, 3}, {0, 4, 5, 1}, {2, 3, 7, 6}, {0, 1, 3, 2}, {4, 6, 7, 5}};
    for (const auto& f : faces) {
        h.tris.push_back({f[0], f[1], f[2]});
        h.tris.push_back({f[0], f[2], f[3]});
    }
    orient_outward(h);
    out.hulls.push_back(std::move(h));
    std::memcpy(out.mins, mn, sizeof(out.mins));
    std::memcpy(out.maxs, mx, sizeof(out.maxs));
}

bool parse_static_prop_lump(const std::uint8_t* d, std::size_t size, int version, std::vector<StaticPropInstance>& out) {
    out.clear();
    if (!d || version < 4 || version > 7) return false;
    std::size_t o = 0;
    std::int32_t ndict = 0;
    if (!rd(d, size, o, ndict) || ndict < 0 || ndict > 8192) return false;
    o += 4;
    if (size - o < static_cast<std::size_t>(ndict) * 128u) return false;
    std::vector<std::string> names(static_cast<std::size_t>(ndict));
    for (int i = 0; i < ndict; ++i) {
        const char* s = reinterpret_cast<const char*>(d + o + 128u * static_cast<std::size_t>(i));
        names[static_cast<std::size_t>(i)] = std::string(s, strnlen(s, 128));
    }
    o += 128u * static_cast<std::size_t>(ndict);
    std::int32_t nleaf = 0, nprops = 0;
    if (!rd(d, size, o, nleaf) || nleaf < 0 || nleaf > 1 << 20) return false;
    o += 4 + 2u * static_cast<std::size_t>(nleaf);
    if (!rd(d, size, o, nprops) || nprops < 0 || nprops > 65536) return false;
    o += 4;
    if (nprops == 0) return true;
    const std::size_t stride = (size - o) / static_cast<std::size_t>(nprops);
    if (stride < 56 || stride > 128) return false;
    out.reserve(static_cast<std::size_t>(nprops));
    for (int i = 0; i < nprops; ++i) {
        const std::uint8_t* p = d + o + stride * static_cast<std::size_t>(i);
        StaticPropInstance s;
        std::memcpy(s.origin, p, 12);
        std::memcpy(s.angles, p + 12, 12);
        std::uint16_t type = 0;
        std::memcpy(&type, p + 24, 2);
        s.solid = p[30];
        if (type >= names.size()) continue;
        if (!std::isfinite(s.origin[0]) || !std::isfinite(s.origin[1]) || !std::isfinite(s.origin[2]) ||
            !std::isfinite(s.angles[0]) || !std::isfinite(s.angles[1]) || !std::isfinite(s.angles[2])) continue;
        s.model = names[type];
        out.push_back(std::move(s));
    }
    return true;
}

void append_static_prop_triangles(const std::vector<StaticPropInstance>& props, const GameFileReader& reader,
                                  JPH::TriangleList& out_tris, StaticPropStats& stats, std::size_t max_triangles) {
    stats.instances += static_cast<int>(props.size());
    std::unordered_map<std::string, std::shared_ptr<ModelCollision>> cache;
    std::vector<std::uint8_t> buf;
    for (const auto& p : props) {
        if (p.solid == 0) continue;
        ++stats.solid;
        const std::string path = normalize_game_path(p.model);
        // One model can be placed as VPHYSICS in one spot and as a box in another (lightc.mdl in sm_hub_1).
        const std::string key = path + (p.solid == 6 ? "|v" : "|b");
        auto it = cache.find(key);
        if (it == cache.end()) {
            auto mc = std::make_shared<ModelCollision>();
            bool ok = false;
            if (reader && path.size() > 4) {
                const std::string base = path.substr(0, path.size() - 4);
                if (reader(base + ".phy", buf)) ok = parse_phy(buf.data(), buf.size(), *mc);
                // Bounding-box solids without a .phy: the model's hull box. A VPHYSICS prop without a .phy (support_link,
                // cage_wall, ceilinglight in sm_hub_1) has no collision in the game either and is left out.
                if (!ok && p.solid != 6 && reader(path, buf)) {
                    float mn[3], mx[3];
                    if (read_mdl_hull_box(buf.data(), buf.size(), mn, mx)) { make_box_hull(mn, mx, *mc); ok = true; }
                }
            }
            if (!ok) mc.reset();
            else ++stats.models;
            it = cache.emplace(key, mc).first;
        }
        const ModelCollision* mc = it->second.get();
        if (!mc) { ++stats.missing; continue; }
        if (out_tris.size() >= max_triangles) { ++stats.missing; continue; }

        float m[3][3];
        source_angle_matrix(p.angles, m);
        auto world = [&](const JPH::Float3& l) {
            const float x = m[0][0] * l.x + m[0][1] * l.y + m[0][2] * l.z + p.origin[0];
            const float y = m[1][0] * l.x + m[1][1] * l.y + m[1][2] * l.z + p.origin[1];
            const float z = m[2][0] * l.x + m[2][1] * l.y + m[2][2] * l.z + p.origin[2];
            return JPH::Float3(x * kSourceToJolt, y * kSourceToJolt, z * kSourceToJolt);
        };
        const std::size_t before = out_tris.size();
        for (const auto& h : mc->hulls) {
            for (const auto& t : h.tris) {
                const JPH::Float3 a = world(h.points[t[0]]), b = world(h.points[t[1]]), c = world(h.points[t[2]]);
                const JPH::Vec3 e1 = JPH::Vec3(b) - JPH::Vec3(a), e2 = JPH::Vec3(c) - JPH::Vec3(a);
                if (e1.Cross(e2).LengthSq() < 1e-10f) continue;
                out_tris.emplace_back(a, b, c);
            }
        }
        stats.triangles += out_tris.size() - before;
        ++stats.loaded;
    }
}

} // namespace jr
