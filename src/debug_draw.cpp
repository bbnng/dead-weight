#include "debug_draw.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <d3d9.h>

#include <cmath>
#include <vector>

namespace jr {
namespace {

struct LineVertex {
    float x, y, z;
    D3DCOLOR color;
};

constexpr DWORD kLineFvf = D3DFVF_XYZ | D3DFVF_DIFFUSE;

// Compute Source camera basis vectors (forward, right, up) from pitch/yaw/roll (degrees).
void angle_vectors(const float angles[3], float fwd[3], float right[3], float up[3]) {
    constexpr float kDeg2Rad = 3.14159265358979323846f / 180.0f;
    const float sp = std::sin(angles[0] * kDeg2Rad), cp = std::cos(angles[0] * kDeg2Rad);
    const float sy = std::sin(angles[1] * kDeg2Rad), cy = std::cos(angles[1] * kDeg2Rad);
    const float sr = std::sin(angles[2] * kDeg2Rad), cr = std::cos(angles[2] * kDeg2Rad);

    fwd[0]   = cp * cy;
    fwd[1]   = cp * sy;
    fwd[2]   = -sp;

    right[0] = -sr * sp * cy + cr * sy;
    right[1] = -sr * sp * sy - cr * cy;
    right[2] = -sr * cp;

    up[0]    = cr * sp * cy + sr * sy;
    up[1]    = cr * sp * sy - sr * cy;
    up[2]    = cr * cp;
}

} // namespace

void render_debug_lines_d3d9(
    void* d3d9_device,
    int screen_w, int screen_h,
    const float cam_origin[3],
    const float cam_angles[3],
    float fov_deg,
    const std::vector<DebugLine>& lines)
{
    if (!d3d9_device || lines.empty() || screen_w <= 0 || screen_h <= 0) return;
    auto* dev = static_cast<IDirect3DDevice9*>(d3d9_device);

    float fwd[3], right[3], up[3];
    angle_vectors(cam_angles, fwd, right, up);

    // Build D3D9 left-handed view matrix (camera +X = right, +Y = up, +Z = forward).
    const float tx = -(right[0] * cam_origin[0] + right[1] * cam_origin[1] + right[2] * cam_origin[2]);
    const float ty = -(up[0]    * cam_origin[0] + up[1]    * cam_origin[1] + up[2]    * cam_origin[2]);
    const float tz = -(fwd[0]   * cam_origin[0] + fwd[1]   * cam_origin[1] + fwd[2]   * cam_origin[2]);

    D3DMATRIX view = {};
    view._11 = right[0]; view._12 = up[0]; view._13 = fwd[0]; view._14 = 0.0f;
    view._21 = right[1]; view._22 = up[1]; view._23 = fwd[1]; view._24 = 0.0f;
    view._31 = right[2]; view._32 = up[2]; view._33 = fwd[2]; view._34 = 0.0f;
    view._41 = tx;       view._42 = ty;    view._43 = tz;     view._44 = 1.0f;

    // Source horizontal FOV (default 75 deg at 4:3); convert to vertical FOV for D3D9 perspective.
    const float aspect = static_cast<float>(screen_w) / static_cast<float>(screen_h);
    const float hfov = (fov_deg > 10.0f && fov_deg < 170.0f) ? fov_deg : 75.0f;
    constexpr float kDeg2Rad = 3.14159265358979323846f / 180.0f;
    const float tan_half_h = std::tan(0.5f * hfov * kDeg2Rad);
    // Source scales FOV relative to 4:3 aspect.
    const float tan_half_v = tan_half_h / (4.0f / 3.0f);
    const float y_scale = 1.0f / tan_half_v;
    const float x_scale = y_scale / aspect;
    const float zn = 4.0f, zf = 8192.0f;

    D3DMATRIX proj = {};
    proj._11 = x_scale;
    proj._22 = y_scale;
    proj._33 = zf / (zf - zn);
    proj._34 = 1.0f;
    proj._43 = -zn * zf / (zf - zn);

    D3DMATRIX identity = {};
    identity._11 = identity._22 = identity._33 = identity._44 = 1.0f;

    std::vector<LineVertex> verts;
    verts.reserve(lines.size() * 2);
    for (const auto& l : lines) {
        verts.push_back({l.x0, l.y0, l.z0, l.color});
        verts.push_back({l.x1, l.y1, l.z1, l.color});
    }

    dev->SetVertexShader(nullptr);
    dev->SetPixelShader(nullptr);
    dev->SetTexture(0, nullptr);
    dev->SetRenderState(D3DRS_LIGHTING, FALSE);
    dev->SetRenderState(D3DRS_CULLMODE, D3DCULL_NONE);
    dev->SetRenderState(D3DRS_ZENABLE, TRUE);
    dev->SetRenderState(D3DRS_ZWRITEENABLE, FALSE);
    dev->SetRenderState(D3DRS_ALPHABLENDENABLE, TRUE);
    dev->SetRenderState(D3DRS_SRCBLEND, D3DBLEND_SRCALPHA);
    dev->SetRenderState(D3DRS_DESTBLEND, D3DBLEND_INVSRCALPHA);
    dev->SetRenderState(D3DRS_FOGENABLE, FALSE);
    dev->SetRenderState(D3DRS_SCISSORTESTENABLE, FALSE);
    dev->SetTextureStageState(0, D3DTSS_COLOROP, D3DTOP_SELECTARG1);
    dev->SetTextureStageState(0, D3DTSS_COLORARG1, D3DTA_DIFFUSE);
    dev->SetTextureStageState(0, D3DTSS_ALPHAOP, D3DTOP_SELECTARG1);
    dev->SetTextureStageState(0, D3DTSS_ALPHAARG1, D3DTA_DIFFUSE);

    dev->SetTransform(D3DTS_WORLD, &identity);
    dev->SetTransform(D3DTS_VIEW, &view);
    dev->SetTransform(D3DTS_PROJECTION, &proj);
    dev->SetFVF(kLineFvf);

    // Draw in chunks of 16384 lines so we stay safely within D3D9 primitive limits.
    constexpr std::size_t kChunkLines = 16384;
    for (std::size_t i = 0; i < lines.size(); i += kChunkLines) {
        const std::size_t count = (i + kChunkLines < lines.size()) ? kChunkLines : (lines.size() - i);
        dev->DrawPrimitiveUP(D3DPT_LINELIST, static_cast<UINT>(count), verts.data() + i * 2, sizeof(LineVertex));
    }
}

} // namespace jr
