#pragma once

#include "physics_world.h"
#include <vector>

namespace jr {

// Draws 3D world-space debug lines onto the game's IDirect3DDevice9* inside a BLSE draw callback.
// `cam_origin` and `cam_angles` (pitch, yaw, roll in degrees) come from host->camera_view;
// `fov_deg` comes from host->camera_get (<= 0 defaults to 75).
void render_debug_lines_d3d9(
    void* d3d9_device,
    int screen_w, int screen_h,
    const float cam_origin[3],
    const float cam_angles[3],
    float fov_deg,
    const std::vector<DebugLine>& lines);

} // namespace jr
