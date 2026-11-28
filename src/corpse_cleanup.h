#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace jr {

struct CorpseCleanupConfig {
    bool enabled = true;
    bool keep_in_interiors = true;
    float vicinity_radius = 750.0f;       // inches (~19 m): bodies within this radius never disappear on exterior maps
    float cleanup_delay = 60.0f;          // seconds spent beyond vicinity_radius before cleanup begins
    float interior_leave_delay = 120.0f;  // seconds spent away from a map after leaving it before previous corpses clean up
};

inline void clamp_cleanup_config(CorpseCleanupConfig& c) {
    if (!std::isfinite(c.vicinity_radius)) c.vicinity_radius = 750.0f;
    if (!std::isfinite(c.cleanup_delay)) c.cleanup_delay = 60.0f;
    if (!std::isfinite(c.interior_leave_delay)) c.interior_leave_delay = 120.0f;
    c.vicinity_radius = std::clamp(c.vicinity_radius, 100.0f, 8000.0f);
    c.cleanup_delay = std::clamp(c.cleanup_delay, 5.0f, 3600.0f);
    c.interior_leave_delay = std::clamp(c.interior_leave_delay, 5.0f, 7200.0f);
}

inline std::string cleanup_lower(const std::string& s) {
    std::string out = s;
    for (char& ch : out) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return out;
}

// Classifies VTMB maps as exterior/open-world vs interior.
// Hubs and open-air exterior zones use the vicinity + away countdown; interior maps (buildings, clinics, hotels,
// dungeons, apartments, missions) keep bodies alive for the entire stay and only start counting down after you leave.
inline bool is_exterior_map(const std::string& map_name) {
    const std::string m = cleanup_lower(map_name);
    if (m.empty()) return false;
    if (m.find("_hub") != std::string::npos) return true;
    static const char* const kExteriorMaps[] = {
        "sm_pier_1",
        "sm_junkyard_1",
        "hw_cemetery_1",
        "sp_observatory_1",
        "sp_observatory_2",
        "sp_soc_1",
        "sp_ninesintro",
    };
    for (const char* ext : kExteriorMaps) {
        if (m == ext) return true;
    }
    return false;
}

class CorpseCleanupTracker {
public:
    struct TrackedCorpse {
        std::uint32_t handle = 0xFFFFFFFFu;
        float pos[3] = {};
        bool has_pos = false;
        double far_since = -1.0; // campaign_time_ when player left vicinity (-1 = protected / in vicinity)
        bool dragging = false;
        bool expired = false;    // expired while player was away from this map
    };

    void reset_all() {
        current_map_.clear();
        current_is_interior_ = false;
        campaign_time_ = 0.0;
        corpses_.clear();
        left_maps_.clear();
    }

    // Called when entering a level (level_init). If we previously left this same map, evaluate how long we were away.
    void on_enter_map(const std::string& map_name, const CorpseCleanupConfig& cfg) {
        current_map_ = cleanup_lower(map_name);
        current_is_interior_ = !is_exterior_map(current_map_);
        corpses_.clear();

        auto it = left_maps_.find(current_map_);
        if (it == left_maps_.end()) return;

        const double away = std::max(0.0, campaign_time_ - it->second.left_at);
        const bool away_expired = away >= static_cast<double>(cfg.interior_leave_delay);
        for (std::uint32_t h : it->second.handles) {
            if (h == 0xFFFFFFFFu) continue;
            TrackedCorpse tc;
            tc.handle = h;
            tc.expired = away_expired;
            corpses_[h] = tc;
        }
        left_maps_.erase(it);
    }

    // Called when leaving a level (level_shutdown). Snapshots active corpses on this map and timestamps the departure.
    void on_leave_map() {
        if (!current_map_.empty() && !corpses_.empty()) {
            MapLeaveRecord rec;
            rec.left_at = campaign_time_;
            rec.handles.reserve(corpses_.size());
            for (const auto& kv : corpses_) {
                if (rec.handles.size() >= 128) break;
                rec.handles.push_back(kv.first);
            }
            left_maps_[current_map_] = std::move(rec);
            if (left_maps_.size() > 32) {
                // Evict the oldest departed map record.
                auto oldest = left_maps_.begin();
                for (auto it = left_maps_.begin(); it != left_maps_.end(); ++it) {
                    if (it->second.left_at < oldest->second.left_at) oldest = it;
                }
                left_maps_.erase(oldest);
            }
        }
        corpses_.clear();
        current_map_.clear();
        current_is_interior_ = false;
    }

    void register_corpse(std::uint32_t handle, const float* pos = nullptr) {
        if (handle == 0xFFFFFFFFu) return;
        auto it = corpses_.find(handle);
        if (it == corpses_.end()) {
            if (corpses_.size() >= 256) return;
            TrackedCorpse tc;
            tc.handle = handle;
            if (pos && std::isfinite(pos[0]) && std::isfinite(pos[1]) && std::isfinite(pos[2])) {
                std::memcpy(tc.pos, pos, sizeof(tc.pos));
                tc.has_pos = true;
            }
            corpses_[handle] = tc;
        } else if (pos && std::isfinite(pos[0]) && std::isfinite(pos[1]) && std::isfinite(pos[2])) {
            std::memcpy(it->second.pos, pos, sizeof(it->second.pos));
            it->second.has_pos = true;
        }
    }

    void update_corpse_position(std::uint32_t handle, const float pos[3], bool dragging) {
        if (handle == 0xFFFFFFFFu || !pos) return;
        if (!std::isfinite(pos[0]) || !std::isfinite(pos[1]) || !std::isfinite(pos[2])) return;
        auto it = corpses_.find(handle);
        if (it == corpses_.end()) {
            register_corpse(handle, pos);
            it = corpses_.find(handle);
            if (it == corpses_.end()) return;
        }
        std::memcpy(it->second.pos, pos, sizeof(it->second.pos));
        it->second.has_pos = true;
        it->second.dragging = dragging;
        if (dragging) {
            it->second.far_since = -1.0;
            it->second.expired = false;
        }
    }

    void clear_all_dragging() {
        for (auto& kv : corpses_) kv.second.dragging = false;
    }

    void remove_corpse(std::uint32_t handle) {
        corpses_.erase(handle);
    }

    // Advances campaign clock and updates vicinity timers for all tracked corpses on the current map.
    void tick(float dt_seconds, const float* player_pos, const CorpseCleanupConfig& cfg) {
        if (std::isfinite(dt_seconds) && dt_seconds > 0.0f) {
            campaign_time_ += static_cast<double>(std::min(dt_seconds, 1.0f));
        }
        const bool have_player = player_pos &&
            std::isfinite(player_pos[0]) && std::isfinite(player_pos[1]) && std::isfinite(player_pos[2]);
        const float r2 = cfg.vicinity_radius * cfg.vicinity_radius;

        for (auto& kv : corpses_) {
            TrackedCorpse& c = kv.second;
            if (c.dragging) {
                c.far_since = -1.0;
                continue;
            }
            if (c.expired) continue;
            if (current_is_interior_ && cfg.keep_in_interiors) {
                c.far_since = -1.0;
                continue;
            }
            if (!have_player || !c.has_pos) continue;
            const float dx = c.pos[0] - player_pos[0];
            const float dy = c.pos[1] - player_pos[1];
            const float dz = c.pos[2] - player_pos[2];
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 <= r2) {
                c.far_since = -1.0;
            } else if (c.far_since < 0.0) {
                c.far_since = campaign_time_;
            }
        }
    }

    // Returns true if this corpse must NOT be vanished/faded right now.
    bool should_keep(std::uint32_t handle, const CorpseCleanupConfig& cfg) const {
        if (!cfg.enabled) return false;
        auto it = corpses_.find(handle);
        if (it == corpses_.end()) return false;
        const TrackedCorpse& c = it->second;
        if (c.dragging) return true;
        if (c.expired) return false;
        if (current_is_interior_ && cfg.keep_in_interiors) return true;
        if (c.far_since < 0.0) return true;
        return (campaign_time_ - c.far_since) < static_cast<double>(cfg.cleanup_delay);
    }

    bool is_tracked(std::uint32_t handle) const { return corpses_.count(handle) != 0; }
    bool current_is_interior() const { return current_is_interior_; }
    const std::string& current_map() const { return current_map_; }
    double campaign_time() const { return campaign_time_; }
    std::size_t tracked_count() const { return corpses_.size(); }
    std::size_t departed_map_count() const { return left_maps_.size(); }

    // Counts how many corpses on the current map currently have an active countdown ticking.
    std::size_t counting_down_count() const {
        std::size_t n = 0;
        for (const auto& kv : corpses_) {
            if (!kv.second.expired && !kv.second.dragging && kv.second.far_since >= 0.0) ++n;
        }
        return n;
    }

    // Compact ASCII serialization for BLSE save_set/save_get (survives save/load and level transitions).
    std::string serialize() const {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "v1|%.2f|", campaign_time_);
        std::string out(buf);
        bool first_map = true;
        auto append_map = [&](const std::string& m, double left_at, const std::vector<std::uint32_t>& hs) {
            if (m.empty() || hs.empty() || out.size() > 7500) return;
            if (!first_map) out.push_back(';');
            first_map = false;
            std::snprintf(buf, sizeof(buf), "%.2f:", left_at);
            out += m;
            out.push_back(':');
            out += buf;
            for (std::size_t i = 0; i < hs.size() && out.size() < 7800; ++i) {
                if (i > 0) out.push_back(',');
                std::snprintf(buf, sizeof(buf), "%u", hs[i]);
                out += buf;
            }
        };
        for (const auto& kv : left_maps_) {
            append_map(kv.first, kv.second.left_at, kv.second.handles);
        }
        // Also snapshot current map's corpses at current time (for level-transition autosaves written before shutdown).
        if (!current_map_.empty() && !corpses_.empty()) {
            std::vector<std::uint32_t> cur_hs;
            cur_hs.reserve(corpses_.size());
            for (const auto& kv : corpses_) {
                if (cur_hs.size() >= 128) break;
                cur_hs.push_back(kv.first);
            }
            append_map(current_map_, campaign_time_, cur_hs);
        }
        return out;
    }

    bool deserialize(const std::string& data) {
        if (data.size() < 4 || data.compare(0, 3, "v1|") != 0) return false;
        const std::size_t sep = data.find('|', 3);
        if (sep == std::string::npos) return false;
        const double ct = std::atof(data.substr(3, sep - 3).c_str());
        if (!std::isfinite(ct) || ct < 0.0) return false;

        left_maps_.clear();
        campaign_time_ = ct;
        std::size_t pos = sep + 1;
        while (pos < data.size()) {
            const std::size_t next = data.find(';', pos);
            const std::string entry = (next == std::string::npos) ? data.substr(pos) : data.substr(pos, next - pos);
            const std::size_t c1 = entry.find(':');
            const std::size_t c2 = (c1 != std::string::npos) ? entry.find(':', c1 + 1) : std::string::npos;
            if (c1 != std::string::npos && c2 != std::string::npos) {
                const std::string m = cleanup_lower(entry.substr(0, c1));
                const double la = std::atof(entry.substr(c1 + 1, c2 - c1 - 1).c_str());
                if (!m.empty() && std::isfinite(la) && la >= 0.0) {
                    MapLeaveRecord rec;
                    rec.left_at = la;
                    std::size_t hp = c2 + 1;
                    while (hp < entry.size() && rec.handles.size() < 128) {
                        const std::size_t cm = entry.find(',', hp);
                        const std::string hs = (cm == std::string::npos) ? entry.substr(hp) : entry.substr(hp, cm - hp);
                        if (!hs.empty()) {
                            const std::uint32_t h = static_cast<std::uint32_t>(std::strtoul(hs.c_str(), nullptr, 10));
                            if (h != 0xFFFFFFFFu) rec.handles.push_back(h);
                        }
                        if (cm == std::string::npos) break;
                        hp = cm + 1;
                    }
                    if (!rec.handles.empty()) left_maps_[m] = std::move(rec);
                }
            }
            if (next == std::string::npos) break;
            pos = next + 1;
        }
        return true;
    }

private:
    struct MapLeaveRecord {
        double left_at = 0.0;
        std::vector<std::uint32_t> handles;
    };

    std::string current_map_;
    bool current_is_interior_ = false;
    double campaign_time_ = 0.0;
    std::unordered_map<std::uint32_t, TrackedCorpse> corpses_;
    std::unordered_map<std::string, MapLeaveRecord> left_maps_;
};

} // namespace jr
