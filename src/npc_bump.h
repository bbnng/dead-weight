#pragma once

// v0.7.0: running into NPCs. Pure logic (no game, no Jolt), shared by the plugin's world part and the offline tests.
//
// The player's world process (or the single process) checks every frame whether the player, sprinting, runs into a living
// NPC. A hit is judged like two bodies meeting: the speed at which they close along the line between their middles, and
// how straight on the player comes (the angle between the player's run and that line). Straight on and fast: the NPC
// staggers back (the game's own ACT_KNOCKBACK_NORMAL_HIGH_* stumble); straight on and slower: a small stumble
// (ACT_KNOCKBACK_SMALL_HIGH_*); glancing: a shoulder check that only twists the upper body (the on-screen reaction). Every
// reaction also gets an on-screen body reaction (live_anim.h), giving way from the contact point.

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <string>
#include <unordered_map>

namespace jr {

struct NpcBumpConfig {
    bool enabled = true;
    bool require_sprint = true;      // only while sprinting (Sprint mod, Celerity, or clearly faster than a normal run)
    float min_speed = 150.0f;        // in/s: the player is at least jogging
    float min_closing_speed = 110.0f;// in/s towards the NPC
    float contact_distance = 44.0f;  // in, between the two middles on the ground (two 32 in hulls touch at 32..45.25 in)
    float sprint_factor = 1.2f;      // without the Sprint mod / Celerity: this many times the player's learned run speed
    float fallback_sprint_speed = 300.0f; // in/s, until the run speed is learned
    float glancing = 0.55f;          // cos of the angle: a straighter hit is a stumble, a flatter one a shoulder check
    float heavy_speed = 330.0f;      // in/s closing: a heavy stagger instead of a small stumble
    float cooldown = 3.0f;           // seconds before the same NPC can be bumped again
    float global_cooldown = 0.25f;   // seconds between any two bumps
    float flinch_impulse = 34.0f;    // how hard the body gives way on screen (34 = natural)
    float player_slowdown = 0.30f;   // 0..1: share of the player's speed towards the NPC lost in a straight hit
    int knockdowns = 0;              // 0 never; 1 with Potence (or Celerity) of knockdown_level and up; 2 every heavy hit
    int knockdown_level = 3;
    float knockdown_speed = 380.0f;  // in/s closing speed for a knockdown
    bool bump_combat = false;        // also NPCs that fight, hunt or retreat
    // v0.8.2: a small stumble straight back plays the game's back-and-to-the-side stumble on the side the body is pushed to
    // (1.13 s) instead of its straight-back one (0.50 s, a 20 in jerk in two frames: see stumble_direction).
    bool side_back_stumbles = true;
    bool sound = true;
    float sound_volume = 0.55f;
    std::string exclude = "npc_VRat,npc_VCamera,npc_VTzimisce,npc_VWerewolf,npc_VWerwolf,npc_VManBat,npc_VHengeyokai,"
                          "npc_VGargoyle,npc_VMingXiao,npc_VSheriffMan,npc_VDog,npc_VScurrying,npc_VAnimal,"
                          "npc_VNewscaster,npc_VProneDialog,npc_VTaxiDriver,npc_VVampireBoss,npc_VSabbatLeader,"
                          "npc_VAndreiBlood,npc_VChangBros,npc_VVampire";
};

inline void clamp_bump_config(NpcBumpConfig& c) {
    const NpcBumpConfig d;
    auto cl = [](float v, float lo, float hi, float fb) { return std::isfinite(v) ? (v < lo ? lo : (v > hi ? hi : v)) : fb; };
    c.min_speed = cl(c.min_speed, 0.0f, 2000.0f, d.min_speed);
    c.min_closing_speed = cl(c.min_closing_speed, 10.0f, 2000.0f, d.min_closing_speed);
    c.contact_distance = cl(c.contact_distance, 16.0f, 80.0f, d.contact_distance);
    c.sprint_factor = cl(c.sprint_factor, 1.0f, 3.0f, d.sprint_factor);
    c.fallback_sprint_speed = cl(c.fallback_sprint_speed, 50.0f, 3000.0f, d.fallback_sprint_speed);
    c.glancing = cl(c.glancing, 0.0f, 0.99f, d.glancing);
    c.heavy_speed = cl(c.heavy_speed, c.min_closing_speed, 4000.0f, c.min_closing_speed > d.heavy_speed ? c.min_closing_speed : d.heavy_speed);
    c.cooldown = cl(c.cooldown, 0.2f, 60.0f, d.cooldown);
    c.global_cooldown = cl(c.global_cooldown, 0.0f, 10.0f, d.global_cooldown);
    c.flinch_impulse = cl(c.flinch_impulse, 0.0f, 150.0f, d.flinch_impulse);
    c.player_slowdown = cl(c.player_slowdown, 0.0f, 0.9f, d.player_slowdown);
    c.knockdowns = c.knockdowns < 0 ? 0 : (c.knockdowns > 2 ? 2 : c.knockdowns);
    c.knockdown_level = c.knockdown_level < 1 ? 1 : (c.knockdown_level > 10 ? 10 : c.knockdown_level);
    c.knockdown_speed = cl(c.knockdown_speed, c.min_closing_speed, 4000.0f, d.knockdown_speed);
    c.sound_volume = cl(c.sound_volume, 0.0f, 1.0f, d.sound_volume);
}

// BLSE_NPC_STATE_*: who may be bumped. Never the dead, those in a conversation or a scripted scene, playing dead or
// prone, cowering; fighters only when asked for.
inline bool npc_state_bumpable(int state, bool bump_combat) {
    switch (state) {
    case 1:  // idle
    case 3:  // alert
    case 8:  // fleeing (a panicking bystander running into the player stumbles too)
    case 13: // oblivious
    case 14: // criminal suspicion
        return true;
    case 2:  // combat
    case 9:  // retreating
    case 11: // hunting
        return bump_combat;
    default: // 0 none, 4 script, 5 play dead, 6 prone, 7 dead, 10 cowering, 12 dialog, -1 not an NPC
        return false;
    }
}

// Comma-separated classname prefixes, case ignored ("npc_VRat,npc_VCamera").
inline bool bump_class_excluded(const char* cls, const std::string& list) {
    if (!cls || !*cls) return true;
    std::size_t i = 0;
    while (i < list.size()) {
        while (i < list.size() && (list[i] == ',' || list[i] == ' ' || list[i] == ';' || list[i] == '\t')) ++i;
        std::size_t j = i;
        while (j < list.size() && list[j] != ',' && list[j] != ';') ++j;
        std::size_t e = j;
        while (e > i && (list[e - 1] == ' ' || list[e - 1] == '\t')) --e;
        if (e > i) {
            const std::size_t n = e - i;
            if (std::strlen(cls) >= n) {
                bool same = true;
                for (std::size_t k = 0; k < n && same; ++k) {
                    same = std::tolower(static_cast<unsigned char>(cls[k])) == std::tolower(static_cast<unsigned char>(list[i + k]));
                }
                if (same) return true;
            }
        }
        i = j + 1;
    }
    return false;
}

// What the NPC is doing that a stumble must not interrupt: sitting, leaning, lying, already staggering or getting up.
// Matches at token starts (string start, separator, or CamelCase) so "sit"/"lean"/"dead" do not false-match "transition"/"clean"/"undead".
inline bool npc_pose_blocks_bump(const char* sequence, const char* activity) {
    static const char* const kWords[] = {"sit", "lean", "sleep", "lying", "lie_", "prone", "kneel", "crouch", "chair",
                                         "couch", "bench", "knockback", "getup", "flinch", "stagger", "feed", "dead", "cower"};
    for (const char* text : {sequence, activity}) {
        if (!text || !*text) continue;
        for (const char* p = text; *p; ++p) {
            if (p != text) {
                const unsigned char prev = static_cast<unsigned char>(p[-1]);
                const unsigned char cur = static_cast<unsigned char>(p[0]);
                const bool sep = !std::isalnum(prev);
                const bool camel = std::islower(prev) && std::isupper(cur);
                if (!sep && !camel) continue;
            }
            for (const char* w : kWords) {
                const std::size_t n = std::strlen(w);
                bool same = true;
                for (std::size_t k = 0; k < n && same; ++k) {
                    same = p[k] && std::tolower(static_cast<unsigned char>(p[k])) == w[k];
                }
                if (same) return true;
            }
        }
    }
    return false;
}

enum class BumpReaction : std::uint8_t { None = 0, Brush = 1, Stumble = 2, Stagger = 3, Knockdown = 4 };

// The game's knockback directions, as BLSE's push_entity names them: the way the NPC is pushed, seen from the NPC.
enum class BumpDir : std::uint8_t { Forward = 0, Back = 1, Left = 2, Right = 3 };

struct BumpInput {
    float player_pos[3] = {};
    float player_vel[3] = {};
    float npc_pos[3] = {};
    float npc_vel[3] = {};
    float npc_yaw = 0.0f;   // degrees
    int potence = 0;        // the player's active Potence
    int celerity = 0;       // the player's active Celerity
};

struct BumpDecision {
    BumpReaction reaction = BumpReaction::None;
    BumpDir dir = BumpDir::Back;
    float push[3] = {};     // unit, horizontal: the way the NPC is pushed
    float hit_pos[3] = {};  // where the player's shoulder meets the NPC (Source units)
    float closing = 0.0f;   // in/s
    float head_on = 0.0f;   // cos of the angle between the player's run and the line to the NPC
    float impulse = 0.0f;   // N*s for the screen's flinch
    float player_brake[3] = {}; // velocity to add to the player (in/s)
};

inline BumpDir bump_direction(float npc_yaw_deg, float px, float py) {
    const float yaw = npc_yaw_deg * 3.14159265f / 180.0f;
    const float forward = px * std::cos(yaw) + py * std::sin(yaw);
    const float left = -px * std::sin(yaw) + py * std::cos(yaw);
    if (std::fabs(forward) >= std::fabs(left)) return forward >= 0.0f ? BumpDir::Forward : BumpDir::Back;
    return left >= 0.0f ? BumpDir::Left : BumpDir::Right;
}

// v0.8.2: which of the game's standing stumbles (BumpDir, seen from the NPC) shows this push best. Measured in the game's
// models (models/character/shared/{male,female}/meleeshared_onehand.mdl, 30 fps, every one with STUDIO_SNAP):
//   knockback_small_high_back  (ACT_KNOCKBACK_SMALL_HIGH_BACK)    16 frames, 0.50 s: root -20 in by frame 2, -39 by frame 10,
//                                                                 then 6 in FORWARD again until it ends
//   knockback_small_high_left / _right                            35 frames, 1.13 s: root back and 24 deg to that side,
//                                                                 -25 in by frame 6, settles at -20 in
//   knockback_small_high_forward                                  55-65 frames, 1.8-2.1 s
// A run-in from the front, also one into a shoulder (the push then turns less than 45 degrees from straight back), always
// got the short straight-back clip: over in half a second, with a hard start and a reversing end. A small stumble back now
// plays the side clip of the side the push leans to (or, straight on, away from the struck shoulder: the contact
// normal pushes the body's middle that way); heavy staggers and other directions keep the game's own choice.
inline BumpDir stumble_direction(const BumpDecision& d, float npc_yaw_deg, const float npc_pos[3], bool heavy, bool side_back,
                                 bool tie_left = false) {
    if (heavy || !side_back || d.dir != BumpDir::Back) return d.dir;
    const float yaw = npc_yaw_deg * 3.14159265f / 180.0f;
    const float lx = -std::sin(yaw), ly = std::cos(yaw); // the NPC's left
    const float lateral = d.push[0] * lx + d.push[1] * ly;
    if (std::fabs(lateral) > 0.03f) return lateral > 0.0f ? BumpDir::Left : BumpDir::Right;
    // Straight on: the struck shoulder goes back, the body's middle the other way.
    const float side = (d.hit_pos[0] - npc_pos[0]) * lx + (d.hit_pos[1] - npc_pos[1]) * ly;
    if (std::fabs(side) > 0.25f) return side < 0.0f ? BumpDir::Left : BumpDir::Right;
    return tie_left ? BumpDir::Left : BumpDir::Right;
}

// The physics of one possible contact. Gates on distance (including 32x32 AABB diagonal contact), height, closing speed;
// picks the reaction and the push.
inline BumpDecision decide_bump(const NpcBumpConfig& c, const BumpInput& in) {
    BumpDecision d;
    const float dx = in.npc_pos[0] - in.player_pos[0], dy = in.npc_pos[1] - in.player_pos[1];
    const float dz = in.npc_pos[2] - in.player_pos[2];
    const float dist = std::sqrt(dx * dx + dy * dy);
    if (!std::isfinite(dist) || dist < 1.0f || std::fabs(dz) > 44.0f) return d;
    // Two [-16..+16] human hulls touch at 32 in along X/Y and up to 45.25 in on a 45-degree diagonal.
    const float gx = std::fabs(dx) > 32.0f ? (std::fabs(dx) - 32.0f) : 0.0f;
    const float gy = std::fabs(dy) > 32.0f ? (std::fabs(dy) - 32.0f) : 0.0f;
    const float aabb_gap = std::sqrt(gx * gx + gy * gy);
    const float diag_cap = c.contact_distance > 52.0f ? c.contact_distance : 52.0f;
    const bool in_range = (dist <= c.contact_distance) || (c.contact_distance >= 32.0f && aabb_gap <= 6.0f && dist <= diag_cap);
    if (!in_range) return d;
    const float nx = dx / dist, ny = dy / dist;
    const float vx = in.player_vel[0], vy = in.player_vel[1];
    const float speed = std::sqrt(vx * vx + vy * vy);
    if (!std::isfinite(speed) || speed < 1.0f) return d;
    const float rvx = vx - in.npc_vel[0], rvy = vy - in.npc_vel[1];
    d.closing = rvx * nx + rvy * ny;
    d.head_on = (vx * nx + vy * ny) / speed;
    if (!std::isfinite(d.closing) || d.closing < c.min_closing_speed || d.head_on <= 0.1f) {
        d.closing = 0.0f;
        return d;
    }
    // Mostly along the line between the two (like two round bodies meeting), dragged a little along the player's run.
    const float tx = vx / speed - nx * d.head_on, ty = vy / speed - ny * d.head_on;
    float px = nx + 0.35f * tx, py = ny + 0.35f * ty;
    const float pl = std::sqrt(px * px + py * py);
    px /= pl; py /= pl;
    d.push[0] = px; d.push[1] = py; d.push[2] = 0.0f;
    d.dir = bump_direction(in.npc_yaw, px, py);
    // The player's leading shoulder meets the NPC's near side, at chest height.
    const float side = (tx * -ny + ty * nx) >= 0.0f ? -1.0f : 1.0f; // which side of the NPC the player's run passes
    d.hit_pos[0] = in.npc_pos[0] - nx * 9.0f + (-ny) * side * 5.0f * (1.0f - d.head_on);
    d.hit_pos[1] = in.npc_pos[1] - ny * 9.0f + (nx) * side * 5.0f * (1.0f - d.head_on);
    d.hit_pos[2] = in.npc_pos[2] + 50.0f;

    const float strength = d.closing / c.heavy_speed;
    if (d.head_on < c.glancing) {
        d.reaction = BumpReaction::Brush;
    } else if (d.closing >= c.heavy_speed) {
        d.reaction = BumpReaction::Stagger;
    } else {
        d.reaction = BumpReaction::Stumble;
    }
    const bool strong = c.knockdowns == 2 ||
                        (c.knockdowns == 1 && (in.potence >= c.knockdown_level || in.celerity >= c.knockdown_level));
    if (strong && d.reaction != BumpReaction::Brush && d.closing >= c.knockdown_speed) d.reaction = BumpReaction::Knockdown;

    const float scale = (strength < 0.5f ? 0.5f : (strength > 1.5f ? 1.5f : strength));
    d.impulse = c.flinch_impulse * scale * (d.reaction == BumpReaction::Brush ? 0.7f : 1.0f);
    // The runner loses some of the speed going into the NPC (more the straighter the hit).
    const float brake = c.player_slowdown * d.head_on * (vx * nx + vy * ny);
    d.player_brake[0] = -nx * brake;
    d.player_brake[1] = -ny * brake;
    d.player_brake[2] = 0.0f;
    return d;
}

// Is the player sprinting? The Sprint mod raises sv_runscale while it sprints (it puts it back afterwards), Celerity makes
// the player faster; without either, a speed clearly above the player's own learned run speed counts.
class SprintDetector {
public:
    // dt seconds; speed: the player's horizontal speed (in/s); grounded: not jumping or falling; runscale: sv_runscale.
    bool update(float dt, float speed, bool grounded, float runscale, int celerity, const NpcBumpConfig& c) {
        if (!std::isfinite(dt) || dt < 0.0f) dt = 0.0f;
        if (!std::isfinite(speed)) speed = 0.0f;
        sprint_mod_ = std::isfinite(runscale) && runscale > 1.05f;
        // Learn the normal run: a speed held steadily on the ground for 0.4 s without any speed-up.
        if (grounded && !sprint_mod_ && celerity <= 0 && speed > 80.0f && speed < 600.0f) {
            if (std::fabs(speed - last_speed_) < 0.08f * speed) steady_ += dt; else steady_ = 0.0f;
            if (steady_ >= 0.4f && speed > run_speed_) run_speed_ = speed;
        } else {
            steady_ = 0.0f;
        }
        // (Never forgotten: a launch, a fall or a ride is not steady on the ground, so it is not learned in the first place.)
        last_speed_ = speed;
        const float fast = run_speed_ > 0.0f ? run_speed_ * c.sprint_factor : c.fallback_sprint_speed;
        sprinting_ = sprint_mod_ || celerity > 0 || speed >= fast;
        return sprinting_;
    }
    bool sprinting() const { return sprinting_; }
    bool sprint_mod() const { return sprint_mod_; }
    float run_speed() const { return run_speed_ > 0.0f ? run_speed_ : 0.0f; }
    void reset() { *this = SprintDetector{}; }

private:
    float run_speed_ = 0.0f;
    float last_speed_ = 0.0f;
    float steady_ = 0.0f;
    bool sprint_mod_ = false;
    bool sprinting_ = false;
};

// Short memory of the player's pre-collision approach velocity.
// BLSE_MSG_GAME_FRAME runs AFTER CGameMovement::TryPlayerMove, which clips player->m_vecAbsVelocity to zero along the
// NPC's solid hull plane on the exact contact tick. Keeping ~0.18 s of grounded samples lets us recover the true closing
// velocity on the impact tick without ever firing when the player merely stands near an NPC.
class PlayerApproachMemory {
public:
    static constexpr double kWindowSec = 0.18;
    static constexpr int kCapacity = 16;

    void reset() { count_ = 0; head_ = 0; last_time_ = -1e9; }

    void record(double now, const float pos[3], const float vel[3], bool grounded, bool sprinting) {
        if (!std::isfinite(now)) return;
        if (now < last_time_) reset();
        if (count_ > 0) {
            const Sample& prev = ring_[(head_ + kCapacity - 1) % kCapacity];
            const float dx = pos[0] - prev.pos[0], dy = pos[1] - prev.pos[1], dz = pos[2] - prev.pos[2];
            if (dx * dx + dy * dy + dz * dz > 200.0f * 200.0f) reset(); // teleported
        }
        Sample& s = ring_[head_];
        s.time = now;
        s.pos[0] = pos[0]; s.pos[1] = pos[1]; s.pos[2] = pos[2];
        s.vel[0] = vel[0]; s.vel[1] = vel[1]; s.vel[2] = vel[2];
        s.speed = std::sqrt(vel[0] * vel[0] + vel[1] * vel[1]);
        s.grounded = grounded;
        s.sprinting = sprinting;
        head_ = (head_ + 1) % kCapacity;
        if (count_ < kCapacity) ++count_;
        last_time_ = now;
    }

    bool has_recent_sprint(double now, const NpcBumpConfig& c) const {
        for (int i = 0; i < count_; ++i) {
            const Sample& s = ring_[(head_ + kCapacity - 1 - i) % kCapacity];
            if (now - s.time > kWindowSec) break;
            if (!s.grounded || s.speed < c.min_speed) continue;
            if (!c.require_sprint || s.sprinting) return true;
        }
        return false;
    }

    // Returns the strongest valid approach velocity toward `npc_pos` from now or the last kWindowSec.
    bool best_approach(double now, const float cur_pos[3], const float cur_vel[3], bool cur_grounded, bool cur_sprinting,
                       const float npc_pos[3], const float npc_vel[3], const NpcBumpConfig& c,
                       float out_vel[3], bool& out_sprinting) const {
        out_vel[0] = cur_vel[0]; out_vel[1] = cur_vel[1]; out_vel[2] = cur_vel[2];
        out_sprinting = cur_sprinting;
        const float cur_dx = npc_pos[0] - cur_pos[0], cur_dy = npc_pos[1] - cur_pos[1];
        const float cur_dist = std::sqrt(cur_dx * cur_dx + cur_dy * cur_dy);
        if (!std::isfinite(cur_dist) || cur_dist < 1.0f) return false;

        auto closing_of = [&](const float p[3], const float v[3]) -> float {
            const float dx = npc_pos[0] - p[0], dy = npc_pos[1] - p[1];
            const float d = std::sqrt(dx * dx + dy * dy);
            if (!std::isfinite(d) || d < 1.0f) return -1e9f;
            return ((v[0] - npc_vel[0]) * dx + (v[1] - npc_vel[1]) * dy) / d;
        };

        float best_closing = -1e9f;
        bool found = false;
        const float cur_speed = std::sqrt(cur_vel[0] * cur_vel[0] + cur_vel[1] * cur_vel[1]);
        if (cur_grounded && cur_speed >= c.min_speed && (!c.require_sprint || cur_sprinting)) {
            best_closing = closing_of(cur_pos, cur_vel);
            found = true;
        }

        for (int i = 0; i < count_; ++i) {
            const Sample& s = ring_[(head_ + kCapacity - 1 - i) % kCapacity];
            if (now - s.time > kWindowSec) break;
            if (!s.grounded || s.speed < c.min_speed) continue;
            if (c.require_sprint && !s.sprinting) continue;
            // Must have actually approached (or stayed at contact) rather than backing away.
            const float sdx = npc_pos[0] - s.pos[0], sdy = npc_pos[1] - s.pos[1];
            const float sdist = std::sqrt(sdx * sdx + sdy * sdy);
            if (!std::isfinite(sdist) || sdist < cur_dist - 2.0f) continue;
            const float cl = closing_of(s.pos, s.vel);
            if (cl > best_closing) {
                best_closing = cl;
                out_vel[0] = s.vel[0]; out_vel[1] = s.vel[1]; out_vel[2] = s.vel[2];
                out_sprinting = s.sprinting;
                found = true;
            }
        }
        return found;
    }

private:
    struct Sample {
        double time = 0.0;
        float pos[3] = {};
        float vel[3] = {};
        float speed = 0.0f;
        bool grounded = false;
        bool sprinting = false;
    };
    Sample ring_[kCapacity] = {};
    int head_ = 0;
    int count_ = 0;
    double last_time_ = -1e9;
};

// Per-NPC and global cooldowns (game seconds).
class BumpCooldowns {
public:
    bool ready(std::uint32_t handle, double now, const NpcBumpConfig& c) const {
        if (now - last_any_ < static_cast<double>(c.global_cooldown)) return false;
        auto it = last_.find(handle);
        return it == last_.end() || now - it->second >= static_cast<double>(c.cooldown);
    }
    void mark(std::uint32_t handle, double now) {
        last_[handle] = now;
        last_any_ = now;
        if (last_.size() > 256) prune(now, 120.0);
    }
    void prune(double now, double age) {
        for (auto it = last_.begin(); it != last_.end();) it = (now - it->second > age) ? last_.erase(it) : std::next(it);
    }
    void clear() { last_.clear(); last_any_ = -1e9; }
    std::size_t size() const { return last_.size(); }

private:
    std::unordered_map<std::uint32_t, double> last_;
    double last_any_ = -1e9;
};

} // namespace jr
