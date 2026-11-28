#pragma once

#include <cctype>
#include <cstring>
#include <string>
#include <vector>

namespace jr {

// "a.wav, b.wav ,c.wav" -> {"a.wav", "b.wav", "c.wav"}. Paths are below sound/ (a leading "sound/" is removed, backslashes
// become slashes); empty entries and entries longer than 200 characters or with ".." are dropped. At most 8 files.
inline void parse_sound_list(const char* text, std::vector<std::string>& out) {
    out.clear();
    if (!text) return;
    std::string cur;
    auto flush = [&]() {
        std::size_t a = 0, b = cur.size();
        while (a < b && std::isspace(static_cast<unsigned char>(cur[a]))) ++a;
        while (b > a && std::isspace(static_cast<unsigned char>(cur[b - 1]))) --b;
        std::string s = cur.substr(a, b - a);
        cur.clear();
        for (char& ch : s) if (ch == '\\') ch = '/';
        if (s.size() > 6 && _strnicmp(s.c_str(), "sound/", 6) == 0) s.erase(0, 6);
        if (s.empty() || s.size() > 200 || s.find("..") != std::string::npos || out.size() >= 8) return;
        out.push_back(s);
    };
    for (const char* p = text; *p; ++p) {
        if (*p == ',' || *p == ';') flush(); else cur.push_back(*p);
    }
    flush();
}

// Weapon classname -> how a shot pushes a corpse: 0 bullet, 1 shotgun, 2 nothing (flames, throwing).
inline int classify_corpse_weapon(const char* weapon) {
    auto has = [&](const char* needle) {
        if (!weapon) return false;
        const std::size_t n = std::strlen(needle);
        for (const char* p = weapon; *p; ++p) if (_strnicmp(p, needle, n) == 0) return true;
        return false;
    };
    if (has("flamethrower") || has("molotov") || has("grenade")) return 2;
    if (has("ithaca") || has("spas") || has("jaime") || has("shotgun")) return 1;
    return 0;
}

} // namespace jr
