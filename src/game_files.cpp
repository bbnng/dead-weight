#include "game_files.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>

namespace jr {

std::string normalize_game_path(const std::string& path) {
    std::string s = path;
    for (char& c : s) {
        if (c == '\\') c = '/';
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    while (!s.empty() && s.front() == '/') s.erase(s.begin());
    return s;
}

DiskGameFiles::DiskGameFiles(std::string base_dir, std::vector<std::string> game_dirs)
    : base_(std::move(base_dir)), dirs_(std::move(game_dirs)) {}

void DiskGameFiles::clear() {
    index_.clear();
    packs_.clear();
    index_loaded_ = false;
}

namespace {
bool read_whole(const std::string& file, std::uint32_t offset, std::uint32_t size, std::vector<std::uint8_t>& out) {
    std::FILE* f = nullptr;
    if (fopen_s(&f, file.c_str(), "rb") != 0 || !f) return false;
    bool ok = true;
    if (size == 0xFFFFFFFFu) { // the whole file
        if (std::fseek(f, 0, SEEK_END) != 0) ok = false;
        const long n = ok ? std::ftell(f) : -1;
        if (n < 0 || n > 64L * 1024L * 1024L) ok = false;
        if (ok) { size = static_cast<std::uint32_t>(n); offset = 0; }
    }
    if (ok && std::fseek(f, static_cast<long>(offset), SEEK_SET) != 0) ok = false;
    if (ok) {
        out.resize(size);
        ok = size == 0 || std::fread(out.data(), 1, size, f) == size;
    }
    std::fclose(f);
    if (!ok) out.clear();
    return ok;
}
} // namespace

void DiskGameFiles::load_index() {
    index_loaded_ = true;
    // pack000..pack199 in Vampire\: later packs win (pack1xx are the patches).
    const std::string dir = base_ + "\\Vampire\\";
    for (int i = 0; i < 200; ++i) {
        char name[32];
        std::snprintf(name, sizeof(name), "pack%03d.vpk", i);
        const std::string file = dir + name;
        std::FILE* f = nullptr;
        if (fopen_s(&f, file.c_str(), "rb") != 0 || !f) continue;
        std::uint8_t tail[9] = {};
        bool ok = std::fseek(f, -9, SEEK_END) == 0 && std::fread(tail, 1, 9, f) == 9;
        const long end = ok ? std::ftell(f) : 0;
        std::uint32_t count = 0, dir_off = 0;
        std::memcpy(&count, tail, 4);
        std::memcpy(&dir_off, tail + 4, 4);
        std::vector<std::uint8_t> d;
        if (ok && count > 0 && count < 200000 && static_cast<long>(dir_off) < end - 9) {
            d.resize(static_cast<std::size_t>(end - 9 - static_cast<long>(dir_off)));
            ok = std::fseek(f, static_cast<long>(dir_off), SEEK_SET) == 0 && std::fread(d.data(), 1, d.size(), f) == d.size();
        } else {
            ok = false;
        }
        std::fclose(f);
        if (!ok) continue;
        const std::uint16_t pack_id = static_cast<std::uint16_t>(packs_.size());
        packs_.push_back(file);
        std::size_t o = 0;
        for (std::uint32_t k = 0; k < count; ++k) {
            if (o + 4 > d.size()) break;
            std::uint32_t n = 0;
            std::memcpy(&n, d.data() + o, 4);
            o += 4;
            if (n == 0 || n > 512 || o + n + 8 > d.size()) break;
            std::string entry_name(reinterpret_cast<const char*>(d.data() + o), n);
            o += n;
            PackEntry e;
            e.pack = pack_id;
            std::memcpy(&e.offset, d.data() + o, 4);
            std::memcpy(&e.size, d.data() + o + 4, 4);
            o += 8;
            while (!entry_name.empty() && entry_name.back() == '\0') entry_name.pop_back();
            index_[normalize_game_path(entry_name)] = e;
        }
    }
}

bool DiskGameFiles::read(const std::string& path, std::vector<std::uint8_t>& out) {
    out.clear();
    const std::string p = normalize_game_path(path);
    if (p.empty() || p.find("..") != std::string::npos) return false;
    std::string win = p;
    std::replace(win.begin(), win.end(), '/', '\\');
    for (const auto& d : dirs_) {
        const std::string file = base_ + "\\" + d + "\\" + win;
        const DWORD attr = GetFileAttributesA(file.c_str());
        if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) == 0) {
            if (read_whole(file, 0, 0xFFFFFFFFu, out)) return true;
        }
    }
    if (!index_loaded_) load_index();
    auto it = index_.find(p);
    if (it == index_.end() || it->second.pack >= packs_.size() || it->second.size > 64u * 1024u * 1024u) return false;
    return read_whole(packs_[it->second.pack], it->second.offset, it->second.size, out);
}

bool DiskGameFiles::running_game(std::string& base_dir, std::vector<std::string>& game_dirs) {
    game_dirs.clear();
    char exe_path[MAX_PATH] = {};
    if (GetModuleFileNameA(nullptr, exe_path, MAX_PATH) == 0) return false;
    base_dir = exe_path;
    const std::size_t slash = base_dir.find_last_of("\\/");
    if (slash != std::string::npos) base_dir.resize(slash);
    if (const char* cmd = GetCommandLineA()) {
        const char* p = cmd;
        while ((p = std::strstr(p, "-game")) != nullptr) {
            p += 5;
            while (*p == ' ' || *p == '\t') ++p;
            std::string g;
            if (*p == '"') {
                ++p;
                while (*p && *p != '"') g.push_back(*p++);
            } else {
                while (*p && *p != ' ' && *p != '\t') g.push_back(*p++);
            }
            if (!g.empty()) game_dirs.push_back(g);
        }
    }
    game_dirs.push_back("Unofficial_Patch");
    game_dirs.push_back("Vampire");
    return true;
}

} // namespace jr
