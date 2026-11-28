#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace jr {

// Reads a game file ("models/x/y.phy") into `out`. False if it does not exist.
using GameFileReader = std::function<bool(const std::string& path, std::vector<std::uint8_t>& out)>;

// The game's files straight from disk, the way the game finds them: loose files in the game folders first (the -game
// folder, Unofficial_Patch, Vampire), then the packs Vampire\pack*.vpk (VTMB's own pack format: the directory at the end of
// the file, the last 9 bytes are the entry count, the directory offset and a 0). Used by the offline tests and as the
// fallback when BLSE's read_file is unavailable. The pack directory is read on the first miss and kept until clear().
class DiskGameFiles {
public:
    // base_dir: the folder holding Vampire.exe. game_dirs: folder names below it, searched in order.
    DiskGameFiles(std::string base_dir, std::vector<std::string> game_dirs);

    bool read(const std::string& path, std::vector<std::uint8_t>& out);
    void clear(); // forget the pack directory (frees its memory)
    std::size_t pack_entries() const { return index_.size(); }

    // The folder of the running executable and the game folders it uses (-game <dir>, Unofficial_Patch, Vampire).
    static bool running_game(std::string& base_dir, std::vector<std::string>& game_dirs);

private:
    struct PackEntry {
        std::uint16_t pack = 0;
        std::uint32_t offset = 0;
        std::uint32_t size = 0;
    };
    void load_index();

    std::string base_;
    std::vector<std::string> dirs_;
    std::vector<std::string> packs_;
    std::unordered_map<std::string, PackEntry> index_;
    bool index_loaded_ = false;
};

// "Models\\A/B.MDL" -> "models/a/b.mdl"
std::string normalize_game_path(const std::string& path);

} // namespace jr
