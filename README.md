# Dead Weight

A Bloodlines Script Extender (BLSE) physics and ragdoll engine for *Vampire: The Masquerade - Bloodlines*, powered by **Jolt Physics 5.7**.

Vanilla Bloodlines relies on early 2004 physics ragdolls and pre-baked death clips, snaps NPCs through rigid flinches and stumbles, and deletes corpses behind your back after 10 seconds. Dead Weight embeds Jolt Physics directly into the game to drive full anatomical ragdolls, active death collapses, airborne knockback reactions, physics-driven hit reactions on living NPCs, corpse dragging and shooting, smart corpse persistence, and sprint-bumping — all against real map geometry, displacements, static props, and moving doors without modifying any game assets.

## Features

- **Anatomical Jolt Physics ragdolls:** Full articulated skeletons built from each character model's own rest pose and hitboxes, with natural hinge limits for elbows and knees, wrist joints, relaxed curling dead hands, back/neck relaxation, limb floor-phasing rescue, and anti-culling render bounds.
- **Active death collapse & pose variety:** Upright kills collapse naturally under decaying muscle tone (legs buckle first, then spine/head, then arms) across varied fall directions instead of dropping flat into identical poses or balancing on their knees.
- **Live knockback & airborne reactions:** Knocked-back NPCs fly through Jolt Physics with randomized launch spin, loose airborne limb reactions (flail/pedal and descending arm brace), limp touchdown, and smooth muscle-driven get-up blends back into animation.
- **Physics-driven hit reactions & smooth stumbles:** Bullets, shotguns, blades, and fists push living NPCs through an upper-body Jolt active ragdoll with localized muscle loosening while keeping feet planted on the ground, replacing vanilla's snapped flinch poses and blending stumble transitions smoothly.
- **Corpse interaction & Skyrim-style body dragging:**
  - **Hold `E` (`+use`)** on a dead body to pick it up and drag or carry it around; release to drop it cleanly. Short taps of `E` still open doors, pick up items, and start dialogue as normal.
  - Walk into corpses to nudge limbs aside, or shoot, slash, and blast them with realistic part-weighted impulses and impact thud sounds.
- **Smart corpse persistence (`[CorpseCleanup]`):** Replaces vanilla's 10-second behind-the-back corpse vanish with proximity- and interior-aware cleanup (persisted across save/load). Corpses stay for your entire visit inside interior maps and never vanish while you are nearby on hub streets.
- **Sprint-bumping & pushing living NPCs (`[NpcBump]`):** Sprinting into non-hostile NPCs (using Celerity or the optional Sprint mod) lets you push past them with an organic stumble or a glancing shoulder check — no damage, no aggro. (Optional knockdowns at high Potence/Celerity can also be enabled in the INI.)
- **Vampire death skeletons (`[Vampires]`):** Burning vampire skeletons collapse together with the falling ragdoll bone for bone instead of freezing into a static death clip.
- **Real world collision:** Collides against BSP world brushes, terrain displacements, static props (`.phy` / `.mdl` hulls), static brush entities (`func_wall`, `func_brush`, `func_lod`), and dynamically tracked moving doors and props.
- **Compatibility:** Works with the Unofficial Patch (Basic or Plus) and BLSE Process Split mode.

## Requirements

- *Vampire: The Masquerade - Bloodlines* with the Unofficial Patch (Basic or Plus)
- Bloodlines Script Extender (BLSE) 0.7.2 or newer
- Microsoft Visual C++ 2015–2022 Redistributable (x86)

## Installing

Copy the `Bin` folder from the release archive into your game folder (next to `Vampire.exe`). The mod installs to `Bin/loader/blse/mods/jolt_ragdolls/`.

Settings are in `Bin/loader/blse/mods/jolt_ragdolls/jolt_ragdolls.ini` and can be reloaded live in-game with `jolt_reload`. Available console commands:

- `jolt_status` — Show plugin status, active ragdolls, and world collision counts
- `jolt_reload` — Reload `jolt_ragdolls.ini` without restarting the game
- `jolt_debug [0|1|2]` — Toggle wireframe overlay (`1` = ragdolls and bounds, `2` = + world mesh)
- `jolt_drop` — Drop a test physics box in front of the camera
- `jolt_clear` — Clear all active ragdolls and test bodies
- `jolt_ragdoll_target` — Ragdoll the NPC currently under the crosshair

## Building

Requires Visual Studio with the C++ x86 tools and CMake (bundled with Visual Studio or on `PATH`).

```bat
build.cmd
```

This builds 32-bit `Jolt.lib` from `third_party/JoltPhysics`, compiles `build/jolt_ragdolls.dll` and `build/offline_tests.exe`, and runs the offline test suite. To also run the real-game asset tests (BSP maps, static props, and all character `.mdl` rigs) against a local Bloodlines install:

```bat
build\offline_tests.exe --game "<path-to-game>"
```

You can also pass a `VTMB_GAME_DIR` environment variable instead of `--game`, or run `build.cmd notest` to skip tests.

To build the release archives in `dist/`:

```bat
python tools/package_release.py
```

## License

GPL-3.0-only, with an attribution term; see [LICENSE](LICENSE) and [NOTICE](NOTICE).

Third-party components:
- **Jolt Physics 5.7.0** (`third_party/JoltPhysics/`): MIT License ([third_party/JoltPhysics/LICENSE](third_party/JoltPhysics/LICENSE))
- **BLSE plugin header** (`include/blse_api.h`): MIT License ([include/BLSE-LICENSE.txt](include/BLSE-LICENSE.txt))
