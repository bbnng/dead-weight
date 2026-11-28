Dead Weight 0.8.7
=================

Jolt Physics ragdoll and active-physics engine for Vampire: The Masquerade - Bloodlines,
powered by Jolt Physics 5.7.


REQUIREMENTS
------------
- Vampire: The Masquerade - Bloodlines with the Unofficial Patch (Basic or Plus)
- Bloodlines Script Extender (BLSE) 0.7.2 or newer
- Microsoft Visual C++ 2015-2022 Redistributable (x86)


INSTALLATION
------------
1. Copy the Bin folder from this archive into your game folder (next to Vampire.exe),
   merging it with your existing Bin folder. The plugin installs to:
     Bin\loader\blse\mods\jolt_ragdolls\
2. Launch the game through BLSE.
3. Check Bin\loader\blse\blse.log (or type jolt_status in the console) to confirm
   Dead Weight is active.


WHAT IT DOES
------------
- Full anatomical Jolt Physics ragdolls built from each model's own rest pose and hitboxes,
  with realistic elbow/knee hinges, wrist joints, curling dead hands, back/neck relaxation,
  limb floor-phasing rescue, and expanded render bounds to prevent culling.
- Active death collapse with varied fall directions so standing kills collapse organically
  instead of freezing into canned clips or balancing on their knees.
- Live knockbacks and airborne reactions: launched NPCs tumble through Jolt Physics with
  loose airborne arm/leg reactions and smoothly blend back into their get-up animation.
- Physics-driven living hit reactions and smooth stumble blends for bullets, shotguns,
  melee hits, and fists while keeping feet planted.
- Skyrim-style body dragging: hold E (+use) on any dead body to pick it up and drag or
  carry it around; release to drop it. Short taps of E still work normally for doors,
  items, and dialogue.
- Shoot, slash, blast, or walk through dead bodies with part-weighted physics impulses
  and flesh impact thuds.
- Smart corpse persistence: dead bodies stay for your entire visit in interior maps and
  never vanish while you are nearby on hub streets (saved and restored with your game).
- Sprint-bumping living NPCs (works with the Sprint mod and Celerity).
- Burning vampire skeletons collapse together with the falling ragdoll.
- Full map collision against BSP world geometry, displacements, static props, brush
  entities, and moving doors/props.


CONTROLS
--------
- Hold E (+use) on a dead body    Pick up and drag/carry the body (configurable via
                                  drag_key in jolt_ragdolls.ini; release to drop).


CONSOLE COMMANDS
----------------
- jolt_status            Show plugin status, active ragdolls, and world collision counts
- jolt_reload            Reload jolt_ragdolls.ini live without restarting
- jolt_debug [0|1|2]     Toggle wireframe overlay (1 = ragdolls/bounds, 2 = + world mesh)
- jolt_drop              Drop a test physics box in front of the camera
- jolt_clear             Clear all active ragdolls and test bodies
- jolt_ragdoll_target    Ragdoll the entity under the crosshair


SETTINGS
--------
Bin\loader\blse\mods\jolt_ragdolls\jolt_ragdolls.ini
Every option is documented inside the file. Run jolt_reload in the console to apply most
changes immediately.


UNINSTALLING
------------
Delete Bin\loader\blse\mods\jolt_ragdolls\


REPORTING A PROBLEM
-------------------
Include Bin\loader\blse\blse.log (and blse_server.log if using Process Split) from the
session where it happened, plus the output of jolt_status if relevant.


LICENSE
-------
Dead Weight is free software under the GNU GPL version 3 (see LICENSE.txt and NOTICE.txt).
Built with Jolt Physics 5.7.0 (MIT, JOLT-PHYSICS-LICENSE.txt) and the BLSE plugin header
(MIT, BLSE-LICENSE.txt).
Source code: https://github.com/bbnng/dead-weight
