"""Build the release archives from build/jolt_ragdolls.dll, package/, and the source tree.

Usage (after build.cmd succeeds): python tools/package_release.py
Writes to dist/:
  DeadWeight-<version>.zip         BLSE mod folder under Bin/, merged into the game folder
  DeadWeight-<version>-source.zip  complete source (the GPL's Corresponding Source)
"""
import os
import re
import shutil
import subprocess
import zipfile

plugin_src = open(os.path.join('src', 'plugin_main.cpp'), encoding='utf-8-sig').read()
m = re.search(r'BLSE_PLUGIN_INFO\(\s*"jolt_ragdolls"\s*,\s*"([^"]+)"', plugin_src)
if not m:
    raise SystemExit('Could not parse version from src/plugin_main.cpp')
version = m.group(1)

for name in ('mod.ini', 'README.txt'):
    if version not in open(os.path.join('package', name), encoding='utf-8').read():
        raise SystemExit(f'package/{name} does not mention version {version}')

for req in (os.path.join('build', 'jolt_ragdolls.dll'), 'jolt_ragdolls.ini'):
    if not os.path.isfile(req):
        raise SystemExit(f'Missing build output: {req} (run build.cmd first)')


def crlf(src, dst):
    text = open(src, encoding='utf-8').read().replace('\r\n', '\n').replace('\n', '\r\n')
    open(dst, 'w', encoding='utf-8', newline='').write(text)


def zipdir(folder, archive):
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for parent, dirs, files in os.walk(folder):
            dirs.sort()
            for f in sorted(files):
                path = os.path.join(parent, f)
                z.write(path, os.path.relpath(path, folder).replace(os.sep, '/'))
    print(archive)


os.makedirs('dist', exist_ok=True)

# 1. Install archive.
stage = os.path.join('dist', f'DeadWeight-{version}')
shutil.rmtree(stage, ignore_errors=True)
mod = os.path.join(stage, 'Bin', 'loader', 'blse', 'mods', 'jolt_ragdolls')
os.makedirs(os.path.join(mod, 'blse', 'plugins'))
shutil.copy2(os.path.join('build', 'jolt_ragdolls.dll'), os.path.join(mod, 'blse', 'plugins', 'jolt_ragdolls.dll'))
crlf(os.path.join('package', 'mod.ini'), os.path.join(mod, 'mod.ini'))
crlf('jolt_ragdolls.ini', os.path.join(mod, 'jolt_ragdolls.ini'))

# README and license notices sit at the top of the archive, next to the Bin folder.
crlf(os.path.join('package', 'README.txt'), os.path.join(stage, 'Dead Weight README.txt'))
crlf('LICENSE', os.path.join(stage, 'LICENSE.txt'))
crlf('NOTICE', os.path.join(stage, 'NOTICE.txt'))
crlf(os.path.join('include', 'BLSE-LICENSE.txt'), os.path.join(stage, 'BLSE-LICENSE.txt'))
crlf(os.path.join('third_party', 'JoltPhysics', 'LICENSE'), os.path.join(stage, 'JOLT-PHYSICS-LICENSE.txt'))

zipdir(stage, os.path.join('dist', f'DeadWeight-{version}.zip'))

# 2. Source archive: git ls-files if a git repo, otherwise clean walk excluding build/dist/junk.
source = os.path.join('dist', f'DeadWeight-{version}-source')
shutil.rmtree(source, ignore_errors=True)

source_files = []
if os.path.isdir('.git'):
    tracked = subprocess.run(['git', 'ls-files'], capture_output=True, text=True, check=True).stdout.splitlines()
    source_files = [p for p in tracked if p]

if not source_files:
    skip_dirs = {'.git', 'build', 'dist', '__pycache__'}
    skip_exts = {'.obj', '.exp', '.pdb', '.ilk', '.i64', '.id0', '.id1', '.id2', '.nam', '.til'}
    for parent, dirs, files in os.walk('.'):
        dirs[:] = sorted(d for d in dirs if d not in skip_dirs)
        for f in sorted(files):
            ext = os.path.splitext(f)[1].lower()
            if ext in skip_exts:
                continue
            rel = os.path.relpath(os.path.join(parent, f), '.')
            source_files.append(rel)

for path in source_files:
    dst = os.path.join(source, path)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(path, dst)

zipdir(source, os.path.join('dist', f'DeadWeight-{version}-source.zip'))
