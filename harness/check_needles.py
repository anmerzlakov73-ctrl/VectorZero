#!/usr/bin/env python3
"""Diffs every terrain-lod-test needle pinned in .github/workflows/msbuild.yml
against the harness output. Exit 0 = all needles present (the tree's own test
agrees with CI); exit 1 = mismatches, printed."""
import re
import subprocess
import sys

NEEDLE_RE = re.compile(r"^\s*'(terrain-lod-test: [^']+)'\s*,?\s*$")

needles = []
with open(".github/workflows/msbuild.yml", encoding="utf-8") as handle:
    for line in handle:
        match = NEEDLE_RE.match(line.rstrip("\n"))
        if match:
            needles.append(match.group(1))

result = subprocess.run(["./harness/terrain_lod_test"], capture_output=True, text=True)
output = result.stdout

missing = [n for n in needles if n not in output]
print(f"needles: {len(needles)}, missing: {len(missing)}")
for needle in missing:
    print(f"MISSING: {needle}")
if result.returncode != 0:
    print(f"harness exit code: {result.returncode}")
sys.exit(1 if (missing or result.returncode != 0) else 0)
