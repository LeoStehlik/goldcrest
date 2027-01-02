#!/usr/bin/env bash
# Package the pinned Flash-Next build and its local draft table for one gfx1151 host.
set -euo pipefail
umask 077
if [[ $# != 4 ]]; then
    echo "Usage: $0 FLASH_NEXT_EXE NEW_OUTPUT_DIR DRAFT_PROJECTION QWEN_LICENSE" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/../.." && pwd)
worker=$(realpath -e "$1")
projection=$(realpath -e "$3")
license=$(realpath -e "$4")
mkdir "$2"
out=$(cd "$2" && pwd)
cd "$root"
head=$(git rev-parse HEAD)
git diff --exit-code "$head" -- LICENSE engine terminal tools/tiercel docs notices
python3 -B tools/settings_register.py --check
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT

# Keep one source of truth for the tag, model, directory and filename.
read -r pkg rev < <(python3 -ISB - "$work/BUILD.json" "$head" <<'PYMETA'
from pathlib import Path
import json
import sys
root = Path.cwd()
sys.path.insert(0, str(root / "tools/tiercel"))
from maintenance_check import flash_decode_manifest
meta = flash_decode_manifest(root, sys.argv[2])
Path(sys.argv[1]).write_text(json.dumps(meta, indent=2) + "\n")
print(meta["archive"], meta["engine_source"])
PYMETA
)
git diff --exit-code "$rev" "$head" -- engine
dir="$work/$pkg"
src=tools/tiercel/release
mkdir -p "$dir/bin" "$dir/data"
git archive "$head" LICENSE terminal/strata.py terminal/setup.py terminal/requirements.txt \
    terminal/serve terminal/strata_cli terminal/strata_control terminal/data terminal/tools \
    'engine/third_party/*/LICENSE' 'engine/third_party/*/NOTICE.md' \
    ':(exclude)terminal/data/experimental-speed-projection/*.gguf' \
    tools/tiercel/{maintenance_check,api_check,bench_decode,flash_next,flash_next_images,flash_next_results}.py \
    tools/tiercel/flash_next_files.json "$src/flash-next-t2.json" "$src/start.py" \
    docs/bench-results/2027-01-02-goldcrest-flash-next \
    docs/{FLASH_NEXT_DECODE,SKEPTIKAL_TECHIE,STRIX_MAINTENANCE}.md | tar --no-same-permissions -xf - -C "$dir"
mv "$work/BUILD.json" "$dir/"
install -m 0755 "$worker" "$dir/bin/strata"
install -m 0755 "$src/start_flash_next.py" "$dir/start.py"
install -m 0644 "$src/liburing-copyright.txt" "$dir/"
install -m 0644 docs/FLASH_NEXT_DECODE.md "$dir/README.md"
install -m 0644 "$projection" "$dir/data/flash-next-draft-r256.bin"
install -m 0644 notices/FLASH-NEXT-DRAFT-PROJECTION.txt "$dir/data/NOTICE.txt"
install -m 0644 "$license" "$dir/data/LICENSE-Qwen.txt"
python3 -ISB "$dir/tools/tiercel/maintenance_check.py" --package --identity-only --expected-source "$head"
python3 -ISB "$dir/start.py" --version
python3 -ISB "$dir/tools/tiercel/flash_next_results.py"
(
    cd "$dir"
    find . -type d -exec chmod 0755 {} +
    find . -type f -exec chmod a+r,u+w,go-w {} +
    find . -type f ! -path ./SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
    chmod 0644 SHA256SUMS
)
tar --sort=name --format=gnu --owner=0 --group=0 --numeric-owner --mtime=@0 \
    -C "$work" -cf - "$pkg" | gzip -n -6 > "$out/$pkg.tar.gz"
(cd "$out" && sha256sum "$pkg.tar.gz" > SHA256SUMS && sha256sum --check SHA256SUMS)
