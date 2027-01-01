#!/usr/bin/env bash
# Package the Goldcrest Qwen4 release. Deliberately refuse binaries from other builds.
set -euo pipefail
# Keep permissions deterministic across packaging hosts.
umask 077
if [[ $# != 3 ]]; then
    echo "Usage: $0 QWEN4_EXE NEW_OUTPUT_DIR DRAFT_PROJECTION" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/../.." && pwd)
qwen=$(realpath -e "$1")
projection=$(realpath -e "$3")
mkdir "$2"
out=$(cd "$2" && pwd)
cd "$root"
base=goldcrest-v2027.1.1-gfx1151
head=$(git rev-parse HEAD)
git diff --exit-code "$head" -- LICENSE engine terminal tools/tiercel docs notices
rev=$(python3 -ISB -c 'import sys; sys.path.insert(0,"tools/tiercel"); from maintenance_check import SUSTAIN_SOURCE; print(SUSTAIN_SOURCE)')
git diff --exit-code "$rev" "$head" -- engine
python3 tools/settings_register.py --check
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
name=qwen4-q8-bf16
(
    src=tools/tiercel/release
    pkg="$base-$name"
    dir="$work/$pkg"
    mkdir -p "$dir/bin"
    install -m 0755 "$src/start.py" "$dir/"
    python3 -ISB - "$dir/BUILD.json" "$head" "$name" <<'PYMETA'
from pathlib import Path
import json, sys
root = Path.cwd()
sys.path.insert(0, str(root / "tools/tiercel"))
from maintenance_check import sustain_manifest
meta = sustain_manifest(root, sys.argv[2])
Path(sys.argv[1]).write_text(json.dumps(meta, indent=2) + "\n")
PYMETA
    install -m 0644 docs/QWEN4_SUSTAIN.md "$dir/README.md"
    mkdir -p "$dir/data"
    install -m 0644 "$projection" "$dir/data/qwen4-draft-r256.bin"
    install -m 0644 notices/QWEN4-DRAFT-PROJECTION.txt "$dir/data/NOTICE.txt"
    install -m 0644 terminal/tests/data/qwen4/LICENSE-Apache-2.0.txt "$dir/data/LICENSE-Apache-2.0.txt"
    mkdir -p "$dir/tools/tiercel"
    install -m 0644 tools/tiercel/{replay_cache,test_replay_cache}.py "$dir/tools/tiercel/"
    sha=$(python3 -ISB -c 'import json,sys; print(json.load(open(sys.argv[1]))["binary_sha256"])' "$dir/BUILD.json")
    install -m 0755 "$qwen" "$dir/bin/strata"
    (cd "$dir" && printf '%s  bin/strata\n' "$sha" | sha256sum --check)
    # Only committed Control files and third-party notices, never an installed runtime or home directory.
    git archive "$head" LICENSE terminal/strata.py terminal/setup.py terminal/requirements.txt \
        terminal/serve terminal/strata_cli terminal/strata_control terminal/data terminal/tools \
        'engine/third_party/*/LICENSE' 'engine/third_party/*/NOTICE.md' \
        ':(exclude)terminal/data/experimental-speed-projection/*.gguf' \
        tools/tiercel/maintenance_check.py tools/tiercel/api_check.py tools/tiercel/{qwen4_goldcrest,qwen4_decode,qwen4_sustain,bench_decode}.py "$src/$name.json" \
        docs/bench-results/2026-12-30-goldcrest-qwen4 docs/bench-results/2026-12-31-goldcrest-release \
        docs/bench-results/2027-01-01-goldcrest-sustain \
        docs/{STRIX_MAINTENANCE,QWEN4_GOLDCREST,QWEN4_DECODE,QWEN4_SUSTAIN}.md | tar --no-same-permissions -xf - -C "$dir"
    python3 -ISB "$dir/tools/tiercel/maintenance_check.py" --package --identity-only --expected-source "$head"
    python3 -ISB "$dir/tools/tiercel/qwen4_decode.py" --package "$dir"
    install -m 0644 docs/{QWEN4_PREFILL,QWEN4_ORDER,SKEPTIKAL_TECHIE}.md "$dir/docs/"
    install -m 0644 "$src/liburing-copyright.txt" "$dir/"
    (
        cd "$dir"
        find . -type d -exec chmod 0755 {} +
        find . -type f -exec chmod a+r,u+w,go-w {} +
        find . -type f ! -path ./SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
        chmod 0644 SHA256SUMS
    )
    tar --sort=name --format=gnu --owner=0 --group=0 --numeric-owner --mtime=@0 \
        -C "$work" -cf - "$pkg" | gzip -n -6 > "$out/$pkg.tar.gz"
)
(cd "$out" && sha256sum "$base-"*.tar.gz > SHA256SUMS && sha256sum --check SHA256SUMS)
