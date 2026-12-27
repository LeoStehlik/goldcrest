"""Reconstruct the archived prompt from pinned Strata sources and the stock tokenizer."""

import json
import sys
from pathlib import Path

from bench import ids_sha, models

repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo / "tools/tiercel"))
import glimmer_replay_check as rp

tok = rp.g.tokenizer(models / "INT4")
tpl = rp.ChatTemplate(models / "INT4/chat_template.jinja")


def direct(s):
    return rp.encode(tok, tpl, s)


def raw(s):
    return tok.encode(s, parse_special=False)


n = 100088
src = raw(rp.source_text(repo, min_chars=6 * n, folders=("engine/src",)))
ids = rp.retrieval_prompt(n, direct, raw, src)
s = json.loads((repo / "docs/glimmer-t2/systems.json").read_text())
assert (
    len(ids) == n
    and ids_sha(ids)
    == s["input_sha256"]
    == json.loads(Path(__file__).with_name("ref.json").read_text())["cold"]["prompt_sha256"]
)
print("Source", rp.SOURCE, "tokens", n, "digest", ids_sha(ids))
if Path("large.json").exists():
    assert ids == json.loads(Path("large.json").read_text())
else:
    Path("large.json").write_text(json.dumps(ids) + "\n")
