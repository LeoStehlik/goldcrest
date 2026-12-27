"""Two prefill-only diagnostic builds from the disposable Gufo sources in build/."""

import shutil
import subprocess
from pathlib import Path


def build(name):
    subprocess.run(
        ["cmake", "--build", "build", "--target", "strata-muse-glimmer-loop", "-j", "3"], check=True
    )
    target = Path(name)
    target.mkdir()
    shutil.copy2("build/strata-muse-glimmer-loop", target / "probe")


def unique(source, old, new):
    assert source.count(old) == 1
    return source.replace(old, new)


# The stock configure step copies the attention source for test references.
# Make the temporary edits after that copy and prevent CMake regenerating Gufo.
assert (Path("build") / "CMakeCache.txt").exists()
subprocess.run(
    ["cmake", "-S", "src/engine", "-B", "build", "-DCMAKE_SUPPRESS_REGENERATION=ON"], check=True
)
assert "RERUN_CMAKE" not in Path("build/build.ninja").read_text()
(hip,) = Path("build/src/muse_glimmer").glob("muse-glimmer-gufo-extension-*/hip")
assert hip.resolve().is_relative_to(Path("build").resolve())
executor = hip / "executor.cpp"
attention = hip / "attention.hip.cpp"
assert all(x.resolve().parent == hip.resolve() for x in (executor, attention))
original = executor.read_text()
original_attn = attention.read_text()
assert Path("probe").exists() and not Path("separate").exists() and not Path("whole").exists()
try:
    # First change just the output quantisation. Keep the 256-key partials.
    executor.write_text(
        unique(
            original,
            "bool fused_quantize = !repeat && c.num_kv_heads == 2;",
            "bool fused_quantize = false;",
        )
    )
    build("separate")
    # Keep output quantisation separate. Use the existing large-row attention dispatch for every positive width.
    attention.write_text(unique(original_attn, "if (a.rows > kMaxGemvRows) {", "if (a.rows > 0) {"))
    build("whole")
    assert "bool fused_quantize = false;" in executor.read_text()
    assert "if (a.rows > 0) {" in attention.read_text()
    assert len({Path(p).read_bytes() for p in ("probe", "separate/probe", "whole/probe")}) == 3
finally:
    executor.write_text(original)
    attention.write_text(original_attn)
    subprocess.run(
        ["cmake", "--build", "build", "--target", "strata-muse-glimmer-loop", "-j", "3"], check=True
    )
    assert Path("probe").read_bytes() == Path("build/strata-muse-glimmer-loop").read_bytes()
