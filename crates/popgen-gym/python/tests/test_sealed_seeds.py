"""Sealed seeds (the Darg Labs RL environment standard: sealed evaluation seeds).

The benchmark seeds (1000-1029) and the reserve (1030-1999) are sealed: only
benchmark.py may run them. This test fails if any other module, example or
test names a sealed seed, or if the seed helpers hand one out.

The held-out generator settings (popgen_gym/heldout.py) are sealed the same
way: no development, training or selection code may name them.
"""

import ast
from pathlib import Path

import pytest

from popgen_gym import seeds

HERE = Path(__file__).resolve()
PKG_DIR = HERE.parents[1] / "popgen_gym"
BENCHMARK = HERE.parents[2] / "benchmark.py"
ROOT = HERE.parents[4]

# The only file allowed to read the sealed seeds.
ALLOWED = {BENCHMARK.resolve(), HERE, (PKG_DIR / "seeds.py").resolve()}


def development_files():
    """Every Python file that builds, tunes, tests or demonstrates the envs."""
    files = set(PKG_DIR.rglob("*.py")) | set(HERE.parent.rglob("*.py"))
    files |= set((ROOT / "examples").rglob("*.py"))
    return sorted(f.resolve() for f in files if f.resolve() not in ALLOWED)


def sealed_literals(path):
    """(line, value) for every integer literal in the sealed range, plus
    references to the sealed split names. A line marked ``# not-a-seed`` is
    skipped (for a constant in that range that is not a seed)."""
    text = path.read_text()
    lines = text.splitlines()
    tree = ast.parse(text, filename=str(path))
    hits = []
    for node in ast.walk(tree):
        if hasattr(node, "lineno") and "# not-a-seed" in lines[node.lineno - 1]:
            continue
        if isinstance(node, ast.Constant) and type(node.value) is int and seeds.is_sealed(node.value):
            hits.append((node.lineno, node.value))
        elif isinstance(node, ast.Attribute) and node.attr in {"BENCHMARK", "RESERVED", "SEALED"}:
            hits.append((node.lineno, node.attr))
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.endswith("seeds"):
            for alias in node.names:
                if alias.name in {"BENCHMARK", "RESERVED", "SEALED"}:
                    hits.append((node.lineno, alias.name))
    return hits


def test_splits_are_disjoint_and_ordered():
    splits = [seeds.DEV, seeds.BENCHMARK, seeds.RESERVED, seeds.SELECTION]
    for a, b in zip(splits, splits[1:]):
        assert a.stop == b.start
    assert set(seeds.SEALED) == set(seeds.BENCHMARK) | set(seeds.RESERVED)
    assert not set(seeds.SEALED) & (set(seeds.DEV) | set(seeds.SELECTION))


def test_benchmark_defaults_are_the_benchmark_split():
    tree = ast.parse(BENCHMARK.read_text())
    defaults = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
            flag = node.args[0].value if node.args and isinstance(node.args[0], ast.Constant) else None
            for kw in node.keywords:
                if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                    defaults[flag] = kw.value.value
    first = defaults["--first-seed"]
    n = defaults["--seeds"]
    assert range(first, first + n) == seeds.BENCHMARK


def test_helpers_never_hand_out_sealed_seeds():
    assert not any(seeds.is_sealed(s) for s in seeds.dev_seeds(len(seeds.DEV)))
    assert not any(seeds.is_sealed(s) for s in seeds.selection_seeds(len(seeds.SELECTION)))
    with pytest.raises(ValueError):
        seeds.dev_seeds(1, start=len(seeds.DEV))  # would run into BENCHMARK
    for s in (seeds.BENCHMARK.start, seeds.BENCHMARK.stop - 1, seeds.RESERVED.stop - 1):
        with pytest.raises(seeds.SealedSeedError):
            seeds.check_not_sealed([0, s])
    assert seeds.check_not_sealed(range(3)) == [0, 1, 2]


def test_no_development_code_names_a_sealed_seed():
    files = development_files()
    assert files, "no development files found"
    found = [f"{p.relative_to(ROOT)}:{line}: {val}" for p in files for line, val in sealed_literals(p)]
    assert not found, (
        "sealed seeds (1000-1999) are only for benchmark.py; use seeds.dev_seeds() or "
        "seeds.selection_seeds() instead:\n  " + "\n  ".join(found)
    )


# Files allowed to name the held-out settings: their definition, their
# registration, the benchmark and the tests of the mechanism.
HELDOUT_ALLOWED = {
    (PKG_DIR / "heldout.py").resolve(),
    (PKG_DIR / "__init__.py").resolve(),
    BENCHMARK.resolve(),
    (HERE.parent / "test_heldout.py").resolve(),
    HERE,
}


def heldout_references(path):
    """(line, text) for every name, attribute, import or string that mentions
    the held-out settings (``heldout``, any case), or passes ``allow_unsealed``."""
    tree = ast.parse(path.read_text(), filename=str(path))
    hits = []
    for node in ast.walk(tree):
        texts = []
        if isinstance(node, ast.Name):
            texts.append(node.id)
        elif isinstance(node, ast.Attribute):
            texts.append(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            texts.append(node.value)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            texts += [a.name for a in node.names] + [getattr(node, "module", "") or ""]
        elif isinstance(node, ast.keyword) and node.arg == "allow_unsealed":
            hits.append((node.value.lineno, "allow_unsealed=..."))  # passing the bypass
        hits += [(node.lineno, t) for t in texts if "heldout" in t.lower()]
    return hits


def test_no_development_code_touches_the_heldout_settings():
    files = set(PKG_DIR.rglob("*.py")) | set(HERE.parent.rglob("*.py"))
    files |= set((ROOT / "examples").rglob("*.py"))
    files = sorted(f.resolve() for f in files if f.resolve() not in HELDOUT_ALLOWED)
    assert files
    found = [f"{p.relative_to(ROOT)}:{line}: {txt[:60]!r}" for p in files for line, txt in heldout_references(p)]
    assert not found, (
        "held-out generator settings are for benchmark.py on sealed seeds only:\n  " + "\n  ".join(found)
    )


def test_the_heldout_scan_catches_a_reference(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text(
        "import gymnasium as gym\nfrom popgen_gym import heldout\n"
        "env = gym.make('Popgen/CommuteHeldout-v0', allow_unsealed=True)\nx = 1\n"
    )
    lines = sorted({line for line, _ in heldout_references(bad)})
    assert lines == [2, 3]


def test_the_scan_catches_a_sealed_seed(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("env.reset(seed=1003)\nfrom x.seeds import BENCHMARK\nn = 1500  # not-a-seed\n")
    assert sorted(sealed_literals(bad)) == [(1, 1003), (2, "BENCHMARK")]
