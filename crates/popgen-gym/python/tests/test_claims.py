"""Every interval quoted in the README and docs comes from the committed results.

CLAIMS.md maps each number in the README and docs to its evidence. For the
baseline results this test makes the mapping mechanical: every "mean ± CI"
string in the files below must appear verbatim in the generated results file.
"""

import re
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[4]
RESULTS_DIR = HERE.parents[2] / "results"
RESULTS = RESULTS_DIR / "baselines_v0.md"
#: Every committed results summary; an interval in the docs must appear in one.
ALL_RESULTS = sorted(RESULTS_DIR.glob("baselines_*v0.md"))
DOCS = [ROOT / "README.md", ROOT / "docs" / "baselines.md", ROOT / "docs" / "environment.md"]
INTERVAL = re.compile(r"[+-]?\d+(?:\.\d+)? ± \d+(?:\.\d+)?")


def test_every_interval_in_the_docs_is_in_the_results():
    results = "\n".join(p.read_text() for p in ALL_RESULTS)
    missing = []
    for doc in DOCS:
        for value in sorted(set(INTERVAL.findall(doc.read_text()))):
            if value not in results and value.lstrip("+") not in results:
                missing.append(f"{doc.relative_to(ROOT)}: {value}")
    assert not missing, "intervals with no source in " + str(RESULTS_DIR.relative_to(ROOT)) + ":\n  " + "\n  ".join(missing)


def test_claims_ledger_exists_and_cites_the_results():
    claims = (ROOT / "CLAIMS.md").read_text()
    assert len(ALL_RESULTS) >= 4
    for path in ALL_RESULTS:
        assert path.name in claims, f"CLAIMS.md does not cite {path.name}"
