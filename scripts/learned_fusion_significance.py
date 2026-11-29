"""Family-blocked significance test: fused system vs. RanSMAP alone on matched rows.

Sign-flip permutation test with the canonical family as the blocking unit
(one mean AUC difference per family, averaged over seeds), comparing the
learned fusion with the best single channel. With n families there are only
2^n sign patterns, so the test enumerates all of them and the p-value is
exact; its smallest attainable value is 2 / 2^n (0.0625 for 5 families),
reached when every family favours the same side.

The reported test (`tests.split75`) compares the split75 fused system with
RanSMAP alone scored on exactly the same evaluation rows
(`ransmap_alone_matched_split75` in learned_fusion.json). The comparison that
the paper reported, against RanSMAP alone on the full benign test pool and
all malware traces of each family, is kept under `unmatched_rows_as_published`
for reference; its two sides were scored on different rows.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents
                            if (p / "src" / "config.py").is_file())))
from config import RESULTS_DIR, fused_result_key, load_result  # noqa: E402
import itertools
import json
import numpy as np

OUT = RESULTS_DIR / "learned_fusion_significance.json"

MATCHED_BASELINE_KEY = "ransmap_alone_matched_split75"
UNMATCHED_BASELINE_KEY = "ransmap_alone"


def blocked_test(a_folds, b_folds):
    fams = sorted(a_folds)
    d = np.array([np.mean(a_folds[f]) - np.mean(b_folds[f]) for f in fams])
    obs = float(d.mean())
    signs = np.array(list(itertools.product([1, -1], repeat=len(d))))
    null = (signs * d).mean(axis=1)
    p = float(np.mean(np.abs(null) >= abs(obs) - 1e-15))
    return {
        "obs_diff": round(obs, 5),
        "per_family": {f: round(float(x), 5) for f, x in zip(fams, d)},
        "n_families_favouring_fused": int((d > 0).sum()),
        "n_families_tied": int((d == 0).sum()),
        "n_families_favouring_baseline": int((d < 0).sum()),
        "p_value": round(p, 4),
        "min_attainable_p": round(2 / 2 ** len(d), 4),
        "n_sign_patterns": int(len(signs)),
    }


def macro_auc(folds):
    return round(float(np.mean([v for f in folds for v in folds[f]])), 5)


def main():
    fusion = load_result("learned_fusion.json")
    raw = fusion["raw_per_seed_auc"]
    if MATCHED_BASELINE_KEY not in raw:
        raise SystemExit(f"{MATCHED_BASELINE_KEY} missing from learned_fusion.json: "
                         "re-run scripts/learned_fusion.py first.")
    out = {"description": __doc__.split("\n")[0], "tests": {}}

    key = fused_result_key("split75")
    out["tests"]["split75"] = {
        "fused_key": key,
        "baseline_key": MATCHED_BASELINE_KEY,
        "fused_macro_auc": macro_auc(raw[key]),
        "baseline_macro_auc": macro_auc(raw[MATCHED_BASELINE_KEY]),
        **blocked_test(raw[key], raw[MATCHED_BASELINE_KEY]),
    }
    out["paper_variant"] = "split75"

    unmatched = {}
    for variant in ("split75", "oof"):
        k = fused_result_key(variant)
        unmatched[variant] = {
            "fused_key": k,
            "baseline_key": UNMATCHED_BASELINE_KEY,
            "fused_macro_auc": macro_auc(raw[k]),
            "baseline_macro_auc": macro_auc(raw[UNMATCHED_BASELINE_KEY]),
            **blocked_test(raw[k], raw[UNMATCHED_BASELINE_KEY]),
        }
    out["unmatched_rows_as_published"] = {
        "explanation": (
            "Comparison reported in the paper. The two sides were scored on different "
            "rows: the fused system on the evaluation rows of its calibration variant "
            "(split75: the 75-trace benign evaluation half and the sampled malware rows "
            "that entered the fused pairs; oof: the 150-trace benign test pool and the "
            "sampled malware rows), RanSMAP alone on all 150 benign test traces and "
            "every malware trace of the family. It is kept for reference only; "
            "tests.split75 is the like-for-like comparison."
        ),
        "tests": unmatched,
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print("saved ->", OUT)


if __name__ == "__main__":
    main()
