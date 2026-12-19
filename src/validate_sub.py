"""Check a submission CSV before uploading it to aida-2026-nsl-final. Prints aggregate facts only (NDA).

usage: python validate_sub.py SUB.csv [OTHER_SUB.csv ...]   (others: earlier submissions, must not be identical)
exit 0 = valid, 1 = invalid
"""
import hashlib
import importlib.util
import json
import os
import sys
import unicodedata
from pathlib import Path

import pandas as pd

DATA = Path(os.environ.get("NSL_DATA", Path(__file__).resolve().parent / "data" / "final-public"))
sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("metric", DATA / "metric.py")
metric = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(metric)


def check(path, others=()):
    errs = []
    raw = Path(path).read_bytes()
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return ["not UTF-8"]
    sub = pd.read_csv(path, dtype={"prediction": str}, keep_default_na=False)
    test = pd.read_csv(DATA / "test.csv")
    sample = pd.read_csv(DATA / "sample_submission.csv")
    labels = set(json.loads((DATA / "sign_to_prediction_index_map.json").read_text(encoding="utf-8")))
    if list(sub.columns) != ["sequence_id", "task_type", "prediction"]:
        errs.append(f"columns {list(sub.columns)}")
        return errs
    if len(sub) != len(test):
        errs.append(f"rows {len(sub)} != test {len(test)}")
    if not sub.sequence_id.is_unique:
        errs.append("duplicate sequence_id")
    if set(sub.sequence_id) != set(test.sequence_id):
        errs.append("sequence_id set differs from test.csv")
    if list(sub.sequence_id) != list(sample.sequence_id):
        errs.append("row order differs from sample_submission")
    tt = dict(zip(test.sequence_id, test.task_type))
    if any(tt.get(s) != t for s, t in zip(sub.sequence_id, sub.task_type)):
        errs.append("task_type not copied from test.csv")
    pred = sub.prediction.astype(str)
    if (pred.str.strip() == "").any():
        errs.append("empty predictions")
    rec, tra = sub.task_type == "recognition", sub.task_type == "translation"
    bad = (~pred[rec].isin(labels)).sum()
    if bad:
        errs.append(f"{bad} T2 predictions not in label map")
    if any(unicodedata.normalize("NFC", p) != p for p in pred[tra]):
        errs.append("T1 text not NFC")
    if pred[tra].str.contains(r"[।.?!]\s*$").any():
        errs.append("T1 final punctuation")
    n2, n1 = pred[rec].nunique(), pred[tra].nunique()
    if n2 < 0.25 * rec.sum():
        errs.append(f"T2 collapsed: {n2} distinct of {rec.sum()}")
    if n1 < 5:
        errs.append(f"T1 collapsed: {n1} distinct of {tra.sum()}")
    try:  # the official scorer must accept the file (sample as stand-in solution)
        metric.score(sample.copy(), sub.copy(), "sequence_id")
    except Exception as e:  # noqa: BLE001
        errs.append(f"metric.score raised {type(e).__name__}: {e}")
    h = hashlib.md5(raw).hexdigest()
    for o in others:
        if Path(o).exists() and hashlib.md5(Path(o).read_bytes()).hexdigest() == h:
            errs.append(f"identical to {Path(o).name}")
    print(f"{Path(path).name}: rows {len(sub)} (T2 {rec.sum()}, T1 {tra.sum()}), distinct T2 {n2}, distinct T1 {n1}, md5 {h[:8]}")
    return errs


if __name__ == "__main__":
    e = check(sys.argv[1], sys.argv[2:])
    print("VALID" if not e else "INVALID: " + "; ".join(e))
    sys.exit(1 if e else 0)
