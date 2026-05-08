#!/usr/bin/env python3
"""Collect summary.json files into a compact CSV."""
import argparse, json, csv
from pathlib import Path

KEYS = [
    "dataset", "mode", "teacher_I", "teacher_I_current", "teacher_I_selected",
    "final_align", "final_align_raw", "final_margin", "final_margin_tau_raw",
    "final_student_mi", "final_student_mi_raw", "linear_probe", "final_psnr"
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for root in args.roots:
        for p in Path(root).rglob("summary.json"):
            try:
                obj = json.loads(p.read_text())
            except Exception:
                continue
            row = {"path": str(p)}
            for k in KEYS:
                row[k] = obj.get(k, "")
            rows.append(row)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path"] + KEYS)
        w.writeheader()
        w.writerows(rows)
    print(f"[done] wrote {out} rows={len(rows)}")

if __name__ == "__main__":
    main()
