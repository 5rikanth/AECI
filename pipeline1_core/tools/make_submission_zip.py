#!/usr/bin/env python3
"""
tools/make_submission_zip.py - build the submission ZIP next to the project folder.

    python tools\\make_submission_zip.py                 # writes ..\\aeci_submission_<date>.zip
    python tools\\make_submission_zip.py --with-datasets # also include raw eval datasets (large)

Kept: all code, tests, knowledge_base, assets, docs, every _backup* folder, eval reports and score CSVs, my_clips if present.
Left out: __pycache__, .pytest_cache, *.pyc, .streamlit, raw datasets (eval_data/ravdess, cremad, esc50 and their zips), embeddings
(*.npz), logs, model weights. Prints a summary and refuses to continue if a _backup* folder would be missing.
"""
import argparse
import datetime
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".streamlit", ".git"}
SKIP_EVAL = {"ravdess", "cremad", "esc50"}
SKIP_FILES = {"ravdess.zip", "esc50.zip", "cremad.zip"}
SKIP_EXT = (".pyc", ".npz", ".log", ".pth", ".safetensors", ".bin")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-datasets", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    stamp = datetime.date.today().isoformat()
    out = a.out or os.path.join(os.path.dirname(ROOT), f"aeci_submission_{stamp}.zip")
    backups = sorted(d for d in os.listdir(ROOT) if d.startswith("_backup") and os.path.isdir(os.path.join(ROOT, d)))
    n, size = 0, 0
    top = os.path.basename(ROOT)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for dp, dns, fns in os.walk(ROOT):
            rel = os.path.relpath(dp, ROOT)
            parts = rel.split(os.sep)
            dns[:] = [d for d in dns if d not in SKIP_DIRS and not (not a.with_datasets and parts[0] == "eval_data" and rel == "eval_data" and d in SKIP_EVAL)]
            for f in fns:
                if f.endswith(SKIP_EXT) or (not a.with_datasets and f in SKIP_FILES):
                    continue
                p = os.path.join(dp, f)
                z.write(p, os.path.join(top, os.path.relpath(p, ROOT)))
                n += 1
                size += os.path.getsize(p)
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
    missing = [b for b in backups if not any(x.startswith(f"{top}/{b}/") for x in names)]
    print(f"wrote {out}: {n} files, {size / 1e6:.0f} MB uncompressed, {os.path.getsize(out) / 1e6:.0f} MB zipped")
    print(f"backup folders included: {len(backups) - len(missing)} of {len(backups)}")
    if missing:
        print("MISSING backup folders (empty?):", missing)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
