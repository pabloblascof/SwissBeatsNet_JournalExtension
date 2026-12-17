"""S0.7 -- extract the three source archives and convert them to Challenge WFDB.

Uses the organisers' converters unmodified (``prepare_*_data.py`` at the repo
root) so the converted records are byte-for-byte what the Challenge pipeline
would produce. This script only parallelises the work and records what it did.

Output layout (gitignored; ``data/**``)::

    data/raw/code15/exams_part*.hdf5          extracted source parts
    data/raw/samitrop/exams.hdf5
    data/raw/samitrop/samitrop_chagas_labels.csv   generated: every record positive
    data/raw/ptbxl/records500/, ptbxl_database.csv
    data/wfdb/code_15/<exam_id>.{hea,dat}
    data/wfdb/samitrop/<exam_id>.{hea,dat}
    data/wfdb/ptbxl/<folder>/<ecg_id>_hr.{hea,dat}

The sub-folder names ``code_15``, ``samitrop``, ``ptbxl`` are the ones
``team/data.py::find_records_limit`` and ``team/multi_evaluation.py`` expect.

Usage::

    python -m scripts.data.convert_corpora --source data/raw \
        --out data --jobs 20
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def extract_member(zip_path: Path, member: str, dest: Path) -> Path:
    """Stream one zip member to ``dest`` (skips if already present with the right size)."""
    with zipfile.ZipFile(zip_path) as z:
        info = z.getinfo(member)
        if dest.exists() and dest.stat().st_size == info.file_size:
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with z.open(info) as src, open(tmp, "wb") as dst:
            while True:
                block = src.read(64 << 20)
                if not block:
                    break
                dst.write(block)
        os.replace(tmp, dest)
    return dest


def convert_code15_part(zip_path: str, raw_dir: str, out_dir: str, exams_csv: str,
                        labels_csv: str) -> dict:
    zip_path_p = Path(zip_path)
    member = zip_path_p.name.replace(".zip", ".hdf5")
    t0 = time.time()
    hdf5 = extract_member(zip_path_p, member, Path(raw_dir) / member)
    t1 = time.time()
    import prepare_code15_data as conv  # organisers' converter, unmodified

    args = Namespace(
        signal_files=[str(hdf5)],
        demographics_file=exams_csv,
        labels_file=labels_csv,
        signal_format="dat",
        output_paths=[out_dir],
    )
    conv.run(args)
    n = len([p for p in Path(out_dir).glob("*.hea")])
    return {"part": member, "extract_s": t1 - t0, "convert_s": time.time() - t1,
            "records_in_out_dir_after": n}


def convert_samitrop(zip_path: str, raw_dir: str, out_dir: str, exams_csv: str) -> dict:
    t0 = time.time()
    hdf5 = extract_member(Path(zip_path), "exams.hdf5", Path(raw_dir) / "exams.hdf5")
    # The Challenge distributes samitrop_chagas_labels.csv separately; it marks
    # every SaMi-Trop record positive (the cohort is serologically confirmed).
    # It is not in the source directory, so it is generated here and its
    # provenance recorded in data/manifests/ -- see DECISIONS.md D-014.
    df = pd.read_csv(exams_csv)
    labels = Path(raw_dir) / "samitrop_chagas_labels.csv"
    pd.DataFrame({"exam_id": df.exam_id.astype(int), "chagas": True}).to_csv(labels, index=False)
    import prepare_samitrop_data as conv

    args = Namespace(
        signal_file=str(hdf5),
        demographics_file=exams_csv,
        labels_file=str(labels),
        signal_format="dat",
        output_path=out_dir,
    )
    conv.run(args)
    n = len(list(Path(out_dir).glob("*.hea")))
    return {"part": "samitrop", "total_s": time.time() - t0, "records": n}


def extract_ptbxl(zip_path: str, raw_dir: str) -> dict:
    t0 = time.time()
    raw = Path(raw_dir)
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        prefix = names[0].split("/")[0] + "/"
        wanted = [n for n in names if n.startswith(prefix + "records500/")
                  or n.endswith("ptbxl_database.csv") or n.endswith("scp_statements.csv")
                  or n.endswith("SHA256SUMS.txt") or n.endswith("LICENSE.txt")]
        for n in wanted:
            rel = n[len(prefix):]
            if not rel or n.endswith("/"):
                continue
            dest = raw / rel
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(n) as src, open(dest, "wb") as dst:
                dst.write(src.read())
    return {"part": "ptbxl_extract", "total_s": time.time() - t0, "files": len(wanted)}


def convert_ptbxl_chunk(raw_dir: str, out_dir: str, folders: list[str]) -> dict:
    """Convert a subset of records500/<folder>/ directories in one process.

    The organisers' converter walks a whole input folder; to parallelise we
    point it at one ``records500/<folder>`` at a time and write into the
    matching output sub-folder, which reproduces the same relative layout.
    """
    import prepare_ptbxl_data as conv

    t0 = time.time()
    total = 0
    for folder in folders:
        # The organisers' converter joins `input_folder` with the *already
        # joined* signal path returned by helper_code.get_signal_files, so any
        # non-trivial input_folder makes the .dat copy silently no-op and the
        # checksum step then fails. Running from inside the folder with
        # input_folder="." is the one invocation for which its path arithmetic
        # resolves; the converter itself is left unmodified.
        in_dir = Path(raw_dir).resolve() / "records500" / folder
        out_sub = (Path(out_dir).resolve() / folder)
        out_sub.mkdir(parents=True, exist_ok=True)
        args = Namespace(
            input_folder=".",
            ptbxl_database_file=str(Path(raw_dir).resolve() / "ptbxl_database.csv"),
            signal_format="dat",
            output_folder=str(out_sub),
        )
        cwd = os.getcwd()
        os.chdir(in_dir)
        try:
            conv.run(args)
        finally:
            os.chdir(cwd)
        total += len(list(out_sub.glob("*.hea")))
    return {"part": f"ptbxl[{folders[0]}..{folders[-1]}]", "total_s": time.time() - t0,
            "records": total}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--jobs", type=int, default=20)
    ap.add_argument("--skip-code15", action="store_true")
    ap.add_argument("--only", choices=["code15", "samitrop", "ptbxl"], default=None,
                    help="convert just one corpus")
    ap.add_argument("--parts", nargs="*", default=None,
                    help="CODE-15% zip basenames to convert (default: all)")
    ap.add_argument("--code15-zips", type=Path, default=None,
                    help="directory holding exams_part*.zip (default: --source)")
    args = ap.parse_args(argv)

    src = args.source
    raw = args.out / "raw"
    wfdb = args.out / "wfdb"
    for d in (raw / "code15", raw / "samitrop", raw / "ptbxl",
              wfdb / "code_15", wfdb / "samitrop", wfdb / "ptbxl"):
        d.mkdir(parents=True, exist_ok=True)

    # The CODE labels ship zipped; the converter wants a csv path.
    labels_csv = raw / "code15" / "code15_chagas_labels.csv"
    if not labels_csv.exists():
        extract_member(src / "code15_chagas_labels.zip", "code15_chagas_labels.csv", labels_csv)
    exams_csv = str(src / "exams.csv")

    report = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "tasks": []}
    futures = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        if not args.skip_code15 and args.only in (None, "code15"):
            zip_dir = args.code15_zips or src
            zips = sorted(zip_dir.glob("exams_part*.zip"))
            if args.parts:
                zips = [z for z in zips if z.name in set(args.parts)]
            for zp in zips:
                f = ex.submit(convert_code15_part, str(zp), str(raw / "code15"),
                              str(wfdb / "code_15"), exams_csv, str(labels_csv))
                futures[f] = zp.name
        if args.only in (None, "samitrop"):
            f = ex.submit(convert_samitrop, str(src / "samitrop_exams.zip"), str(raw / "samitrop"),
                          str(wfdb / "samitrop"), str(src / "exams_samitrop.csv"))
            futures[f] = "samitrop"

        if args.only in (None, "ptbxl"):
            # PTB-XL: extract first (one task), then convert folders in parallel.
            ptb_zip = next(src.glob("ptb-xl-*.zip"))
            _log("extracting PTB-XL ...")
            report["tasks"].append(extract_ptbxl(str(ptb_zip), str(raw / "ptbxl")))
            folders = sorted(p.name for p in (raw / "ptbxl" / "records500").iterdir() if p.is_dir())
            chunk = max(1, len(folders) // 6)
            for i in range(0, len(folders), chunk):
                f = ex.submit(convert_ptbxl_chunk, str(raw / "ptbxl"), str(wfdb / "ptbxl"),
                              folders[i:i + chunk])
                futures[f] = f"ptbxl chunk {i // chunk}"

        for f in as_completed(futures):
            try:
                res = f.result()
                _log(f"done {futures[f]}: {json.dumps(res)}")
                report["tasks"].append(res)
            except Exception as exc:  # noqa: BLE001 -- record and continue; the manifest step will notice
                _log(f"FAILED {futures[f]}: {exc!r}")
                report["tasks"].append({"part": futures[f], "error": repr(exc)})

    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    for name in ("code_15", "samitrop", "ptbxl"):
        report[f"{name}_records"] = sum(1 for _ in (wfdb / name).rglob("*.hea"))
    tag = args.only or "all"
    out = args.out / "manifests" / f"conversion_report_{tag}.json"
    out.write_text(json.dumps(report, indent=2))
    _log(f"wrote {out}: " + json.dumps({k: v for k, v in report.items() if k.endswith('_records')}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
