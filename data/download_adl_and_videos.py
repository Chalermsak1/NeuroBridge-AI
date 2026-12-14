#!/usr/bin/env python3
"""
Downloader for NeuroBridge AI ADL Kinematics & Upper-Limb Stroke RGB Video Datasets:
1. Zenodo 24460509: Proximal upper-limb kinematics & hand-state labels during ADLs
   (Downloads README/metadata + S01.csv & S02.csv by default; pass --all-adl to fetch all 19 subjects)
2. Mendeley 49h9dcwx5v: Upper Limb Stroke Rehabilitation Exercise Video Dataset
   (Downloads all 491 complete/incomplete RGB .mp4 clips, ~1.25 GB)
"""
import argparse
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def download_url(url: str, dest: Path, expected_size: int | None = None, retries: int = 4) -> None:
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (NeuroBridgeAI-Downloader)"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp.replace(dest)
            return
        except Exception as exc:
            if attempt == retries:
                raise
            time.sleep(2 * attempt)


def fetch_adl_kinematics(fetch_all: bool = False) -> None:
    adl_dir = BASE_DIR / "adl_kinematics"
    adl_dir.mkdir(parents=True, exist_ok=True)
    meta_path = adl_dir / "zenodo_24460509_metadata.json"
    if not meta_path.exists():
        download_url("https://zenodo.org/api/records/24460509", meta_path)

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    for item in meta.get("files", []):
        key = item["key"]
        size = item.get("size")
        if fetch_all or (not key.endswith(".csv")) or key in ("S01.csv", "S02.csv", "S04.csv", "S04_imp.csv", "S08_imp.csv"):
            size_mb = round((size or 0) / 1e6, 2)
            print(f"[ADL Kinematics] Downloading {key} ({size_mb} MB)...", flush=True)
            download_url(item["links"]["self"], adl_dir / key, size)


def fetch_mendeley_videos() -> None:
    vid_dir = BASE_DIR / "mendeley_stroke_videos"
    clips_dir = vid_dir / "videos"
    clips_dir.mkdir(parents=True, exist_ok=True)
    meta_path = vid_dir / "dataset_metadata.json"
    if not meta_path.exists():
        download_url("https://data.mendeley.com/public-api/datasets/49h9dcwx5v", meta_path)

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    files = meta.get("files", [])
    print(f"[Mendeley RGB Stroke Videos] Downloading {len(files)} clips (~1.25 GB)...", flush=True)

    # Disambiguate upstream Subject 04 Exercise 02 filename collision using folder_id ground truth
    from collections import Counter
    folder_labels: dict[str, Counter] = {}
    for f_it in files:
        if not f_it["filename"].startswith("04_02_"):
            fid = f_it.get("folder_id", "")
            parts = Path(f_it["filename"]).stem.split("_")
            if len(parts) == 4:
                folder_labels.setdefault(fid, Counter())[parts[2]] += 1

    def worker(item: dict) -> str:
        fname = item["filename"]
        if fname.startswith("04_02_"):
            fid = item.get("folder_id", "")
            true_lbl = folder_labels[fid].most_common(1)[0][0]
            parts = Path(fname).stem.split("_")
            fname = f"{parts[0]}_{parts[1]}_{true_lbl}_{parts[3]}.mp4"
        url = item["content_details"]["download_url"]
        size = item.get("size")
        download_url(url, clips_dir / fname, size)
        return fname

    done = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, it) for it in files]
        for fut in as_completed(futures):
            fut.result()
            done += 1
            if done % 50 == 0 or done == len(files):
                print(f"  [Mendeley RGB] {done}/{len(files)} videos ready", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-adl", action="store_true", help="Download all 19 ADL CSV subjects (~1.34 GB)")
    args = parser.parse_args()
    fetch_adl_kinematics(fetch_all=args.all_adl)
    fetch_mendeley_videos()
    print("All ADL kinematics and RGB stroke exercise videos downloaded successfully!", flush=True)
