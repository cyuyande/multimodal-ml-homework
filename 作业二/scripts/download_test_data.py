#!/usr/bin/env python3
"""Download the reference datasets for Local Multimodal AI Agent.

- 50 arXiv papers listed in Experiment2.md (papers_manifest.json)
- COCO128 image dataset (128 images, images only)

Usage:
    python scripts/download_test_data.py
    python scripts/download_test_data.py --papers-dir data/papers_raw --images-dir data/images_coco128
"""
import argparse
import json
import shutil
import subprocess
import re
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

HEADERS = {"User-Agent": "LocalMultimodalAIAgent/1.0 (educational course project)"}
COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"


def safe_stem(title: str, arxiv_id: str) -> str:
    s = re.sub(r"[^\w\- ]+", "", title).strip()
    s = re.sub(r"\s+", "_", s)[:72]
    return f"{s}_{arxiv_id}"


def download_one_paper(item: dict, out_dir: Path) -> dict:
    fname = safe_stem(item["title"], item["arxiv_id"]) + ".pdf"
    dest = out_dir / fname
    result = dict(item, filename=fname, path=str(dest), ok=False)
    if dest.exists() and dest.stat().st_size > 10000:
        with dest.open("rb") as f:
            if f.read(4) == b"%PDF":
                result["ok"] = True
                result["cached"] = True
                return result
    for attempt in range(4):
        try:
            resp = requests.get(item["url"], headers=HEADERS, timeout=60, allow_redirects=True)
            if resp.status_code == 200 and resp.content[:4] == b"%PDF":
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(resp.content)
                tmp.replace(dest)
                result["ok"] = True
                result["size_mb"] = round(len(resp.content) / 1024 / 1024, 2)
                return result
            result["error"] = f"HTTP {resp.status_code}, not a PDF"
            if resp.status_code == 404:
                return result
        except Exception as exc:
            result["error"] = str(exc)
        time.sleep(2.0 * (attempt + 1))
    return result


def download_coco128(images_dir: Path) -> dict:
    images_dir.mkdir(parents=True, exist_ok=True)
    existing = list(images_dir.glob("*.jpg"))
    if len(existing) >= 128:
        return {"ok": True, "count": len(existing), "dir": str(images_dir), "cached": True}
    with tempfile.TemporaryDirectory() as tmpdir:
        zip_path = Path(tmpdir) / "coco128.zip"
        with requests.get(COCO128_URL, headers=HEADERS, stream=True, timeout=60) as r:
            r.raise_for_status()
            with zip_path.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
        count = 0
        with zipfile.ZipFile(zip_path) as zf:
            for name in zf.namelist():
                if name.startswith("coco128/images/train2017/") and name.lower().endswith(".jpg"):
                    target = images_dir / Path(name).name
                    with zf.open(name) as src, target.open("wb") as dst:
                        dst.write(src.read())
                    count += 1
    return {"ok": count > 0, "count": count, "dir": str(images_dir)}


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Download reference papers and COCO128 images")
    ap.add_argument("--papers-dir", default=str(root / "data" / "papers_raw"))
    ap.add_argument("--images-dir", default=str(root / "data" / "images_coco128"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    manifest_path = Path(__file__).resolve().parent / "papers_manifest.json"
    items = json.loads(manifest_path.read_text(encoding="utf-8"))
    papers_dir = Path(args.papers_dir)
    papers_dir.mkdir(parents=True, exist_ok=True)

    if shutil.which("aria2c"):
        # Fast multi-connection download path when aria2c is available (avoids per-connection throttling)
        pending = []
        for it in items:
            fn = safe_stem(it["title"], it["arxiv_id"]) + ".pdf"
            dest = papers_dir / fn
            ok = dest.exists() and dest.stat().st_size > 10000 and dest.open("rb").read(4) == b"%PDF"
            if not ok:
                pending.append(it)
        print(f"Using aria2c for {len(pending)} pending papers ({len(items)-len(pending)} already cached)...")
        if pending:
            lst = papers_dir / "aria2_input.txt"
            blocks = []
            for it in pending:
                fn = safe_stem(it["title"], it["arxiv_id"]) + ".pdf"
                blocks.append(it["url"] + "\n  dir=" + str(papers_dir.resolve()) + "\n  out=" + fn + "\n")
            lst.write_text("\n".join(blocks), encoding="utf-8")
            subprocess.run([
                "aria2c", "-i", str(lst), "-j", "4", "-x", "16", "-s", "16", "-k", "2M",
                "--file-allocation=none", "--summary-interval=0", "--max-tries=5", "--retry-wait=3",
                "--user-agent=AcademicPaperDownloader/1.0",
            ], check=False)
            if lst.exists(): lst.unlink()

    print(f"Checking / downloading {len(items)} papers into {papers_dir} (workers={args.workers})...")
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(download_one_paper, it, papers_dir): it for it in items}
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            status = "OK" if res["ok"] else f"FAIL ({res.get('error')})"
            print(f"[{len(results):02d}/{len(items)}] {res['filename']}: {status}", flush=True)

    results.sort(key=lambda r: r["id"])
    ok_count = sum(1 for r in results if r["ok"])
    (papers_dir / "download_report.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Papers completed: {ok_count}/{len(items)}")

    print("Downloading COCO128 images...")
    coco_res = download_coco128(Path(args.images_dir))
    print(f"COCO128: {coco_res}")


if __name__ == "__main__":
    main()
