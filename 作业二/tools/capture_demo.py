#!/usr/bin/env python3
"""Capture genuine CLI transcripts and demo results for the PDF report and README.

Runs every command live against the real vector database, renders image grids, and
verifies actual file placements after batch organization.

Usage (from repo root):
    python tools/capture_demo.py
"""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

RP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RP))
from scripts.evaluate import GROUND_TRUTH_24  # noqa: E402

OUT_LOGS = RP / "docs" / "logs"
OUT_FIGS = RP / "docs" / "figures"
for d in (OUT_LOGS, OUT_FIGS):
    d.mkdir(parents=True, exist_ok=True)

ENV = dict(os.environ)
ENV["PYTHONUNBUFFERED"] = "1"


def run_proc(argv):
    return subprocess.run(argv, cwd=str(RP), env=ENV, capture_output=True, text=True, timeout=1200)


def run_cmd(args, display_cmd=None):
    disp = display_cmd or ("python main.py " + " ".join(args))
    proc = run_proc([sys.executable, "main.py"] + args)
    body = proc.stdout
    if proc.returncode != 0:
        body += "\n[stderr]\n" + proc.stderr[-1500:]
    return f"$ {disp}\n{body.rstrip()}\n"


def save_log(name, sections):
    text = "\n".join(s.rstrip() for s in sections) + "\n"
    (OUT_LOGS / name).write_text(text, encoding="utf-8")
    print(f"Saved {OUT_LOGS / name} ({len(text.splitlines())} lines)", flush=True)


def find_pdf_by_arxiv(aid):
    matches = [p for p in (RP / "data" / "papers_raw").glob("*.pdf") if aid in p.name]
    assert matches, f"arxiv id {aid} not found"
    return matches[0]


def main():
    # 0. Reset default collections so full indexing transcripts are genuine fresh runs
    run_cmd(["reset", "--collection", "all"])

    # 1. Full indexing + stats
    p_log = run_cmd(["index_papers", "data/papers_raw"]).strip()
    i_log = run_cmd(["index_images", "data/images_coco128"]).strip()
    s_out = run_cmd(["stats"]).strip()
    save_log("01_indexing.log", [p_log, i_log, s_out])

    # 2. English paper search with snippets and pages
    save_log("02_search_paper_en.log", [
        run_cmd(["search_paper", "What is the core architecture of the Transformer?", "--top-k", "2"]).strip(),
        run_cmd(["search_paper", "Denoising diffusion probabilistic models for image synthesis", "--top-k", "2"]).strip(),
    ])

    # 3. Chinese semantic search + files-only mode
    save_log("03_search_paper_zh_files.log", [
        run_cmd(["search_paper", "Transformer 的核心架构是什么？", "--top-k", "2"]).strip(),
        run_cmd(["search_paper", "强化学习中的策略优化算法", "--files-only", "--top-k", "3"]).strip(),
    ])

    # 4. Single-file add_paper demo (non-descriptive filenames in an inbox)
    inbox = RP / "data" / "demo_inbox"
    if inbox.exists():
        shutil.rmtree(inbox)
    inbox.mkdir(parents=True)
    shutil.copy2(find_pdf_by_arxiv("1707.06347"), inbox / "incoming_01.pdf")
    shutil.copy2(find_pdf_by_arxiv("2006.11239"), inbox / "incoming_02.pdf")
    s1 = run_cmd(["add_paper", "data/demo_inbox/incoming_01.pdf", "--topics", "CV,NLP,RL,Generative"]).strip()
    s2 = run_cmd(["add_paper", "data/demo_inbox/incoming_02.pdf", "--topics", "CV,NLP,RL,Generative"]).strip()
    find_lines = "\n".join(sorted(p.as_posix() for p in inbox.rglob("*") if p.is_file()))
    save_log("04_add_paper.log", [
        s1, s2,
        f"$ find data/demo_inbox -type f | sort\n{find_lines}",
    ])

    # 5. Batch organize on 24 PDFs with non-descriptive filenames (proves content-based classification)
    messy = RP / "data" / "demo_messy"
    if messy.exists():
        shutil.rmtree(messy)
    messy.mkdir(parents=True)

    gt_items = []
    for topic, aids in GROUND_TRUTH_24.items():
        for aid in aids:
            gt_items.append({"arxiv_id": aid, "topic": topic, "src": str(find_pdf_by_arxiv(aid))})
    random.Random(42).shuffle(gt_items)
    mapping = []
    for i, it in enumerate(gt_items, 1):
        new_name = f"paper_{i:02d}.pdf"
        dst = messy / new_name
        shutil.copy2(it["src"], dst)
        mapping.append({"filename": new_name, "arxiv_id": it["arxiv_id"], "ground_truth_topic": it["topic"]})
    (OUT_LOGS / "demo_messy_groundtruth.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    org_out = run_cmd(
        ["organize_papers", "data/demo_messy", "--topics", "CV,NLP,Multimodal,Generative,RL,Embodied"]
    ).strip()
    save_log("05_organize_papers.log", [org_out])

    # Verify accuracy of actual file placements on disk using scripts/verify_organize.py
    verify_cmd = [
        sys.executable, "scripts/verify_organize.py",
        "--root", "data/demo_messy",
        "--ground-truth", "docs/logs/demo_messy_groundtruth.json",
    ]
    proc = run_proc(verify_cmd)
    lines = (proc.stdout or "").strip().splitlines()
    verify_lines = [ln for ln in lines if "moved_to=" in ln]
    acc_line = next((ln for ln in lines if ln.startswith("Accuracy:")), "")

    correct = sum(1 for ln in verify_lines if ln.endswith("[OK]"))
    total = len(verify_lines)
    summary = {
        "total": total, "correct": correct, "accuracy": round(correct / total, 4) if total else 0.0,
        "mapping": mapping, "verify_lines": verify_lines,
    }
    (RP / "docs" / "organize_demo_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    ls_lines = "\n".join(sorted(p.name for p in messy.iterdir()))
    save_log("06_organize_verify.log", [
        "$ ls -1 data/demo_messy\n" + ls_lines,
        "$ python scripts/verify_organize.py --root data/demo_messy --ground-truth docs/logs/demo_messy_groundtruth.json\n"
        + (proc.stdout or "").strip(),
    ])

    # 6. Image search queries with grids
    queries = [
        ("people_playing_frisbee", "a group of people playing frisbee"),
        ("pizza_food", "pizza with toppings on a table"),
        ("giraffes_field", "giraffes standing in a field"),
        ("bathroom_sink", "a bathroom with a sink and mirror"),
        ("baseball_player", "a baseball player holding a bat"),
        ("train_tracks", "a train on railway tracks"),
    ]
    img_results = {}
    for slug, q in queries:
        out_img = f"docs/figures/img_search_{slug}.png"
        proc = run_proc([sys.executable, "main.py", "search_image", q, "--top-k", "4", "--json"])
        arr = json.loads(proc.stdout)
        img_results[slug] = {"query": q, "results": arr}
        txt = run_cmd(["search_image", q, "--top-k", "4", "--save-grid", out_img]).strip()
        save_log(f"img_{slug}.log", [txt])
        print("grid generated:", out_img, flush=True)

    (OUT_LOGS / "image_search_results.json").write_text(
        json.dumps(img_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 7. Restore default DB paths to the original papers_raw filenames, then remove demo folders
    print("Restoring canonical index paths from data/papers_raw ...", flush=True)
    run_cmd(["index_papers", "data/papers_raw"])
    shutil.rmtree(inbox, ignore_errors=True)
    shutil.rmtree(messy, ignore_errors=True)
    print("Demo capture finished.", flush=True)


if __name__ == "__main__":
    main()
