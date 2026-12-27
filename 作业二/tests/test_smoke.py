#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lightweight end-to-end smoke test for all 6 required CLI commands.

Creates tiny synthetic PDFs and images in a temporary directory so the test
runs in ~30 seconds without downloading the full dataset.

Usage:
    python tests/test_smoke.py --text-model sentence-transformers/all-MiniLM-L6-v2
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

import fitz
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import main as cli  # noqa: E402


def make_pdf(path: Path, title: str, body: str):
    doc = fitz.open()
    for pg in range(2):
        page = doc.new_page()
        text = f"{title}\n\nAbstract\n{body}\n\nSection {pg + 1}\n{body}" * 3
        page.insert_text((40, 50), text[:3800], fontsize=10)
    doc.save(str(path))
    doc.close()


def make_images(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    specs = [
        ("red_apple.jpg", (220, 30, 30), (255, 255, 255)),
        ("blue_ocean.jpg", (20, 80, 220), (255, 255, 255)),
        ("green_forest.jpg", (30, 160, 60), (20, 60, 20)),
        ("yellow_sun.jpg", (250, 210, 20), (80, 60, 0)),
    ]
    for name, bg, fg in specs:
        im = Image.new("RGB", (224, 224), bg)
        dr = ImageDraw.Draw(im)
        dr.ellipse((50, 50, 170, 170), fill=fg)
        im.save(d / name)


def run_cli(args, env_overrides=None):
    print("\n$ python main.py " + " ".join(args))
    sys.stdout.flush()
    code = cli.main(args)
    assert code == 0, f"Command failed: {args}"


def main():
    from src.config import DEFAULT_CLIP_MODEL, DEFAULT_TEXT_MODEL

    ap = argparse.ArgumentParser()
    ap.add_argument("--text-model", default=DEFAULT_TEXT_MODEL)
    ap.add_argument("--clip-model", default=DEFAULT_CLIP_MODEL)
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="agent_smoke_"))
    db = str(tmp / "db")
    common = ["--db-dir", db, "--device", "cpu"]
    text_common = ["--text-model", args.text_model] + common
    try:
        lib = tmp / "papers"
        lib.mkdir(parents=True)
        make_pdf(lib / "attention_nlp.pdf", "Self-Attention Language Model",
                 "We propose a neural network architecture based on self-attention mechanisms for machine translation and natural language processing.")
        make_pdf(lib / "diffusion_gen.pdf", "Denoising Diffusion Models",
                 "We study generative models that synthesize images by reversing a Gaussian noise diffusion process and score matching.")

        run_cli(["index_papers", str(lib)] + text_common)
        run_cli(["search_paper", "What is self-attention for machine translation?", "--top-k", "1"] + text_common)
        run_cli(["search_paper", "diffusion image synthesis", "--files-only"] + text_common)

        messy = tmp / "messy"
        messy.mkdir()
        make_pdf(messy / "paper_a.pdf", "Proximal Policy Optimization",
                 "We introduce a reinforcement learning policy gradient algorithm maximizing reward with clipped objective functions.")
        make_pdf(messy / "paper_b.pdf", "Generative Adversarial Networks",
                 "A generative adversarial network trains a generator and discriminator to synthesize realistic images.")

        run_cli(["add_paper", str(messy / "paper_a.pdf"), "--topics", "Generative,RL"] + text_common)
        assert (messy / "RL" / "paper_a.pdf").exists(), "add_paper did not move RL paper"

        run_cli(["organize_papers", str(messy), "--topics", "Generative,RL"] + text_common)
        assert (messy / "Generative" / "paper_b.pdf").exists(), "organize_papers did not organize paper_b"

        imgs = tmp / "images"
        make_images(imgs)
        run_cli(["index_images", str(imgs), "--clip-model", args.clip_model] + common)
        run_cli(["search_image", "a blue circle", "--top-k", "2",
                 "--clip-model", args.clip_model] + common)

        run_cli(["stats", "--db-dir", db])
        print("\n[SMOKE TEST PASSED] All 6 core commands work correctly.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
