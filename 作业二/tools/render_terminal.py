#!/usr/bin/env python3
"""Render captured real CLI logs into crisp terminal-style PNG screenshots.

Uses real monospace ASCII cells + CJK full-width cells so Chinese and English align cleanly.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = REPO_ROOT / "docs" / "logs"
FIG_DIR = REPO_ROOT / "docs" / "figures"


def char_w(ch: str) -> int:
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def line_cols(s: str) -> int:
    return sum(char_w(c) for c in s)


def wrap_cols(text: str, max_cols: int):
    """Wrap a single logical line at column width max_cols with hanging indent."""
    if line_cols(text) <= max_cols:
        return [text]
    m = re.match(r"^(\s*)(.*)$", text)
    indent_str = m.group(1) + "    " if m.group(2) else "    "
    cont_cols = max_cols - len(indent_str)
    out = []
    cur = ""
    cur_w = 0
    limit = max_cols
    for ch in text:
        w = char_w(ch)
        if cur_w + w > limit:
            out.append(cur)
            cur = indent_str + ch
            cur_w = line_cols(indent_str) + w
            limit = max_cols
        else:
            cur += ch
            cur_w += w
    if cur:
        out.append(cur)
    return out


def load_fonts(size=19):
    ascii_path = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
    bold_ascii_path = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
    cjk_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    f_ascii = ImageFont.truetype(ascii_path, size)
    f_bold = ImageFont.truetype(bold_ascii_path, size)
    f_cjk = ImageFont.truetype(cjk_path, size)
    return f_ascii, f_bold, f_cjk


def render_log(log_path: Path, out_path: Path, max_cols=104, font_size=19, title="bash — Local-Multimodal-AI-Agent",
               slice_range=None):
    f_ascii, f_bold, f_cjk = load_fonts(font_size)
    cell_w = f_ascii.getlength("M")
    line_h = int(font_size * 1.55)

    raw_lines = log_path.read_text(encoding="utf-8").rstrip().splitlines()
    if slice_range == "before_summary":
        cut = next((i for i, ln in enumerate(raw_lines) if "Summary:" in ln), len(raw_lines))
        raw_lines = raw_lines[:cut]
    elif slice_range == "from_summary":
        cut = next((i for i, ln in enumerate(raw_lines) if "Summary:" in ln), 0)
        raw_lines = ["$ python main.py organize_papers data/demo_messy  (summary & tree)"] + raw_lines[cut:]
    # Trim trailing empty lines
    # Normalize a few math glyphs that lack coverage in the terminal CJK/mono font pair
    glyph_fix = str.maketrans({"∗": "*", "₀": "0", "−": "-"})
    lines = []
    for ln in raw_lines:
        ln = ln.translate(glyph_fix)
        lines.extend(wrap_cols(ln.rstrip(), max_cols) if ln.strip() else [""])

    pad_x, pad_y = 24, 22
    titlebar_h = 44
    width = int(max_cols * cell_w + 2 * pad_x)
    height = int(titlebar_h + 2 * pad_y + len(lines) * line_h)

    im = Image.new("RGB", (width, height), (30, 31, 42))
    draw = ImageDraw.Draw(im)
    # Title bar
    draw.rectangle([0, 0, width, titlebar_h], fill=(55, 57, 68))
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        cx = 22 + i * 24
        draw.ellipse([cx - 7, 14, cx + 7, 28], fill=c)
    draw.text((width // 2 - int(draw.textlength(title, font=f_ascii) // 2), 12), title, fill=(210, 212, 220), font=f_ascii)

    def draw_text_line(y, text, color, bold=False):
        x = pad_x
        font = f_bold if bold else f_ascii
        for ch in text:
            if ord(ch) < 128:
                draw.text((x, y), ch, fill=color, font=font)
                x += cell_w
            else:
                draw.text((x, y), ch, fill=color, font=f_cjk)
                x += cell_w * char_w(ch)

    y = titlebar_h + pad_y
    for ln in lines:
        color = (228, 230, 235)
        bold = False
        if ln.startswith("$ "):
            color = (118, 235, 145)
            bold = True
        elif " <-- BEST" in ln or ln.startswith("Organized directory"):
            color = (130, 220, 255)
            bold = True
        elif ln.startswith("  ") and "confidence=" in ln and "BEST" in ln:
            color = (255, 220, 120)
        elif ln.startswith("["):
            color = (245, 245, 250)
            bold = True
        draw_text_line(y, ln, color, bold)
        y += line_h

    # Rounded outer border
    draw.rectangle([0, 0, width - 1, height - 1], outline=(90, 93, 108), width=2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)
    print(f"Rendered {out_path.name}: {width}x{height} ({len(lines)} lines)")


def main():
    mapping = [
        ("01_indexing.log", "term_01_indexing.png", 104, 18, None),
        ("02_search_paper_en.log", "term_02_search_en.png", 104, 19, None),
        ("03_search_paper_zh_files.log", "term_03_search_zh_files.png", 104, 19, None),
        ("04_add_paper.log", "term_04_add_paper.png", 104, 18, None),
        ("05_organize_papers.log", "term_05_organize.png", 104, 18, "before_summary"),
        ("05_organize_papers.log", "term_05b_organize_tree.png", 88, 19, "from_summary"),
        ("06_organize_verify.log", "term_06_organize_verify.png", 104, 18, None),
    ]
    for log_name, png_name, mc, fs, sr in mapping:
        p = LOG_DIR / log_name
        if p.exists():
            render_log(p, FIG_DIR / png_name, max_cols=mc, font_size=fs, slice_range=sr)
        else:
            print("missing log:", log_name)


if __name__ == "__main__":
    main()
