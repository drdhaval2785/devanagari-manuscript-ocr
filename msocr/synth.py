"""Synthetic Sharada line generation for pretraining OCR models."""
import json
import random
import re
import unicodedata
import subprocess
from pathlib import Path
from typing import List, Tuple
import indic_transliteration.sanscript as sanscript
from indic_transliteration.sanscript import transliterate

from .lm import lexica_lines, slp_to_deva
from .aksara import aksharas
from .config import DATA

# Configuration
SYNTH_DIR = DATA / "synth" / "sharada_v1"
TEXT_DIR = SYNTH_DIR / "text"
LINES_DIR = SYNTH_DIR / "lines"
FONT_PATH = Path("data/fonts/SatisarSharada-SVG.ttf")

def get_pramana_sentences(path: Path = Path("../sanskrit_spacer/data/interim/sentences.jsonl")) -> List[str]:
    """Extract Sanskrit sentences from the Pramāṇa dataset."""
    sentences = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("slp"):
                deva = slp_to_deva(d["slp"])
                if len(deva) >= 4 and all(ord(c) >= 0x0900 and ord(c) <= 0x097f for c in deva.replace(' ', '').replace('।', '').replace('॥', '')):
                    sentences.append(deva.replace(' ', ''))
    return sentences

def clean_text(text: str) -> str:
    """Normalize Devanagari text for the model alphabet."""
    allowed_chars = set("ंःअआइईउऊऋएऐओकखगघङचछजञटठडढणतथदधनपफबभमयरलवशषसहऽािीुूृॄेैोौ्।॥१२३४५६७९ॐ०८‍-^ळ")
    return "".join(c for c in unicodedata.normalize("NFC", text) if c in allowed_chars or c.isspace())

def chunk_text(text: str, target_aksharas: int = 25) -> List[str]:
    """Split text into chunks of ~25 akṣaras."""
    units = aksharas(text)
    chunks = []
    current_chunk = []
    current_len = 0
    
    for u in units:
        current_chunk.append(u)
        current_len += 1
        if current_len >= target_aksharas:
            chunks.append("".join(current_chunk))
            current_chunk = []
            current_len = 0
    if current_chunk:
        chunks.append("".join(current_chunk))
    return chunks

def generate_text_corpus():
    """Ingest sources and create synthetic text lines."""
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    
    lexica_txt, lexica_files = lexica_lines()
    pramana_txt = get_pramana_sentences()
    
    all_lines = lexica_txt + pramana_txt
    random.shuffle(all_lines)
    
    split_idx = int(len(all_lines) * 0.9)
    train_lines = all_lines[:split_idx]
    val_lines = all_lines[split_idx:]
    
    for split, lines in [("train", train_lines), ("val", val_lines)]:
        with (TEXT_DIR / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for line in lines:
                cleaned = clean_text(line)
                chunks = chunk_text(cleaned)
                for chunk in chunks:
                    if len(chunk) < 5: continue
                    record = {
                        "text_deva": chunk,
                        "text_sharada": transliterate(chunk, 'devanagari', 'sharada')
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Generated text corpus in {TEXT_DIR}")

def render_sharada_line(text_sharada: str, output_path: Path):
    """Render a Sharada string to a PNG file using hb-view."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        '/opt/homebrew/bin/hb-view',
        str(FONT_PATH),
        '--font-size=48',
        '--output-file', str(output_path),
        text_sharada
    ], check=True)

def generate_line_images(split: str, limit: int = None):
    """Render text lines to PNG images."""
    split_dir = LINES_DIR / split
    split_dir.mkdir(parents=True, exist_ok=True)
    
    with (TEXT_DIR / f"{split}.jsonl").open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit: break
            record = json.loads(line)
            img_path = split_dir / f"{i:06d}.png"
            try:
                render_sharada_line(record["text_sharada"], img_path)
                with img_path.with_suffix(".gt.txt").open("w", encoding="utf-8") as gt:
                    gt.write(record["text_deva"])
            except Exception as e:
                print(f"Error rendering line {i}: {e}")
    print(f"Rendered line images in {split_dir}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "corpus":
        generate_text_corpus()
    elif len(sys.argv) > 1 and sys.argv[1] == "render":
        limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
        generate_line_images(sys.argv[2], limit)
