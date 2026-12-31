#!/usr/bin/env python3
"""
Remove badly aligned line images from train/val/test splits based on Levenshtein analysis.
"""
import json
import os
import shutil
from pathlib import Path

# Load the combined Levenshtein summary
with open('logs/levenshtein_summary_all.json', encoding='utf-8') as f:
    summary = json.load(f)

# Manuscript-specific GT-page -> line-image-prefix mapping functions
def get_prefix_map(ms):
    """Return dict mapping GT page -> line image prefix for a manuscript."""
    rows = [json.loads(l) for l in open(f'data/{ms}/gt_lines.jsonl') if l.strip()]
    
    # MM_002 still uses folio names as page and line-image prefix.
    if ms == 'MM_002':
        seen = {}
        for r in rows:
            if r['page'] not in seen:
                seen[r['page']] = r['page']
        return seen

    # Every other manuscript (including regenerated MM_101/MM_104) uses the GT page image stem.
    seen = {}
    for r in rows:
        if r['page'] not in seen:
            seen[r['page']] = Path(r['image']).stem  # e.g., 000644_00001_1.jpg -> 000644_00001_1
    return seen

# Load split mapping for each manuscript
def get_split_map(ms):
    """Return dict mapping line image prefix -> split (train/val/test)."""
    split_map = {}
    
    # First try split_pages.tsv
    split_file = f'data/{ms}/split_pages.tsv'
    if os.path.exists(split_file):
        with open(split_file) as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    # Key in split file may have .jpg suffix
                    key = parts[0].replace('.jpg', '')
                    split_map[key] = parts[1]
    
    # If split_map is empty, infer from line image locations
    if not split_map:
        for split in ['train', 'val', 'test']:
            d = f'data/{ms}/lines_seg_torch/{split}'
            if os.path.exists(d):
                for f in os.listdir(d):
                    if f.endswith('.png'):
                        # Extract prefix (everything before last _NN)
                        stem = f[:-4]
                        parts = stem.split('_')
                        if len(parts) >= 2 and parts[-1].isdigit():
                            prefix = '_'.join(parts[:-1])
                            split_map[prefix] = split
    return split_map

# Main cleaning
total_removed = {'train': 0, 'val': 0, 'test': 0}
backup_dir = Path('data/_bad_lines_backup')
if backup_dir.exists():
    shutil.rmtree(backup_dir)
backup_dir.mkdir(exist_ok=True)

for m in summary['manuscripts']:
    ms = m['manuscript']
    prefix_map = get_prefix_map(ms)
    split_map = get_split_map(ms)
    
    print(f"\n=== {ms} ===")
    print(f"  Prefix map entries: {len(prefix_map)}")
    print(f"  Split map entries: {len(split_map)}")
    
    # Track which files to remove per split
    to_remove = {'train': [], 'val': [], 'test': []}
    
    for bp in m['bad_pairs']:
        gt_page = bp['page']
        gt_line = bp['gt_line']
        
        prefix = prefix_map.get(gt_page)
        if not prefix:
            print(f"  WARNING: No prefix for GT page {gt_page}")
            continue
        
        # Line image filename: prefix_NN.png (NN = gt_line, zero-padded)
        line_file = f"{prefix}_{gt_line:02d}.png"
        gt_file = f"{prefix}_{gt_line:02d}.gt.txt"
        
        split = split_map.get(prefix)
        if split not in to_remove:
            print(f"  WARNING: Prefix {prefix} not in split map (page {gt_page}, line {gt_line})")
            continue
        
        to_remove[split].append((line_file, gt_file, prefix, gt_line))
    
    # Actually remove files
    for split in ['train', 'val', 'test']:
        files = to_remove[split]
        if not files:
            continue
        
        src_dir = Path(f'data/{ms}/lines_seg_torch/{split}')
        dst_dir = backup_dir / ms / split
        dst_dir.mkdir(parents=True, exist_ok=True)
        
        moved = 0
        for line_file, gt_file, prefix, gt_line in files:
            src_line = src_dir / line_file
            src_gt = src_dir / gt_file
            dst_line = dst_dir / line_file
            dst_gt = dst_dir / gt_file
            
            if src_line.exists():
                shutil.move(str(src_line), str(dst_line))
                moved += 1
            if src_gt.exists():
                shutil.move(str(src_gt), str(dst_gt))
        
        total_removed[split] += moved
        print(f"  {split}: moved {moved}/{len(files)} line pairs to backup")

print("\n=== SUMMARY ===")
for split, count in total_removed.items():
    print(f"  {split}: {count} line images removed")
print(f"  Total: {sum(total_removed.values())}")
print(f"\nBacked up to: {backup_dir}")

# Regenerate list files from remaining line images
print("\nRegenerating list files...")
for ms in [m['manuscript'] for m in summary['manuscripts']]:
    for split in ['train', 'val', 'test']:
        d = f'data/{ms}/lines_seg_torch/{split}'
        if os.path.exists(d):
            pngs = sorted([f[:-4] for f in os.listdir(d) if f.endswith('.png')])
            list_file = f'data/{ms}/{split}_seg_torch.txt'
            with open(list_file, 'w') as f:
                f.write('\n'.join(pngs) + '\n')
            print(f'  {ms}/{split}_seg_torch.txt: {len(pngs)} entries')

print("\nDone!")
