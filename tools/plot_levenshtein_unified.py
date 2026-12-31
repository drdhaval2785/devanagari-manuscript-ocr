#!/usr/bin/env python3
"""
Unified Levenshtein Distance Heatmap Generator

Usage:
    python plot_levenshtein_unified.py MM_104
    python plot_levenshtein_unified.py MM_002
    python plot_levenshtein_unified.py AS_001
    python plot_levenshtein_unified.py AS_003
    python plot_levenshtein_unified.py --all

This script handles all manuscript types with their specific naming conventions
and page/folio structures through a configuration system.
"""

import json
import os
import sys
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict


# =============================================================================
# MANUSCRIPT CONFIGURATIONS
# =============================================================================

MS_CONFIG = {
    # --- MM manuscripts ---
    'MM_104': {
        'type': 'mm',
        'folio_order': ['1r', '1v', '2r', '2v', '3r', '3v', '4r', '4v', '5r', '5v'],
        'draft_dir': 'drafts',
        'draft_folio_map': {
            '1r': '1r.txt', '1v': '1v.txt', '2r': '2r.txt', '2v': '2v.txt',
            '3r': '3r.txt', '3v': '3v.txt', '4r': '4r.txt', '4v': '4v.txt',
            '5r': '5r.txt', '5v': '5v.txt',
        },
        'gt_key': 'page',
        'gt_line_key': 'n',
        'gt_text_key': 'text',
    },
    'MM_103': {
        'type': 'mm',
        'folio_order': ['1r', '1v', '2r', '2v', '3r', '3v', '4r', '4v', '5r', '5v', '6r', '6v', '7r', '7v', '8r', '8v', '9r', '9v', '10r', '10v', '11r', '11v', '12r', '12v', '13r', '13v', '14r', '14v', '15r', '15v', '16r', '16v', '17r', '17v', '18r', '18v', '19r', '19v', '20r', '20v', '21r', '21v', '22r', '22v', '23r', '23v', '24r', '24v', '25r', '25v', '26r', '26v', '27r', '27v', '28r', '28v', '29r', '29v', '30r', '30v', '31r', '31v', '32r', '32v', '33r', '33v', '34r', '34v', '35r', '35v', '36r', '36v', '37r', '37v', '38r', '38v', '39r', '39v', '40r', '40v', '41r', '41v', '42r', '42v', '43r', '43v', '44v'],
        'draft_dir': 'drafts',
        'draft_folio_map': {'1r': 'pg01.txt', '1v': 'pg02.txt', '2r': 'pg03.txt', '2v': 'pg04.txt', '3r': 'pg05.txt', '3v': 'pg06.txt', '4r': 'pg07.txt', '4v': 'pg08.txt', '5r': 'pg09.txt', '5v': 'pg10.txt', '6r': 'pg11.txt', '6v': 'pg12.txt', '7r': 'pg13.txt', '7v': 'pg14.txt', '8r': 'pg15.txt', '8v': 'pg16.txt', '9r': 'pg17.txt', '9v': 'pg18.txt', '10r': 'pg19.txt', '10v': 'pg20.txt', '11r': 'pg21.txt', '11v': 'pg22.txt', '12r': 'pg23.txt', '12v': 'pg24.txt', '13r': 'pg25.txt', '13v': 'pg26.txt', '14r': 'pg27.txt', '14v': 'pg28.txt', '15r': 'pg29.txt', '15v': 'pg30.txt', '16r': 'pg31.txt', '16v': 'pg32.txt', '17r': 'pg33.txt', '17v': 'pg34.txt', '18r': 'pg35.txt', '18v': 'pg36.txt', '19r': 'pg37.txt', '19v': 'pg38.txt', '20r': 'pg39.txt', '20v': 'pg40.txt', '21r': 'pg41.txt', '21v': 'pg42.txt', '22r': 'pg43.txt', '22v': 'pg44.txt', '23r': 'pg45.txt', '23v': 'pg46.txt', '24r': 'pg47.txt', '24v': 'pg48.txt', '25r': 'pg49.txt', '25v': 'pg50.txt', '26r': 'pg51.txt', '26v': 'pg52.txt', '27r': 'pg53.txt', '27v': 'pg54.txt', '28r': 'pg55.txt', '28v': 'pg56.txt', '29r': 'pg57.txt', '29v': 'pg58.txt', '30r': 'pg59.txt', '30v': 'pg60.txt', '31r': 'pg61.txt', '31v': 'pg62.txt', '32r': 'pg63.txt', '32v': 'pg64.txt', '33r': 'pg65.txt', '33v': 'pg66.txt', '34r': 'pg67.txt', '34v': 'pg68.txt', '35r': 'pg69.txt', '35v': 'pg70.txt', '36r': 'pg71.txt', '36v': 'pg72.txt', '37r': 'pg73.txt', '37v': 'pg74.txt', '38r': 'pg75.txt', '38v': 'pg76.txt', '39r': 'pg77.txt', '39v': 'pg78.txt', '40r': 'pg79.txt', '40v': 'pg80.txt', '41r': 'pg81.txt', '41v': 'pg82.txt', '42r': 'pg83.txt', '42v': 'pg84.txt', '43r': 'pg85.txt', '43v': 'pg86.txt', '44r': 'pg87.txt'},
        'gt_key': 'page',
        'gt_line_key': 'n',
        'gt_text_key': 'text',
    },
    'MM_002': {
        'type': 'mm',
        'folio_order': ['1v', '2r', '2v', '3r', '3v', '4r'],
        'draft_dir': 'drafts',
        'draft_folio_map': {
            '1v': 'pg02.txt', '2r': 'pg03.txt', '2v': 'pg04.txt',
            '3r': 'pg05.txt', '3v': 'pg06.txt', '4r': 'pg07.txt',
        },
        'gt_key': 'page',
        'gt_line_key': 'n',
        'gt_text_key': 'text',
    },

    # --- AS manuscripts ---
    'AS_001': {
        'type': 'as',
        'folio_order': ['pg01', 'pg02', 'pg03', 'pg04', 'pg05'],
        'draft_dir': 'drafts',
        'draft_folio_map': {
            'pg01': 'AS_001_p1.txt', 'pg02': 'AS_001_p2.txt',
            'pg03': 'AS_001_p3.txt', 'pg04': 'AS_001_p4.txt', 'pg05': 'AS_001_p5.txt',
        },
        'gt_key': 'page',
        'gt_line_key': 'n',
        'gt_text_key': 'text',
    },
    'AS_002': {
        'type': 'as',
        'folio_order': ['pg01', 'pg02', 'pg03', 'pg04', 'pg05'],
        'draft_dir': 'drafts',
        'draft_folio_map': {
            'pg01': 'AS_002_p1.txt', 'pg02': 'AS_002_p2.txt',
            'pg03': 'AS_002_p3.txt', 'pg04': 'AS_002_p4.txt', 'pg05': 'AS_002_p5.txt',
        },
        'gt_key': 'page',
        'gt_line_key': 'n',
        'gt_text_key': 'text',
    },
    'AS_003': {
        'type': 'as',
        'folio_order': ['1r', '1v', '2r', '2v', '3r'],
        'draft_dir': 'drafts',
        'draft_folio_map': {
            '1r': 'pg01.txt', '1v': 'pg02.txt', '2r': 'pg03.txt', '2v': 'pg04.txt', '3r': 'pg05.txt',
        },
        'gt_key': 'page',
        'gt_line_key': 'n',
        'gt_text_key': 'text',
    },
    'AS_004': {
        'type': 'as',
        'folio_order': ['1r', '1v', '2r', '2v', '3r'],
        'draft_dir': 'drafts',
        'draft_folio_map': {
            '1r': 'pg01.txt', '1v': 'pg02.txt', '2r': 'pg03.txt', '2v': 'pg04.txt', '3r': 'pg05.txt',
        },
        'gt_key': 'page',
        'gt_line_key': 'n',
        'gt_text_key': 'text',
    },
    'AS_005': {
        'type': 'as',
        'folio_order': ['1r', '1v', '2r', '2v', '3r'],
        'draft_dir': 'drafts',
        'draft_folio_map': {
            '1r': 'pg01.txt', '1v': 'pg02.txt', '2r': 'pg03.txt', '2v': 'pg04.txt', '3r': 'pg05.txt',
        },
        'gt_key': 'page',
        'gt_line_key': 'n',
        'gt_text_key': 'text',
    },
    'AS_006': {
        'type': 'as',
        'folio_order': ['1r', '1v', '2r', '2v', '3r'],
        'draft_dir': 'drafts',
        'draft_folio_map': {
            '1r': 'pg01.txt', '1v': 'pg02.txt', '2r': 'pg03.txt', '2v': 'pg04.txt', '3r': 'pg05.txt',
        },
        'gt_key': 'page',
        'gt_line_key': 'n',
        'gt_text_key': 'text',
    },
    'AS_007': {
        'type': 'as',
        'folio_order': ['1r', '1v', '2r', '2v', '3r'],
        'draft_dir': 'drafts',
        'draft_folio_map': {
            '1r': 'pg01.txt', '1v': 'pg02.txt', '2r': 'pg03.txt', '2v': 'pg04.txt', '3r': 'pg05.txt',
        },
        'gt_key': 'page',
        'gt_line_key': 'n',
        'gt_text_key': 'text',
    },
}

# Manuscript groups for --all
MS_GROUPS = {
    'mm': ['MM_104', 'MM_002'],
    'as': ['AS_001', 'AS_002', 'AS_003', 'AS_004', 'AS_005', 'AS_006', 'AS_007'],
    'all': ['MM_104', 'MM_002', 'AS_001', 'AS_002', 'AS_003', 'AS_004', 'AS_005', 'AS_006', 'AS_007'],
}


# =============================================================================
# CORE FUNCTIONS
# =============================================================================

def load_gt_lines(ms_id, config):
    """Load ground truth lines from gt_lines.jsonl."""
    gt_path = f'data/{ms_id}/gt_lines.jsonl'
    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"Ground truth not found: {gt_path}")

    with open(gt_path, 'r') as f:
        gt_lines = [json.loads(line) for line in f]

    folio_gt = defaultdict(list)
    gt_key = config.get('gt_key', 'page')
    line_key = config.get('gt_line_key', 'n')
    text_key = config.get('gt_text_key', 'text')

    for gl in gt_lines:
        folio_gt[gl[gt_key]].append((gl[line_key], gl[text_key]))
    for folio in folio_gt:
        folio_gt[folio].sort(key=lambda x: x[0])
    return folio_gt


def extract_predicted_text(ms_id, folio, config):
    """Extract model-predicted text from draft files."""
    draft_file = config['draft_folio_map'].get(folio)
    if not draft_file:
        return {}

    draft_path = f'data/{ms_id}/{config["draft_dir"]}/{draft_file}'
    if not os.path.exists(draft_path):
        return {}

    with open(draft_path, 'r', encoding='utf-8') as f:
        content = f.read()

    draft_lines = [l for l in content.strip().split('\n') if l.strip()]
    predicted = {}
    for i, line_text in enumerate(draft_lines):
        predicted[i + 1] = line_text
    return predicted


def levenshtein_distance(s1, s2):
    """Compute Levenshtein distance between two strings."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[len(s2)]


def normalize_distance(s1, s2):
    """Compute normalized Levenshtein distance (0-1)."""
    dist = levenshtein_distance(s1, s2)
    max_len = max(len(s1), len(s2))
    return dist / max_len if max_len > 0 else 0


def compute_distance_matrix(ms_id, folio, folio_gt, config):
    """Compute NxM normalized Levenshtein distance matrix."""
    gt_entries = folio_gt.get(folio, [])
    gt_texts = [t for n, t in gt_entries]
    gt_line_nums = [n for n, t in gt_entries]

    predicted = extract_predicted_text(ms_id, folio, config)
    predicted_line_nums = sorted(predicted.keys())

    N = len(predicted_line_nums)
    M = len(gt_texts)

    if N == 0 or M == 0:
        return None, None, None, None

    matrix = np.zeros((N, M))
    for i, line_img_num in enumerate(predicted_line_nums):
        predicted_text = predicted.get(line_img_num, '')
        for j in range(M):
            matrix[i][j] = normalize_distance(predicted_text, gt_texts[j])

    return matrix, predicted_line_nums, gt_line_nums, gt_texts


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def plot_distance_matrix(ms_id, folio, matrix, predicted_line_nums, gt_line_nums, gt_texts, output_dir):
    """Plot a heatmap of the Levenshtein distance matrix."""
    os.makedirs(output_dir, exist_ok=True)

    N, M = matrix.shape

    fig, ax = plt.subplots(figsize=(max(10, M * 1.2), max(8, N * 0.8)))

    im = ax.imshow(matrix, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=1,
                   interpolation='nearest')

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Normalized Levenshtein Distance', fontsize=12)
    cbar.ax.tick_params(labelsize=10)

    ax.set_xticks(range(M))
    ax.set_yticks(range(N))

    gt_labels = []
    for j, (gt_num, gt_text) in enumerate(zip(gt_line_nums, gt_texts)):
        truncated = gt_text[:40] + '...' if len(gt_text) > 40 else gt_text
        gt_labels.append(f'GT{gt_num}: {truncated}')
    ax.set_xticklabels(gt_labels, rotation=45, ha='right', fontsize=9)

    img_labels = [f'Img {n}' for n in predicted_line_nums]
    ax.set_yticklabels(img_labels, fontsize=10)

    for i in range(N):
        for j in range(M):
            color = 'white' if matrix[i, j] > 0.5 else 'black'
            ax.text(j, i, f'{matrix[i, j]:.3f}',
                    ha='center', va='center', color=color, fontsize=8, fontweight='bold')

    for i in range(min(N, M)):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1,
                                    fill=False, edgecolor='blue', linewidth=2))

    ax.set_xlabel('Ground Truth Lines', fontsize=12)
    ax.set_ylabel('Line Images', fontsize=12)
    ax.set_title(f'{ms_id} {folio}: Levenshtein Distance Matrix\n'
                 f'({N} images \u00d7 {M} GT lines)',
                 fontsize=14, fontweight='bold')

    plt.tight_layout()

    output_path = os.path.join(output_dir, f'{ms_id}_{folio}_levenshtein_heatmap.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return output_path


def plot_combined_heatmaps(ms_id, folios_data, config, output_dir):
    """Create a combined plot with all pages."""
    os.makedirs(output_dir, exist_ok=True)

    folio_order = config['folio_order']
    valid_folios = [f for f in folio_order if f in folios_data]
    n_folios = len(valid_folios)

    if n_folios == 0:
        return None

    cols = min(3, n_folios)
    rows = (n_folios + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    if n_folios == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for idx, folio in enumerate(valid_folios):
        ax = axes[idx]
        data = folios_data[folio]
        matrix = data['matrix']
        predicted_line_nums = data['predicted_line_nums']
        gt_line_nums = data['gt_line_nums']

        N, M = matrix.shape

        im = ax.imshow(matrix, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=1)
        ax.set_xticks(range(M))
        ax.set_yticks(range(N))
        ax.set_xticklabels([f'GT{n}' for n in gt_line_nums], fontsize=7, rotation=45)
        ax.set_yticklabels([f'I{n}' for n in predicted_line_nums], fontsize=7)
        ax.set_title(f'{folio} ({N}\u00d7{M})', fontsize=9)

        for i in range(N):
            for j in range(M):
                color = 'white' if matrix[i, j] > 0.5 else 'black'
                ax.text(j, i, f'{matrix[i, j]:.2f}',
                        ha='center', va='center', color=color, fontsize=6)

    for idx in range(n_folios, len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle(f'{ms_id}: Levenshtein Distance Matrices for All Pages', fontsize=16, fontweight='bold')
    plt.tight_layout()

    output_path = os.path.join(output_dir, f'{ms_id}_all_pages_levenshtein.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return output_path


def plot_distance_distribution(ms_id, folios_data, output_dir):
    """Plot distribution of distances across all pages."""
    os.makedirs(output_dir, exist_ok=True)

    all_distances = []
    diagonal_distances = []
    off_diagonal_distances = []

    for folio, data in folios_data.items():
        matrix = data['matrix']
        N, M = matrix.shape

        all_distances.extend(matrix.flatten())
        for i in range(min(N, M)):
            diagonal_distances.append(matrix[i, i])
        for i in range(N):
            for j in range(M):
                if i != j:
                    off_diagonal_distances.append(matrix[i, j])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].hist(all_distances, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0].set_xlabel('Normalized Levenshtein Distance')
    axes[0].set_ylabel('Count')
    axes[0].set_title(f'All Distances (n={len(all_distances)})')
    axes[0].axvline(np.mean(all_distances), color='red', linestyle='--',
                    label=f'Mean: {np.mean(all_distances):.3f}')
    axes[0].legend()

    axes[1].hist(diagonal_distances, bins=20, edgecolor='black', alpha=0.7, color='green')
    axes[1].set_xlabel('Normalized Levenshtein Distance')
    axes[1].set_ylabel('Count')
    axes[1].set_title(f'Diagonal Distances (n={len(diagonal_distances)})')
    axes[1].axvline(np.mean(diagonal_distances), color='red', linestyle='--',
                    label=f'Mean: {np.mean(diagonal_distances):.3f}')
    axes[1].legend()

    axes[2].hist(off_diagonal_distances, bins=30, edgecolor='black', alpha=0.7, color='orange')
    axes[2].set_xlabel('Normalized Levenshtein Distance')
    axes[2].set_ylabel('Count')
    axes[2].set_title(f'Off-Diagonal Distances (n={len(off_diagonal_distances)})')
    axes[2].axvline(np.mean(off_diagonal_distances), color='red', linestyle='--',
                    label=f'Mean: {np.mean(off_diagonal_distances):.3f}')
    axes[2].legend()

    plt.suptitle(f'{ms_id}: Levenshtein Distance Distributions', fontsize=14, fontweight='bold')
    plt.tight_layout()

    output_path = os.path.join(output_dir, f'{ms_id}_distance_distributions.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return output_path


# =============================================================================
# MAIN PROCESSING
# =============================================================================

def process_manuscript(ms_id, output_base='logs'):
    """Process a single manuscript."""
    if ms_id not in MS_CONFIG:
        print(f"  [ERROR] No config for {ms_id}")
        return False

    config = MS_CONFIG[ms_id]
    output_dir = f'{output_base}/levenshtein_plots_{ms_id.lower()}'

    print(f"\n{'='*60}")
    print(f"Processing {ms_id}")
    print(f"{'='*60}")

    try:
        print("  Loading ground truth...")
        folio_gt = load_gt_lines(ms_id, config)

        folios_data = {}

        print("  Computing distance matrices...")
        for folio in config['folio_order']:
            matrix, predicted_line_nums, gt_line_nums, gt_texts = compute_distance_matrix(
                ms_id, folio, folio_gt, config
            )
            if matrix is not None:
                folios_data[folio] = {
                    'matrix': matrix,
                    'predicted_line_nums': predicted_line_nums,
                    'gt_line_nums': gt_line_nums,
                    'gt_texts': gt_texts
                }
                print(f"    {folio}: {matrix.shape[0]}\u00d7{matrix.shape[1]}")
            else:
                print(f"    {folio}: SKIPPED (no data)")

        if not folios_data:
            print(f"  [WARNING] No data for {ms_id}")
            return False

        print("  Generating plots...")

        for folio, data in folios_data.items():
            path = plot_distance_matrix(
                ms_id, folio, data['matrix'], data['predicted_line_nums'],
                data['gt_line_nums'], data['gt_texts'], output_dir
            )
            print(f"    Saved: {path}")

        path = plot_combined_heatmaps(ms_id, folios_data, config, output_dir)
        print(f"    Saved: {path}")

        path = plot_distance_distribution(ms_id, folios_data, output_dir)
        print(f"    Saved: {path}")

        print(f"\n  Done! Plots saved to {output_dir}/")
        return True

    except Exception as e:
        print(f"  [ERROR] {ms_id}: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Generate Levenshtein distance heatmaps for manuscript OCR evaluation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  %(prog)s MM_104                    # Process single manuscript\n"
            "  %(prog)s MM_002 AS_001 AS_003      # Process multiple\n"
            "  %(prog)s --group mm                # Process all MM manuscripts\n"
            "  %(prog)s --group as                # Process all AS manuscripts\n"
            "  %(prog)s --all                     # Process all manuscripts\n"
            "  %(prog)s --list                    # List available manuscripts\n\n"
            "Available manuscripts: " + ', '.join(sorted(MS_CONFIG.keys()))
        ),
    )

    parser.add_argument('manuscripts', nargs='*', help='Manuscript IDs to process')
    parser.add_argument('--group', choices=['mm', 'as', 'all'], help='Process a group')
    parser.add_argument('--all', action='store_true', help='Process all manuscripts')
    parser.add_argument('--list', action='store_true', help='List available manuscripts and exit')
    parser.add_argument('--output', default='logs', help='Base output directory (default: logs)')

    args = parser.parse_args()

    if args.list:
        print("Available manuscripts:")
        for ms_id in sorted(MS_CONFIG.keys()):
            config = MS_CONFIG[ms_id]
            folios = config['folio_order']
            print(f"  {ms_id}: {len(folios)} folios/pages ({', '.join(folios)})")
        print("\nGroups:")
        for group, ms_list in MS_GROUPS.items():
            print(f"  {group}: {', '.join(ms_list)}")
        return 0

    # Determine manuscripts to process
    to_process = []

    if args.all or args.group == 'all':
        to_process = MS_GROUPS['all']
    elif args.group:
        to_process = MS_GROUPS[args.group]
    else:
        to_process = args.manuscripts

    if not to_process:
        parser.error("No manuscripts specified. Use --all, --group, or provide manuscript IDs.")

    # Validate
    invalid = [m for m in to_process if m not in MS_CONFIG]
    if invalid:
        parser.error(f"Unknown manuscript(s): {', '.join(invalid)}")

    print(f"Processing {len(to_process)} manuscript(s): {', '.join(to_process)}")

    success = 0
    failed = 0

    for ms_id in to_process:
        if process_manuscript(ms_id, args.output):
            success += 1
        else:
            failed += 1

    print(f"\n{'='*60}")
    print(f"SUMMARY: {success} succeeded, {failed} failed")
    print(f"{'='*60}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())