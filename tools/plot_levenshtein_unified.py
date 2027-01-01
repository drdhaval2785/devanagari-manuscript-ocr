#!/usr/bin/env python3
"""
Unified Levenshtein Distance Heatmap Generator

Usage:
    python plot_levenshtein_unified.py MM_104
    python plot_levenshtein_unified.py MM_002
    python plot_levenshtein_unified.py AS_001
    python plot_levenshtein_unified.py AS_003
    python plot_levenshtein_unified.py RTJ_5291
    python plot_levenshtein_unified.py --all

RTJ_5291 is a 'paired_lines' manuscript: the plot uses the ``distance`` field
already recorded in data/RTJ_5291/paired_lines.jsonl (normalized Levenshtein
distance of each accepted T2-chunk / PRED-row pair) instead of recomputing an
N x M matrix from drafts and gt_lines.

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

# Enable per-glyph fallback so Devanagari labels render instead of showing warning boxes.
_FONT_FAMILIES = ['DejaVu Sans']
_DEV_FONTS = [
    '/System/Library/Fonts/Supplemental/Devanagari Sangam MN.ttc',
    '/System/Library/Fonts/Kohinoor.ttc',
    '/System/Library/Fonts/Supplemental/DevanagariMT.ttc',
]
from matplotlib import font_manager as _fm
_have_dev = False
for _fp in _DEV_FONTS:
    if os.path.exists(_fp):
        try:
            _fm.fontManager.addfont(_fp)
            _name = _fm.FontProperties(fname=_fp).get_name()
            if _name not in _FONT_FAMILIES:
                _FONT_FAMILIES.append(_name)
            _have_dev = True
            break
        except Exception:
            pass
plt.rcParams['font.family'] = _FONT_FAMILIES
from collections import defaultdict


# =============================================================================
# MANUSCRIPT CONFIGURATIONS
# =============================================================================

MS_CONFIG = {
    # --- MM manuscripts ---
    'MM_104': {
        'type': 'mm',
        'folio_order': ['pg02', 'pg03', 'pg04', 'pg05', 'pg06', 'pg07', 'pg08', 'pg09', 'pg10', 'pg11'],
        'draft_dir': 'drafts',
        'draft_folio_map': {
            'pg02': 'pg02.txt', 'pg03': 'pg03.txt', 'pg04': 'pg04.txt', 'pg05': 'pg05.txt',
            'pg06': 'pg06.txt', 'pg07': 'pg07.txt', 'pg08': 'pg08.txt', 'pg09': 'pg09.txt',
            'pg10': 'pg10.txt', 'pg11': 'pg11.txt',
        },
        'gt_key': 'page',
        'gt_line_key': 'n',
        'gt_text_key': 'text',
    },
    'MM_103': {
        'type': 'mm',
        'folio_order': ['pg03', 'pg04', 'pg05', 'pg06', 'pg07'],
        'draft_dir': 'drafts',
        'draft_folio_map': {
            'pg03': 'pg03.txt', 'pg04': 'pg04.txt', 'pg05': 'pg05.txt',
            'pg06': 'pg06.txt', 'pg07': 'pg07.txt',
        },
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

    # --- additional sharada15 manuscripts ---
    'MB_00644': {
        'type': 'other',
        'folio_order': ['0001_1', '0001_2', '0002_1', '0002_2', '0003_1', '0003_2', '0004_1', '0004_2', '0005_1', '0005_2', '0006_1', '0006_2', '0007_1', '0007_2', '0008_1', '0008_2', '0009_1', '0009_2', '0010_1', '0010_2', '0011_1'],
        'draft_dir': 'drafts',
        'draft_folio_map': {'0001_1': '000644_00001_1.txt', '0001_2': '000644_00001_2.txt', '0002_1': '000644_00002_1.txt', '0002_2': '000644_00002_2.txt', '0003_1': '000644_00003_1.txt', '0003_2': '000644_00003_2.txt', '0004_1': '000644_00004_1.txt', '0004_2': '000644_00004_2.txt', '0005_1': '000644_00005_1.txt', '0005_2': '000644_00005_2.txt', '0006_1': '000644_00006_1.txt', '0006_2': '000644_00006_2.txt', '0007_1': '000644_00007_1.txt', '0007_2': '000644_00007_2.txt', '0008_1': '000644_00008_1.txt', '0008_2': '000644_00008_2.txt', '0009_1': '000644_00009_1.txt', '0009_2': '000644_00009_2.txt', '0010_1': '000644_00010_1.txt', '0010_2': '000644_00010_2.txt', '0011_1': '000644_00011_1.txt'},
        'gt_key': 'page',
        'gt_line_key': 'n',
        'gt_text_key': 'text',
    },

    'MM_101': {
        'type': 'other',
        'folio_order': ['pg02', 'pg03', 'pg04', 'pg05', 'pg06', 'pg07', 'pg08', 'pg09', 'pg10'],
        'draft_dir': 'drafts',
        'draft_folio_map': {'pg02': 'pg02.txt', 'pg03': 'pg03.txt', 'pg04': 'pg04.txt', 'pg05': 'pg05.txt', 'pg06': 'pg06.txt', 'pg07': 'pg07.txt', 'pg08': 'pg08.txt', 'pg09': 'pg09.txt', 'pg10': 'pg10.txt'},
        'gt_key': 'page',
        'gt_line_key': 'n',
        'gt_text_key': 'text',
    },

    'RTJ_3887': {
        'type': 'other',
        'folio_order': ['0001_1', '0001_2', '0002_1', '0002_2', '0003_1', '0003_2', '0004_1', '0004_2', '0005_1', '0005_2', '0006_1', '0006_2', '0007_1', '0007_2', '0008_1', '0008_2', '0009_1', '0009_2', '0010_1', '0010_2', '0011_1', '0011_2', '0012_1', '0012_2', '0013_1', '0013_2', '0014_1', '0014_2', '0015_1', '0015_2', '0016_1', '0016_2', '0017_1', '0017_2', '0018_1', '0018_2', '0019_1', '0019_2', '0020_1', '0020_2', '0021_1', '0021_2', '0022_1', '0022_2', '0023_1', '0023_2', '0024_1', '0024_2', '0025_1', '0025_2'],
        'draft_dir': 'drafts',
        'draft_folio_map': {'0001_1': '003887_00001_1.txt', '0001_2': '003887_00001_2.txt', '0002_1': '003887_00002_1.txt', '0002_2': '003887_00002_2.txt', '0003_1': '003887_00003_1.txt', '0003_2': '003887_00003_2.txt', '0004_1': '003887_00004_1.txt', '0004_2': '003887_00004_2.txt', '0005_1': '003887_00005_1.txt', '0005_2': '003887_00005_2.txt', '0006_1': '003887_00006_1.txt', '0006_2': '003887_00006_2.txt', '0007_1': '003887_00007_1.txt', '0007_2': '003887_00007_2.txt', '0008_1': '003887_00008_1.txt', '0008_2': '003887_00008_2.txt', '0009_1': '003887_00009_1.txt', '0009_2': '003887_00009_2.txt', '0010_1': '003887_00010_1.txt', '0010_2': '003887_00010_2.txt', '0011_1': '003887_00011_1.txt', '0011_2': '003887_00011_2.txt', '0012_1': '003887_00012_1.txt', '0012_2': '003887_00012_2.txt', '0013_1': '003887_00013_1.txt', '0013_2': '003887_00013_2.txt', '0014_1': '003887_00014_1.txt', '0014_2': '003887_00014_2.txt', '0015_1': '003887_00015_1.txt', '0015_2': '003887_00015_2.txt', '0016_1': '003887_00016_1.txt', '0016_2': '003887_00016_2.txt', '0017_1': '003887_00017_1.txt', '0017_2': '003887_00017_2.txt', '0018_1': '003887_00018_1.txt', '0018_2': '003887_00018_2.txt', '0019_1': '003887_00019_1.txt', '0019_2': '003887_00019_2.txt', '0020_1': '003887_00020_1.txt', '0020_2': '003887_00020_2.txt', '0021_1': '003887_00021_1.txt', '0021_2': '003887_00021_2.txt', '0022_1': '003887_00022_1.txt', '0022_2': '003887_00022_2.txt', '0023_1': '003887_00023_1.txt', '0023_2': '003887_00023_2.txt', '0024_1': '003887_00024_1.txt', '0024_2': '003887_00024_2.txt', '0025_1': '003887_00025_1.txt', '0025_2': '003887_00025_2.txt'},
        'gt_key': 'page',
        'gt_line_key': 'n',
        'gt_text_key': 'text',
    },

    # Aligned directly from paired_lines.jsonl (see align_gt_from_different_source.py):
    # uses each record's recorded 'distance' instead of recomputing matrices.
    'RTJ_5291': {
        'type': 'paired_lines',
        'paired_lines': 'data/RTJ_5291/paired_lines.jsonl',
    },

    'SK_201': {
        'type': 'other',
        'folio_order': ['7', '8', '9', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22', '23', '24', '25', '26', '27', '28', '29', '30', '31', '32', '33', '34', '35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47', '48', '49', '50', '51', '52', '53', '54', '55', '56', '57', '58', '59', '60', '61', '62', '63', '64', '65', '66', '67', '68', '69', '70', '71', '72', '76', '77', '78', '79', '80', '81', '82', '83', '84', '85', '90', '91', '92', '93'],
        'draft_dir': 'drafts',
        'draft_folio_map': {'7': 'pg07.txt', '8': 'pg08.txt', '9': 'pg09.txt', '10': 'pg10.txt', '11': 'pg11.txt', '12': 'pg12.txt', '13': 'pg13.txt', '14': 'pg14.txt', '15': 'pg15.txt', '16': 'pg16.txt', '17': 'pg17.txt', '18': 'pg18.txt', '19': 'pg19.txt', '20': 'pg20.txt', '21': 'pg21.txt', '22': 'pg22.txt', '23': 'pg23.txt', '24': 'pg24.txt', '25': 'pg25.txt', '26': 'pg26.txt', '27': 'pg27.txt', '28': 'pg28.txt', '29': 'pg29.txt', '30': 'pg30.txt', '31': 'pg31.txt', '32': 'pg32.txt', '33': 'pg33.txt', '34': 'pg34.txt', '35': 'pg35.txt', '36': 'pg36.txt', '37': 'pg37.txt', '38': 'pg38.txt', '39': 'pg39.txt', '40': 'pg40.txt', '41': 'pg41.txt', '42': 'pg42.txt', '43': 'pg43.txt', '44': 'pg44.txt', '45': 'pg45.txt', '46': 'pg46.txt', '47': 'pg47.txt', '48': 'pg48.txt', '49': 'pg49.txt', '50': 'pg50.txt', '51': 'pg51.txt', '52': 'pg52.txt', '53': 'pg53.txt', '54': 'pg54.txt', '55': 'pg55.txt', '56': 'pg56.txt', '57': 'pg57.txt', '58': 'pg58.txt', '59': 'pg59.txt', '60': 'pg60.txt', '61': 'pg61.txt', '62': 'pg62.txt', '63': 'pg63.txt', '64': 'pg64.txt', '65': 'pg65.txt', '66': 'pg66.txt', '67': 'pg67.txt', '68': 'pg68.txt', '69': 'pg69.txt', '70': 'pg70.txt', '71': 'pg71.txt', '72': 'pg72.txt', '76': 'pg76.txt', '77': 'pg77.txt', '78': 'pg78.txt', '79': 'pg79.txt', '80': 'pg80.txt', '81': 'pg81.txt', '82': 'pg82.txt', '83': 'pg83.txt', '84': 'pg84.txt', '85': 'pg85.txt', '90': 'pg90.txt', '91': 'pg91.txt', '92': 'pg92.txt', '93': 'pg93.txt'},
        'gt_key': 'page',
        'gt_line_key': 'n',
        'gt_text_key': 'text',
    },

    'SK_202': {
        'type': 'other',
        'folio_order': ['3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22', '23', '24', '25', '26', '27', '28', '29', '30', '31', '32', '33', '34', '35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47', '48', '49', '50', '51', '52', '53', '54', '55', '56', '57', '58', '59', '60', '61', '62', '63', '64', '65', '66', '67', '68', '69', '70', '71', '72', '73', '74', '75', '76', '77', '78', '79', '80', '81', '82', '83', '84', '85'],
        'draft_dir': 'drafts',
        'draft_folio_map': {'3': 'pg03.txt', '4': 'pg04.txt', '5': 'pg05.txt', '6': 'pg06.txt', '7': 'pg07.txt', '8': 'pg08.txt', '9': 'pg09.txt', '10': 'pg10.txt', '11': 'pg11.txt', '12': 'pg12.txt', '13': 'pg13.txt', '14': 'pg14.txt', '15': 'pg15.txt', '16': 'pg16.txt', '17': 'pg17.txt', '18': 'pg18.txt', '19': 'pg19.txt', '20': 'pg20.txt', '21': 'pg21.txt', '22': 'pg22.txt', '23': 'pg23.txt', '24': 'pg24.txt', '25': 'pg25.txt', '26': 'pg26.txt', '27': 'pg27.txt', '28': 'pg28.txt', '29': 'pg29.txt', '30': 'pg30.txt', '31': 'pg31.txt', '32': 'pg32.txt', '33': 'pg33.txt', '34': 'pg34.txt', '35': 'pg35.txt', '36': 'pg36.txt', '37': 'pg37.txt', '38': 'pg38.txt', '39': 'pg39.txt', '40': 'pg40.txt', '41': 'pg41.txt', '42': 'pg42.txt', '43': 'pg43.txt', '44': 'pg44.txt', '45': 'pg45.txt', '46': 'pg46.txt', '47': 'pg47.txt', '48': 'pg48.txt', '49': 'pg49.txt', '50': 'pg50.txt', '51': 'pg51.txt', '52': 'pg52.txt', '53': 'pg53.txt', '54': 'pg54.txt', '55': 'pg55.txt', '56': 'pg56.txt', '57': 'pg57.txt', '58': 'pg58.txt', '59': 'pg59.txt', '60': 'pg60.txt', '61': 'pg61.txt', '62': 'pg62.txt', '63': 'pg63.txt', '64': 'pg64.txt', '65': 'pg65.txt', '66': 'pg66.txt', '67': 'pg67.txt', '68': 'pg68.txt', '69': 'pg69.txt', '70': 'pg70.txt', '71': 'pg71.txt', '72': 'pg72.txt', '73': 'pg73.txt', '74': 'pg74.txt', '75': 'pg75.txt', '76': 'pg76.txt', '77': 'pg77.txt', '78': 'pg78.txt', '79': 'pg79.txt', '80': 'pg80.txt', '81': 'pg81.txt', '82': 'pg82.txt', '83': 'pg83.txt', '84': 'pg84.txt', '85': 'pg85.txt'},
        'gt_key': 'page',
        'gt_line_key': 'n',
        'gt_text_key': 'text',
    },

    'UPSS_72': {
        'type': 'other',
        'folio_order': ['pg04', 'pb05', 'pg06', 'pg07', 'pg08', 'pg09', 'pg10', 'pg11', 'pg12', 'pg13', 'pg14', 'pg15', 'pg16', 'pg17', 'pg18', 'pg19', 'pg20', 'pg21', 'pg22', 'pg23', 'pg24', 'pg27', 'pg28', 'pg29', 'pg30', 'pg31', 'pg32'],
        'draft_dir': 'drafts',
        'draft_folio_map': {'pg04': 'pg04.txt', 'pb05': 'pg05.txt', 'pg06': 'pg06.txt', 'pg07': 'pg07.txt', 'pg08': 'pg08.txt', 'pg09': 'pg09.txt', 'pg10': 'pg10.txt', 'pg11': 'pg11.txt', 'pg12': 'pg12.txt', 'pg13': 'pg13.txt', 'pg14': 'pg14.txt', 'pg15': 'pg15.txt', 'pg16': 'pg16.txt', 'pg17': 'pg17.txt', 'pg18': 'pg18.txt', 'pg19': 'pg19.txt', 'pg20': 'pg20.txt', 'pg21': 'pg21.txt', 'pg22': 'pg22.txt', 'pg23': 'pg23.txt', 'pg24': 'pg24.txt', 'pg27': 'pg27.txt', 'pg28': 'pg28.txt', 'pg29': 'pg29.txt', 'pg30': 'pg30.txt', 'pg31': 'pg31.txt', 'pg32': 'pg32.txt'},
        'gt_key': 'page',
        'gt_line_key': 'n',
        'gt_text_key': 'text',
    },
}

# Manuscript groups for --all
MS_GROUPS = {
    'mm': ['MM_104', 'MM_103', 'MM_002', 'MM_101'],
    'as': ['AS_001', 'AS_002', 'AS_003', 'AS_004', 'AS_005', 'AS_006', 'AS_007'],
    'other': ['MB_00644', 'RTJ_3887', 'RTJ_5291', 'SK_201', 'SK_202', 'UPSS_72'],
    'all': ['AS_001', 'AS_002', 'AS_003', 'AS_004', 'AS_005', 'AS_006', 'AS_007',
            'MB_00644', 'MM_002', 'MM_101', 'MM_103', 'MM_104',
            'RTJ_3887', 'RTJ_5291', 'SK_201', 'SK_202', 'UPSS_72'],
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
# JSON SUMMARY
# =============================================================================

def build_summary(ms_id, folios_data, threshold=0.40):
    """Build a JSON-serializable summary of alignment quality for a manuscript."""
    pages = []
    all_diag = []
    bad_pairs = []
    total_pairs = 0

    for folio, data in folios_data.items():
        matrix = data['matrix']
        pred_nums = data['predicted_line_nums']
        gt_nums = data['gt_line_nums']
        gt_texts = data['gt_texts']
        N, M = matrix.shape

        diag = []
        row_details = []
        for i in range(N):
            img_num = pred_nums[i]
            best_j = int(np.argmin(matrix[i]))
            best_dist = float(matrix[i][best_j])
            if i < M:
                diag_dist = float(matrix[i][i])
                diag.append(diag_dist)
                all_diag.append(diag_dist)
                total_pairs += 1
                is_bad = diag_dist > threshold
                if is_bad:
                    bad_pairs.append({
                        'manuscript': ms_id,
                        'page': folio,
                        'image_line': img_num,
                        'gt_line': gt_nums[i],
                        'diag_distance': round(diag_dist, 4),
                        'best_gt_line': gt_nums[best_j],
                        'best_distance': round(best_dist, 4),
                        'predicted_text': (data.get('pred_texts') or [''] * N)[i],
                        'gt_text': gt_texts[i],
                        'best_gt_text': gt_texts[best_j],
                        'likely_shift': best_j != i and best_dist < diag_dist,
                    })
            else:
                diag_dist = None
            row_details.append({
                'image_line': img_num,
                'gt_line': gt_nums[i] if i < M else None,
                'diag_distance': round(diag_dist, 4) if diag_dist is not None else None,
                'best_gt_line': gt_nums[best_j],
                'best_distance': round(best_dist, 4),
            })

        pages.append({
            'page': folio,
            'num_image_lines': N,
            'num_gt_lines': M,
            'count_match': N == M,
            'diag_mean': round(float(np.mean(diag)), 4) if diag else None,
            'diag_median': round(float(np.median(diag)), 4) if diag else None,
            'diag_max': round(float(np.max(diag)), 4) if diag else None,
            'num_bad_diag': int(sum(1 for d in diag if d > threshold)),
            'overall_mean': round(float(np.mean(matrix)), 4),
            'lines': row_details,
        })

    return {
        'manuscript': ms_id,
        'threshold': threshold,
        'num_pages': len(pages),
        'total_aligned_pairs': total_pairs,
        'num_bad_pairs': len(bad_pairs),
        'diag_mean': round(float(np.mean(all_diag)), 4) if all_diag else None,
        'diag_median': round(float(np.median(all_diag)), 4) if all_diag else None,
        'pages': pages,
        'bad_pairs': bad_pairs,
    }


def write_json_summary(ms_id, folios_data, output_dir, threshold=0.40):
    """Write a per-manuscript JSON summary and return (summary, path)."""
    os.makedirs(output_dir, exist_ok=True)
    summary = build_summary(ms_id, folios_data, threshold)
    path = os.path.join(output_dir, f'{ms_id}_levenshtein_summary.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary, path


# =============================================================================
# PAIRED-LINES MODE (e.g. RTJ_5291: distances already in paired_lines.jsonl)
# =============================================================================

def load_paired_lines_distances(path):
    """Read the recorded 'distance' values from a paired_lines.jsonl file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"paired_lines not found: {path}")
    records = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            d = rec.get('distance')
            if d is None:
                continue
            records.append({
                'distance': float(d),
                'suspect': bool(rec.get('suspect')),
                'pred_page': rec.get('pred_page'),
                'gt_page': rec.get('gt_page'),
            })
    return records


def _distance_stats(values):
    if len(values) == 0:
        return {'n': 0}
    return {
        'n': int(len(values)),
        'mean': round(float(np.mean(values)), 4),
        'median': round(float(np.median(values)), 4),
        'p90': round(float(np.quantile(values, 0.90)), 4),
        'max': round(float(np.max(values)), 4),
    }


def build_paired_lines_summary(ms_id, records, source, threshold=0.40):
    dist = np.array([r['distance'] for r in records], dtype=float)
    suspect = np.array([r['suspect'] for r in records], dtype=bool)
    return {
        'manuscript': ms_id,
        'source': source,
        'threshold': threshold,
        'total_aligned_pairs': int(len(dist)),
        'num_bad_pairs': int((dist > threshold).sum()),
        'num_suspect_pairs': int(suspect.sum()),
        'distance': _distance_stats(dist),
        'not_suspect': _distance_stats(dist[~suspect]),
        'suspect': _distance_stats(dist[suspect]),
    }


def plot_paired_lines_distances(ms_id, records, output_dir, threshold=0.40):
    """Plot the distribution of recorded paired-line distances (histogram + ECDF + suspect split)."""
    os.makedirs(output_dir, exist_ok=True)
    dist = np.array([r['distance'] for r in records], dtype=float)
    suspect = np.array([r['suspect'] for r in records], dtype=bool)

    hi = min(1.0, max(float(dist.max()), threshold) * 1.05)
    bins = np.linspace(0.0, hi, 41)
    mean = float(np.mean(dist))
    median = float(np.median(dist))
    p90 = float(np.quantile(dist, 0.90))

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # 1. Histogram of all paired-line distances
    axes[0].hist(dist, bins=bins, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0].axvline(mean, color='red', linestyle='--', label=f'Mean: {mean:.3f}')
    axes[0].axvline(median, color='green', linestyle=':', linewidth=2,
                    label=f'Median: {median:.3f}')
    axes[0].axvline(threshold, color='black', linestyle='-.',
                    label=f'Threshold: {threshold:.2f}')
    axes[0].set_xlabel('Normalized Levenshtein Distance')
    axes[0].set_ylabel('Count')
    axes[0].set_title(f'All paired lines (n={len(dist)})')
    axes[0].legend(fontsize=8)

    # 2. Cumulative distribution
    sorted_d = np.sort(dist)
    cdf = np.arange(1, len(sorted_d) + 1) / len(sorted_d)
    axes[1].plot(sorted_d, cdf, color='steelblue', linewidth=2)
    axes[1].axvline(threshold, color='black', linestyle='-.',
                    label=f'Threshold: {threshold:.2f}')
    axes[1].axvline(median, color='green', linestyle=':', linewidth=2,
                    label=f'Median: {median:.3f}')
    axes[1].axvline(p90, color='orange', linestyle='--', label=f'p90: {p90:.3f}')
    axes[1].set_xlim(0, hi)
    axes[1].set_ylim(0, 1.02)
    axes[1].set_xlabel('Normalized Levenshtein Distance')
    axes[1].set_ylabel('Cumulative fraction')
    axes[1].set_title('Cumulative distribution')
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8, loc='lower right')

    # 3. Suspect vs non-suspect pages
    nonsus = dist[~suspect]
    sus = dist[suspect]
    axes[2].hist(
        nonsus, bins=bins, alpha=0.65, edgecolor='black', color='green',
        label=(f'Not suspect (n={len(nonsus)}, mean {nonsus.mean():.3f})'
               if len(nonsus) else 'Not suspect (n=0)'))
    axes[2].hist(
        sus, bins=bins, alpha=0.55, edgecolor='black', color='orange',
        label=(f'Suspect (n={len(sus)}, mean {sus.mean():.3f})'
               if len(sus) else 'Suspect (n=0)'))
    axes[2].axvline(threshold, color='black', linestyle='-.',
                    label=f'Threshold: {threshold:.2f}')
    axes[2].set_xlabel('Normalized Levenshtein Distance')
    axes[2].set_ylabel('Count')
    axes[2].set_title('Suspect vs non-suspect pages')
    axes[2].legend(fontsize=8)

    fig.suptitle(
        f'{ms_id}: paired-line edit distance (normalized Levenshtein, from paired_lines.jsonl)',
        fontsize=13, fontweight='bold')
    plt.tight_layout()
    output_path = os.path.join(output_dir, f'{ms_id}_paired_lines_distance_distribution.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    return output_path


def process_paired_lines(ms_id, config, output_base='logs', threshold=0.40):
    """Plot distances recorded in paired_lines.jsonl (no matrix recomputation)."""
    output_dir = f'{output_base}/levenshtein_plots_{ms_id.lower()}'
    print(f"\n{'=' * 60}")
    print(f"Processing {ms_id} (paired_lines mode)")
    print(f"{'=' * 60}")
    try:
        source = config['paired_lines']
        records = load_paired_lines_distances(source)
        if not records:
            print(f"  [WARNING] No distances in {source}")
            return False
        print(f"  Loaded {len(records)} distances from {source}")
        path = plot_paired_lines_distances(ms_id, records, output_dir, threshold)
        print(f"    Saved: {path}")
        summary = build_paired_lines_summary(ms_id, records, source, threshold)
        json_path = os.path.join(output_dir, f'{ms_id}_levenshtein_summary.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"    Saved: {json_path}  ({summary['num_bad_pairs']} bad pairs of "
              f"{summary['total_aligned_pairs']} aligned)")
        print(f"\n  Done! Plots saved to {output_dir}/")
        return summary
    except Exception as e:
        print(f"  [ERROR] {ms_id}: {e}")
        import traceback
        traceback.print_exc()
        return False


# =============================================================================
# MAIN PROCESSING
# =============================================================================

def process_manuscript(ms_id, output_base='logs', threshold=0.40):
    """Process a single manuscript."""
    if ms_id not in MS_CONFIG:
        print(f"  [ERROR] No config for {ms_id}")
        return False

    config = MS_CONFIG[ms_id]
    if config.get('type') == 'paired_lines':
        return process_paired_lines(ms_id, config, output_base, threshold)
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
                pred_texts = extract_predicted_text(ms_id, folio, config)
                folios_data[folio] = {
                    'matrix': matrix,
                    'predicted_line_nums': predicted_line_nums,
                    'gt_line_nums': gt_line_nums,
                    'gt_texts': gt_texts,
                    'pred_texts': [pred_texts.get(n, '') for n in predicted_line_nums],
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

        summary, json_path = write_json_summary(ms_id, folios_data, output_dir, threshold)
        print(f"    Saved: {json_path}  ({summary['num_bad_pairs']} bad pairs of "
              f"{summary['total_aligned_pairs']} aligned)")

        print(f"\n  Done! Plots saved to {output_dir}/")
        return summary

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
    parser.add_argument('--group', choices=list(MS_GROUPS.keys()), help='Process a group')
    parser.add_argument('--all', action='store_true', help='Process all manuscripts')
    parser.add_argument('--list', action='store_true', help='List available manuscripts and exit')
    parser.add_argument('--output', default='logs', help='Base output directory (default: logs)')
    parser.add_argument('--threshold', type=float, default=0.40, help='Distance threshold for flagging bad pairs (default: 0.40)')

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
    summaries = []

    for ms_id in to_process:
        result = process_manuscript(ms_id, args.output, args.threshold)
        if result:
            success += 1
            summaries.append(result)
        else:
            failed += 1

    # Combined JSON summary across all processed manuscripts
    if summaries:
        combined = {
            'threshold': args.threshold,
            'num_manuscripts': len(summaries),
            'total_aligned_pairs': sum(s['total_aligned_pairs'] for s in summaries),
            'total_bad_pairs': sum(s['num_bad_pairs'] for s in summaries),
            'manuscripts': summaries,
        }
        combined_path = os.path.join(args.output, 'levenshtein_summary_all.json')
        os.makedirs(args.output, exist_ok=True)
        with open(combined_path, 'w', encoding='utf-8') as f:
            json.dump(combined, f, ensure_ascii=False, indent=2)
        print(f"\nCombined JSON summary: {combined_path}")

    print(f"\n{'='*60}")
    print(f"SUMMARY: {success} succeeded, {failed} failed")
    print(f"{'='*60}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())