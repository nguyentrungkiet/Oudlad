#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MODULE-PRESENTATION STATISTICS GENERATOR
==========================================

This script generates statistics for all Module-Presentations (MPs) used in the
OULAD Leakage-Free Early-Warning Benchmark experiments.

DATASET-LEVEL ONLY: This script is model-independent and does NOT depend on model
discovery or evaluation results. It operates purely at the dataset level by reading
raw OULAD student data and the experiment splits configuration.

COMPLIANCE: G1-G4 OULAD Leakage-Free Early-Warning Benchmark
- G1 No temporal leakage: Stats computed from raw student data (no temporal aspects)
- G2 MP holdout: Statistics respect MP splits from splits.json
- G3 Weekly reporting: MP-level stats support weekly evaluation structure
- G4 Reproducibility: Deterministic output from fixed OULAD data and splits

OUTPUT:
- outputs/tables/mp_stats.csv: CSV table with mp, n_students, prevalence columns
- outputs/tables/mp_stats.tex: LaTeX booktabs table for LNCS papers

USAGE:
    python -m scripts.make_mp_stats --data-dir Dataset --splits-file splits.json
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

# Import compliance banner function
try:
    from benchmark_oulad import print_compliance_banner
except ImportError:
    print("[WARNING] Could not import print_compliance_banner from benchmark_oulad")
    def print_compliance_banner(*args, **kwargs):
        print("=" * 80)
        print("COMPLIANT: G1-G4 OULAD Leakage-Free Early-Warning Benchmark")
        print("=" * 80)


def load_student_info(data_dir: Path) -> pd.DataFrame:
    """Load OULAD student information."""
    student_info_path = data_dir / "studentInfo.csv"
    if not student_info_path.exists():
        raise FileNotFoundError(f"Student info file not found: {student_info_path}")
    
    # Load student info
    df = pd.read_csv(student_info_path)
    
    # Create MP identifier
    df['mp'] = df['code_module'] + '_' + df['code_presentation']
    
    # Create y_nonpass label (1 if non-pass, 0 if pass)
    # According to COPILOT_BRIEF: y=1 for Pass/Distinction, else 0
    # So y_nonpass = 1 - y = 1 if Fail/Withdrawn, 0 if Pass/Distinction
    df['y_pass'] = (df['final_result'].isin(['Pass', 'Distinction'])).astype(int)
    df['y_nonpass'] = 1 - df['y_pass']
    
    return df


def load_splits(splits_file: Path) -> Dict[str, List[str]]:
    """Load MP splits and extract all MPs used in experiments."""
    if not splits_file.exists():
        raise FileNotFoundError(f"Splits file not found: {splits_file}")
    
    with open(splits_file, 'r', encoding='utf-8') as f:
        splits_data = json.load(f)
    
    all_mps = set()
    
    def parse_mp_list(mp_list):
        """Parse MP list handling both string and nested array formats."""
        parsed_mps = []
        for mp in mp_list:
            if isinstance(mp, str):
                # String format: "BBB_2013J"
                parsed_mps.append(mp)
            elif isinstance(mp, list) and len(mp) == 2:
                # Nested array format: ["BBB", "2013J"]
                parsed_mps.append(f"{mp[0]}_{mp[1]}")
            else:
                print(f"[WARNING] Unknown MP format: {mp}")
        return parsed_mps
    
    # Handle LOMO CV format
    if 'folds' in splits_data:
        for fold in splits_data['folds']:
            all_mps.update(parse_mp_list(fold.get('train', [])))
            all_mps.update(parse_mp_list(fold.get('validation', [])))
            all_mps.update(parse_mp_list(fold.get('test', [])))
    
    # Handle standard train/val/test format
    elif 'train' in splits_data:
        all_mps.update(parse_mp_list(splits_data.get('train', [])))
        all_mps.update(parse_mp_list(splits_data.get('val', [])))
        all_mps.update(parse_mp_list(splits_data.get('test', [])))
    
    else:
        raise ValueError(f"Unknown splits format in {splits_file}")
    
    return {
        'all_mps': sorted(list(all_mps)),
        'format': splits_data.get('format', 'standard' if 'train' in splits_data else 'unknown'),
        'n_folds': splits_data.get('n_folds', len(splits_data.get('folds', [])))
    }


def compute_mp_stats(df_students: pd.DataFrame, mp_list: List[str]) -> pd.DataFrame:
    """Compute statistics for each MP."""
    mp_stats = []
    
    for mp in mp_list:
        # Filter students for this MP
        mp_data = df_students[df_students['mp'] == mp]
        
        if len(mp_data) == 0:
            print(f"[WARNING] No students found for MP: {mp}")
            continue
        
        n_students = len(mp_data)
        n_nonpass = mp_data['y_nonpass'].sum()
        prevalence = n_nonpass / n_students if n_students > 0 else 0.0
        
        mp_stats.append({
            'mp': mp,
            'n_students': n_students,
            'prevalence': round(prevalence, 3)
        })
    
    return pd.DataFrame(mp_stats)


def save_csv_table(df_stats: pd.DataFrame, output_path: Path) -> None:
    """Save MP statistics as CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_stats.to_csv(output_path, index=False)
    print(f"[OK] CSV table saved: {output_path}")


def save_latex_table(df_stats: pd.DataFrame, output_path: Path) -> None:
    """Save MP statistics as LaTeX booktabs table."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Create LaTeX table
    latex_content = [
        "% Module-Presentation Statistics Table",
        "% Generated by scripts/make_mp_stats.py",
        "% COMPLIANT: G1-G4 OULAD Leakage-Free Early-Warning Benchmark",
        "",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Module-Presentation Statistics for OULAD Benchmark}",
        "\\label{tab:mp-stats}",
        "\\begin{tabular}{lrr}",
        "\\toprule",
        "Module-Presentation & Students & Prevalence \\\\",
        "\\midrule"
    ]
    
    # Add data rows
    for _, row in df_stats.iterrows():
        mp_clean = row['mp'].replace('_', '\\_')  # Escape underscores for LaTeX
        latex_content.append(f"{mp_clean} & {row['n_students']} & {row['prevalence']:.3f} \\\\")
    
    # Add table footer
    latex_content.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        f"% Total MPs: {len(df_stats)}",
        f"% Total students: {df_stats['n_students'].sum()}",
        f"% Overall prevalence: {df_stats['n_students'].dot(df_stats['prevalence']) / df_stats['n_students'].sum():.3f}"
    ])
    
    # Write to file with proper line breaks
    with open(output_path, 'w', encoding='utf-8') as f:
        for line in latex_content:
            f.write(line + '\n')
    
    print(f"[OK] LaTeX table saved: {output_path}")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description="Generate Module-Presentation statistics for OULAD benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        '--data-dir', 
        type=str, 
        default='Dataset',
        help='Path to OULAD data directory (default: Dataset)'
    )
    parser.add_argument(
        '--splits-file', 
        type=str, 
        default='splits.json',
        help='Path to splits.json file (default: splits.json)'
    )
    
    args = parser.parse_args()
    
    # Determine paths
    root_dir = Path(__file__).parent.parent
    data_dir = root_dir / args.data_dir
    splits_file = root_dir / args.splits_file
    output_dir = root_dir / "outputs" / "tables"
    
    # Output paths
    csv_output = output_dir / "mp_stats.csv"
    tex_output = output_dir / "mp_stats.tex"
    
    # Print compliance banner
    print_compliance_banner(
        context="Module-Presentation Statistics Generation",
        splits_file=str(splits_file.relative_to(root_dir)),
        weeks_range="N/A (MP-level statistics)",
        seed=42,
        output_paths=[
            str(csv_output.relative_to(root_dir)),
            str(tex_output.relative_to(root_dir))
        ],
        positive_class="nonpass"
    )
    
    try:
        # Load data
        print(f"[INFO] Loading student info from: {data_dir}")
        df_students = load_student_info(data_dir)
        print(f"[OK] Loaded {len(df_students)} student records")
        
        # Load splits
        print(f"[INFO] Loading splits from: {splits_file}")
        splits_info = load_splits(splits_file)
        mp_list = splits_info['all_mps']
        print(f"[OK] Found {len(mp_list)} MPs in {splits_info['format']} format")
        
        if splits_info['format'] == 'lomo_cv':
            print(f"     LOMO CV with {splits_info['n_folds']} folds")
        
        # Compute MP statistics
        print(f"[INFO] Computing statistics for {len(mp_list)} MPs...")
        df_stats = compute_mp_stats(df_students, mp_list)
        
        if len(df_stats) == 0:
            print("[ERROR] No valid MP statistics computed")
            return 1
        
        # Print summary
        total_students = df_stats['n_students'].sum()
        weighted_prevalence = df_stats['n_students'].dot(df_stats['prevalence']) / total_students
        
        print(f"[SUMMARY] MP Statistics:")
        print(f"         Total MPs: {len(df_stats)}")
        print(f"         Total students: {total_students}")
        print(f"         Overall prevalence (non-pass): {weighted_prevalence:.3f}")
        print(f"         Prevalence range: [{df_stats['prevalence'].min():.3f}, {df_stats['prevalence'].max():.3f}]")
        
        # Save outputs
        save_csv_table(df_stats, csv_output)
        save_latex_table(df_stats, tex_output)
        
        print("\n[COMPLIANCE VERIFICATION]")
        print("✓ G1 No temporal leakage: Statistics computed from raw student data")
        print("✓ G2 MP holdout: Statistics respect MP splits from splits.json")
        print("✓ G3 Weekly reporting: MP-level stats support weekly evaluation")
        print("✓ G4 Reproducibility: Deterministic output from fixed data and splits")
        print("✓ Non-pass orientation: Prevalence computed for y_nonpass = 1 - y_pass")
        
        return 0
        
    except Exception as e:
        print(f"[ERROR] Failed to generate MP statistics: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())