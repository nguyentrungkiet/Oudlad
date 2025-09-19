#!/usr/bin/env python3
"""
Compare metrics stability before/after calibration code changes.

This script reads outputs/metrics_by_week_{model}.csv files and compares
current metrics with "old" snapshots (if available) to ensure calibration
fixes don't affect the main evaluation pipeline.

Usage:
    python compare_metrics_stability.py [--models lr xgb rf] [--tolerance 1e-4]
"""

import pandas as pd
import numpy as np
import argparse
from pathlib import Path
import sys
from datetime import datetime


class OutputWriter:
    """Handle output to both console and file."""
    
    def __init__(self, output_file: str = None, no_console: bool = False):
        self.output_file = output_file
        self.no_console = no_console
        self.file_handle = None
        
        if self.output_file:
            # Ensure output directory exists
            Path(self.output_file).parent.mkdir(parents=True, exist_ok=True)
            self.file_handle = open(self.output_file, 'w', encoding='utf-8')
            # Write header
            self.file_handle.write(f"# Metrics Stability Report\n")
            self.file_handle.write(f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    
    def print(self, *args, **kwargs):
        """Print to console and/or file."""
        message = ' '.join(str(arg) for arg in args)
        
        if not self.no_console:
            print(message, **kwargs)
        
        if self.file_handle:
            self.file_handle.write(message + '\n')
            self.file_handle.flush()
    
    def close(self):
        """Close file handle."""
        if self.file_handle:
            self.file_handle.close()


def load_metrics(model: str, old: bool = False) -> pd.DataFrame:
    """Load metrics CSV for a given model."""
    suffix = "_old" if old else ""
    csv_path = Path(f"outputs/metrics_by_week_{model}{suffix}.csv")
    
    if not csv_path.exists():
        return None
    
    try:
        df = pd.read_csv(csv_path)
        return df
    except Exception as e:
        print(f"[ERROR] Failed to load {csv_path}: {e}")
        return None


def compute_week_8_12_averages(df: pd.DataFrame) -> dict:
    """Compute averages for weeks 8-12 for key metrics."""
    if df is None or df.empty:
        return None
    
    # Filter to weeks 8-12
    weeks_8_12 = df[df['week'].between(8, 12)]
    
    if weeks_8_12.empty:
        print("[WARN] No data found for weeks 8-12")
        return None
    
    # Compute averages for key metrics
    metrics = {}
    
    # Core metrics
    for col in ['auc', 'pr_auc']:
        if col in weeks_8_12.columns:
            metrics[col] = weeks_8_12[col].mean()
    
    # Top-k precision metrics (if available)
    for col in ['p_at_5', 'p_at_10', 'precision_at_5', 'precision_at_10']:
        if col in weeks_8_12.columns:
            metrics[col] = weeks_8_12[col].mean()
    
    # Additional stability metrics
    for col in ['ece', 'brier']:
        if col in weeks_8_12.columns:
            metrics[col] = weeks_8_12[col].mean()
    
    return metrics


def compare_metrics(current: dict, old: dict, model: str, tolerance: float = 1e-4, writer=None) -> bool:
    """Compare metrics and report differences."""
    if writer is None:
        writer = OutputWriter()  # Fallback to console only
    
    if current is None:
        writer.print(f"[ERROR] {model}: No current metrics available")
        return False
    
    if old is None:
        writer.print(f"[INFO] {model}: No old metrics for comparison (first run)")
        return True
    
    writer.print(f"\n📊 METRICS COMPARISON: {model.upper()}")
    writer.print("=" * 50)
    
    has_significant_change = False
    
    # Compare common metrics
    common_metrics = set(current.keys()) & set(old.keys())
    
    if not common_metrics:
        writer.print("[WARN] No common metrics found for comparison")
        return True
    
    for metric in sorted(common_metrics):
        curr_val = current[metric]
        old_val = old[metric]
        delta = curr_val - old_val
        abs_delta = abs(delta)
        rel_delta = (delta / old_val * 100) if old_val != 0 else float('inf')
        
        status = "⚠️  CHANGED" if abs_delta > tolerance else "✅ STABLE"
        
        writer.print(f"{metric:12s}: {old_val:.6f} → {curr_val:.6f} "
              f"(Δ={delta:+.6f}, {rel_delta:+.3f}%) {status}")
        
        if abs_delta > tolerance:
            has_significant_change = True
    
    # Check for new/missing metrics
    new_metrics = set(current.keys()) - set(old.keys())
    missing_metrics = set(old.keys()) - set(current.keys())
    
    if new_metrics:
        writer.print(f"\n🆕 NEW METRICS: {', '.join(new_metrics)}")
    
    if missing_metrics:
        writer.print(f"\n❌ MISSING METRICS: {', '.join(missing_metrics)}")
        has_significant_change = True
    
    return not has_significant_change


def main():
    parser = argparse.ArgumentParser(description="Compare metrics stability before/after changes")
    parser.add_argument("--models", nargs='+', default=['lr', 'xgb', 'rf'],
                       choices=['lr', 'xgb', 'rf'], help="Models to compare")
    parser.add_argument("--tolerance", type=float, default=1e-4,
                       help="Tolerance for significant change detection")
    parser.add_argument("--backup-current", action="store_true",
                       help="Backup current metrics as 'old' before comparison")
    parser.add_argument("--output", type=str, default="outputs/metrics_stability_report.txt",
                       help="Output file to save comparison results")
    parser.add_argument("--no-console", action="store_true",
                       help="Suppress console output (save to file only)")
    
    args = parser.parse_args()
    
    # Initialize output writer
    writer = OutputWriter(args.output, args.no_console)
    
    writer.print("🔍 METRICS STABILITY CHECK")
    writer.print("=" * 60)
    writer.print(f"Models: {', '.join(args.models)}")
    writer.print(f"Tolerance: {args.tolerance}")
    writer.print(f"Focus: Weeks 8-12 averages (AUC, PR-AUC, P@5, P@10)")
    
    if args.output and not args.no_console:
        writer.print(f"Output file: {args.output}")
    
    if args.backup_current:
        writer.print("\n📋 BACKING UP CURRENT METRICS...")
        for model in args.models:
            current_path = Path(f"outputs/metrics_by_week_{model}.csv")
            backup_path = Path(f"outputs/metrics_by_week_{model}_old.csv")
            
            if current_path.exists():
                import shutil
                shutil.copy2(current_path, backup_path)
                writer.print(f"  ✅ Backed up {model}: {current_path} → {backup_path}")
            else:
                writer.print(f"  ❌ No current metrics for {model}: {current_path}")
        
        writer.print("\nBackup complete. Re-run without --backup-current to compare.")
        writer.close()
        return
    
    all_stable = True
    
    for model in args.models:
        # Load current and old metrics
        current_df = load_metrics(model, old=False)
        old_df = load_metrics(model, old=True)
        
        # Compute week 8-12 averages
        current_avg = compute_week_8_12_averages(current_df)
        old_avg = compute_week_8_12_averages(old_df)
        
        # Compare metrics
        is_stable = compare_metrics(current_avg, old_avg, model, args.tolerance, writer)
        all_stable = all_stable and is_stable
    
    writer.print("\n" + "=" * 60)
    
    if all_stable:
        writer.print("🎉 RESULT: All metrics are STABLE within tolerance")
        writer.print("✅ Calibration changes did NOT affect main evaluation pipeline")
        if args.output:
            writer.print(f"\n📄 Report saved to: {args.output}")
        writer.close()
        sys.exit(0)
    else:
        writer.print("⚠️  RESULT: SIGNIFICANT CHANGES detected")
        writer.print("❌ Calibration changes may have affected main evaluation pipeline")
        writer.print(f"💡 Check differences > {args.tolerance} tolerance")
        if args.output:
            writer.print(f"\n📄 Report saved to: {args.output}")
        writer.close()
        sys.exit(1)


if __name__ == "__main__":
    main()
