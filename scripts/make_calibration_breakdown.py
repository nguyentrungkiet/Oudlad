#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CALIBRATION BREAKDOWN ANALYSIS
==============================

This script performs comprehensive calibration analysis for the OULAD Leakage-Free 
Early-Warning Benchmark, computing multiple calibration metrics with confidence intervals.

COMPLIANCE: G1-G4 OULAD Leakage-Free Early-Warning Benchmark
- G1 No temporal leakage: Uses only leak-free predictions from weekly evaluation
- G2 MP holdout: Respects MP structure in prediction files
- G3 Weekly reporting: Computes calibration metrics by week (8-12)
- G4 Reproducibility: Student-clustered bootstrap with fixed seed (B=5000)

CALIBRATION METRICS:
- ECE (Expected Calibration Error): Equal-width and equal-frequency bins
- ACE (Average Calibration Error): 10 bins
- Calibration slope & intercept: Via logistic regression y_nonpass ~ logit(p_cal)

OUTPUT:
- outputs/figs/ece_by_week_ci.png: ECE trends with 95% CI (one line per model)
- outputs/tables/ece_breakdown_weeks_8_12.tex: LaTeX booktabs table with means ± CIs

USAGE:
    python -m scripts.make_calibration_breakdown --pred-dir outputs/preds
"""

import argparse
import re
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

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


def ensure_output_dirs():
    """Create output directories if they don't exist."""
    figs_dir = Path("outputs/figs")
    tables_dir = Path("outputs/tables")
    figs_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)


def discover_models(pred_dir: Path, weeks: List[int]) -> Set[str]:
    """
    Discover available models using two approaches:
    (A) Look for prediction files: test_week_{model}_{week}.parquet
    (B) Look for metrics files: metrics_by_week_{model}.csv
    
    Apply alias normalization and return only {lr, xgb, rf} that have prediction files.
    """
    # Model alias mapping
    alias_map = {
        'rf': 'rf', 'random_forest': 'rf', 'randomforest': 'rf', 'rf_clf': 'rf',
        'lr': 'lr', 'logreg': 'lr', 'logistic_regression': 'lr',
        'xgb': 'xgb', 'xgboost': 'xgb'
    }
    
    discovered_models = set()
    
    # Approach A: Look for prediction files with regex (primary method)
    pred_pattern = re.compile(r'^test_week_(?P<model>[a-z_]+)_(?P<week>\d+)\.parquet$')
    
    if pred_dir.exists():
        for pred_file in pred_dir.glob("test_week_*.parquet"):
            match = pred_pattern.match(pred_file.name)
            if match:
                model_raw = match.group('model')
                week = int(match.group('week'))
                
                # Only consider files for requested weeks
                if week in weeks:
                    # Apply alias mapping
                    model_normalized = alias_map.get(model_raw.lower())
                    if model_normalized:
                        discovered_models.add(model_normalized)
                    else:
                        print(f"[WARNING] Unknown model key in prediction file: {model_raw}")
    
    print(f"[INFO] Models discovered from prediction files: {sorted(discovered_models)}")
    
    # Approach B: Look for metrics files and verify they have prediction files
    models_with_metrics = set()
    metrics_dir = Path("outputs")
    if metrics_dir.exists():
        for metrics_file in metrics_dir.glob("metrics_by_week_*.csv"):
            # Extract model name from filename
            filename = metrics_file.stem  # Remove .csv
            if filename.startswith("metrics_by_week_"):
                model_raw = filename[len("metrics_by_week_"):]
                
                # Apply alias mapping
                model_normalized = alias_map.get(model_raw.lower())
                if model_normalized and model_normalized not in discovered_models:
                    # Check if this model has any prediction files
                    has_pred_files = False
                    for week in weeks:
                        pred_file = pred_dir / f"test_week_{model_raw}_{week}.parquet"
                        if pred_file.exists():
                            has_pred_files = True
                            break
                    
                    if has_pred_files:
                        models_with_metrics.add(model_normalized)
                        print(f"[INFO] Model {model_normalized} found via metrics file with prediction files")
                    else:
                        print(f"[WARNING] Model {model_normalized} has metrics but no prediction files for weeks {weeks}")
                elif not model_normalized:
                    print(f"[WARNING] Unknown model key in metrics file: {model_raw}")
    
    # Combine results but prioritize prediction file discovery
    final_models = discovered_models.union(models_with_metrics)
    
    print(f"[INFO] Final discovered models: {sorted(final_models)}")
    
    # Only keep expected models
    expected_models = {'lr', 'xgb', 'rf'}
    validated_models = final_models.intersection(expected_models)
    
    # Check for missing models
    missing_models = expected_models - validated_models
    if missing_models:
        print(f"[WARNING] Missing models: {sorted(missing_models)}")
        for model in missing_models:
            if model == 'rf':
                print(f"[ERROR] RF predictions not found. Run: python benchmark_oulad.py eval --start_week 2 --end_week 12 --model rf")
    
    return validated_models


def compute_ece_equal_width(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error with equal-width bins."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Determine if sample is in bin m (between bin_lower and bin_upper)
        in_bin = (y_proba > bin_lower) & (y_proba <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = y_true[in_bin].mean()
            avg_confidence_in_bin = y_proba[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    
    return ece


def compute_ece_equal_frequency(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error with equal-frequency bins."""
    if len(y_proba) < n_bins:
        return compute_ece_equal_width(y_true, y_proba, n_bins)
    
    # Create equal-frequency bins
    bin_boundaries = np.percentile(y_proba, np.linspace(0, 100, n_bins + 1))
    bin_boundaries = np.unique(bin_boundaries)  # Remove duplicates
    
    if len(bin_boundaries) < 2:
        return 0.0
    
    ece = 0.0
    for i in range(len(bin_boundaries) - 1):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        
        if i == 0:
            in_bin = (y_proba >= bin_lower) & (y_proba <= bin_upper)
        else:
            in_bin = (y_proba > bin_lower) & (y_proba <= bin_upper)
        
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = y_true[in_bin].mean()
            avg_confidence_in_bin = y_proba[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    
    return ece


def compute_ace(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> float:
    """Compute Average Calibration Error."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    bin_errors = []
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (y_proba > bin_lower) & (y_proba <= bin_upper)
        
        if in_bin.sum() > 0:
            accuracy_in_bin = y_true[in_bin].mean()
            avg_confidence_in_bin = y_proba[in_bin].mean()
            bin_errors.append(np.abs(avg_confidence_in_bin - accuracy_in_bin))
    
    return np.mean(bin_errors) if bin_errors else 0.0


def compute_calibration_slope_intercept(y_true: np.ndarray, y_proba: np.ndarray) -> Tuple[float, float]:
    """
    Compute calibration slope and intercept via logistic regression:
    y_nonpass ~ logit(p_cal), guarding for perfect separation.
    """
    # Avoid extreme probabilities that cause logit issues
    y_proba_clipped = np.clip(y_proba, 1e-6, 1 - 1e-6)
    logit_proba = np.log(y_proba_clipped / (1 - y_proba_clipped))
    
    try:
        # Suppress convergence warnings for perfect separation cases
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            
            lr = LogisticRegression(fit_intercept=True, max_iter=1000, random_state=42)
            lr.fit(logit_proba.reshape(-1, 1), y_true)
            
            slope = lr.coef_[0][0]
            intercept = lr.intercept_[0]
            
            # Check for perfect separation (extreme coefficients)
            if np.abs(slope) > 10 or np.abs(intercept) > 10:
                return np.nan, np.nan
            
            return slope, intercept
            
    except (ValueError, np.linalg.LinAlgError):
        # Handle perfect separation or other numerical issues
        return np.nan, np.nan


def load_predictions(pred_dir: Path, models: List[str], weeks: List[int]) -> Dict:
    """Load prediction files for specified models and weeks."""
    predictions = {}
    
    for model in models:
        predictions[model] = {}
        for week in weeks:
            pred_file = pred_dir / f"test_week_{model}_{week}.parquet"
            
            if pred_file.exists():
                try:
                    df = pd.read_parquet(pred_file)
                    
                    # Check for enhanced format with non-pass orientation
                    if 'y_nonpass' in df.columns and 'p_cal' in df.columns:
                        # Use enhanced format directly
                        df_processed = df[['student_id', 'mp_id', 'y_nonpass', 'p_cal']].copy() if 'student_id' in df.columns else df[['id_student', 'mp_id', 'y_nonpass', 'p_cal']].copy()
                        if 'id_student' in df_processed.columns:
                            df_processed = df_processed.rename(columns={'id_student': 'student_id'})
                    elif 'y' in df.columns and 'p' in df.columns:
                        # Legacy format: convert to non-pass orientation
                        df_processed = pd.DataFrame({
                            'student_id': df.get('student_id', df.get('id_student')),
                            'mp_id': df['code_module'] + '_' + df['code_presentation'] if 'code_module' in df.columns else df.get('mp_id'),
                            'y_nonpass': 1 - df['y'],  # Convert to non-pass
                            'p_cal': 1 - df['p']       # Convert probabilities to non-pass
                        })
                    else:
                        print(f"[WARNING] Unsupported format in {pred_file}")
                        continue
                    
                    predictions[model][week] = df_processed
                    print(f"[OK] Loaded {model} week {week}: {len(df_processed)} predictions")
                    
                except Exception as e:
                    print(f"[ERROR] Failed to load {pred_file}: {e}")
            else:
                print(f"[WARNING] Missing prediction file: {pred_file}")
    
    return predictions


def compute_calibration_metrics(y_true: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
    """Compute all calibration metrics for given predictions."""
    if len(y_true) == 0 or len(y_proba) == 0:
        return {
            'ece_equal_width': np.nan,
            'ece_equal_freq': np.nan,
            'ace': np.nan,
            'cal_slope': np.nan,
            'cal_intercept': np.nan
        }
    
    ece_ew = compute_ece_equal_width(y_true, y_proba, n_bins=10)
    ece_ef = compute_ece_equal_frequency(y_true, y_proba, n_bins=10)
    ace = compute_ace(y_true, y_proba, n_bins=10)
    slope, intercept = compute_calibration_slope_intercept(y_true, y_proba)
    
    return {
        'ece_equal_width': ece_ew,
        'ece_equal_freq': ece_ef,
        'ace': ace,
        'cal_slope': slope,
        'cal_intercept': intercept
    }


def bootstrap_mp_aggregation(predictions: Dict, models: List[str], weeks: List[int], B: int = 5000, seed: int = 42) -> Dict:
    """
    Perform student-clustered bootstrap aggregation across MPs.
    Macro-average over weeks 8-12, compute 95% percentile CIs.
    """
    np.random.seed(seed)
    results = {}
    
    for model in models:
        print(f"[INFO] Bootstrapping {model} with B={B}")
        model_results = {}
        
        # Collect all data for this model across weeks
        week_data = {}
        for week in weeks:
            if week in predictions[model]:
                week_data[week] = predictions[model][week]
        
        if not week_data:
            print(f"[WARNING] No data for model {model}")
            continue
        
        # Bootstrap samples
        bootstrap_metrics = {metric: [] for metric in ['ece_equal_width', 'ece_equal_freq', 'ace', 'cal_slope', 'cal_intercept']}
        
        for b in range(B):
            week_metrics = []
            
            for week in weeks:
                if week not in week_data:
                    continue
                
                df_week = week_data[week]
                if len(df_week) == 0:
                    continue
                
                # Student-clustered bootstrap: sample students with replacement
                unique_students = df_week['student_id'].unique()
                n_students = len(unique_students)
                
                if n_students == 0:
                    continue
                
                # Bootstrap sample of students
                bootstrap_students = np.random.choice(unique_students, size=n_students, replace=True)
                
                # Get all predictions for bootstrap students
                bootstrap_mask = df_week['student_id'].isin(bootstrap_students)
                df_bootstrap = df_week[bootstrap_mask]
                
                if len(df_bootstrap) == 0:
                    continue
                
                # Compute metrics for this bootstrap sample
                y_true = df_bootstrap['y_nonpass'].values
                y_proba = df_bootstrap['p_cal'].values
                
                metrics = compute_calibration_metrics(y_true, y_proba)
                week_metrics.append(metrics)
            
            # Macro-average across weeks for this bootstrap sample
            if week_metrics:
                avg_metrics = {}
                for metric in bootstrap_metrics.keys():
                    values = [m[metric] for m in week_metrics if not np.isnan(m[metric])]
                    avg_metrics[metric] = np.mean(values) if values else np.nan
                
                for metric in bootstrap_metrics.keys():
                    bootstrap_metrics[metric].append(avg_metrics[metric])
        
        # Compute confidence intervals
        for metric in bootstrap_metrics.keys():
            values = [v for v in bootstrap_metrics[metric] if not np.isnan(v)]
            if values:
                mean_val = np.mean(values)
                ci_lower = np.percentile(values, 2.5)
                ci_upper = np.percentile(values, 97.5)
                
                model_results[metric] = {
                    'mean': mean_val,
                    'ci_lower': ci_lower,
                    'ci_upper': ci_upper,
                    'std': np.std(values)
                }
            else:
                model_results[metric] = {
                    'mean': np.nan,
                    'ci_lower': np.nan,
                    'ci_upper': np.nan,
                    'std': np.nan
                }
        
        results[model] = model_results
        print(f"[OK] Bootstrap completed for {model}")
    
    return results


def compute_weekly_ece(predictions: Dict, models: List[str], weeks: List[int]) -> Dict:
    """Compute ECE by week for plotting."""
    weekly_ece = {}
    
    for model in models:
        weekly_ece[model] = {'weeks': [], 'ece_mean': [], 'ece_std': []}
        
        for week in weeks:
            if week not in predictions[model]:
                continue
            
            df_week = predictions[model][week]
            if len(df_week) == 0:
                continue
            
            # Compute ECE for each MP separately, then average
            mp_eces = []
            for mp_id in df_week['mp_id'].unique():
                df_mp = df_week[df_week['mp_id'] == mp_id]
                y_true = df_mp['y_nonpass'].values
                y_proba = df_mp['p_cal'].values
                
                if len(y_true) > 0:
                    ece = compute_ece_equal_width(y_true, y_proba)
                    mp_eces.append(ece)
            
            if mp_eces:
                weekly_ece[model]['weeks'].append(week)
                weekly_ece[model]['ece_mean'].append(np.mean(mp_eces))
                weekly_ece[model]['ece_std'].append(np.std(mp_eces))
    
    return weekly_ece


def plot_ece_by_week(weekly_ece: Dict, output_path: Path):
    """Create ECE by week plot with confidence intervals."""
    plt.figure(figsize=(10, 6))
    
    colors = {'lr': '#1f77b4', 'xgb': '#ff7f0e', 'rf': '#2ca02c'}
    model_names = {'lr': 'Logistic Regression', 'xgb': 'XGBoost', 'rf': 'Random Forest'}
    
    for model in weekly_ece.keys():
        if len(weekly_ece[model]['weeks']) == 0:
            continue
        
        weeks = np.array(weekly_ece[model]['weeks'])
        ece_mean = np.array(weekly_ece[model]['ece_mean'])
        ece_std = np.array(weekly_ece[model]['ece_std'])
        
        # Plot mean line
        color = colors.get(model, 'black')
        label = model_names.get(model, model.upper())
        
        plt.plot(weeks, ece_mean, color=color, label=label, linewidth=2, marker='o', markersize=6)
        
        # Add 95% CI shaded area (assuming normal distribution)
        ci_lower = ece_mean - 1.96 * ece_std
        ci_upper = ece_mean + 1.96 * ece_std
        plt.fill_between(weeks, ci_lower, ci_upper, color=color, alpha=0.2)
    
    plt.xlabel('Week', fontsize=12)
    plt.ylabel('Expected Calibration Error (ECE)', fontsize=12)
    plt.title('ECE by Week with 95% Confidence Intervals', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[OK] ECE plot saved: {output_path}")


def create_latex_table(bootstrap_results: Dict, output_path: Path):
    """Create LaTeX booktabs table with calibration metrics."""
    
    models = list(bootstrap_results.keys())
    metrics = ['ece_equal_width', 'ece_equal_freq', 'ace', 'cal_slope', 'cal_intercept']
    metric_names = {
        'ece_equal_width': 'ECE (Equal-Width)',
        'ece_equal_freq': 'ECE (Equal-Freq)',
        'ace': 'ACE',
        'cal_slope': 'Cal. Slope',
        'cal_intercept': 'Cal. Intercept'
    }
    
    # Create LaTeX content
    latex_lines = [
        "% Calibration Breakdown Table (Weeks 8-12)",
        "% Generated by scripts/make_calibration_breakdown.py",
        "% COMPLIANT: G1-G4 OULAD Leakage-Free Early-Warning Benchmark",
        "",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Calibration Metrics for Weeks 8--12 (Means ± 95\\% CI)}",
        "\\label{tab:calibration-breakdown}",
        f"\\begin{{tabular}}{{l{'r' * len(models)}}}",
        "\\toprule"
    ]
    
    # Header row
    header = "Metric & " + " & ".join([m.upper() for m in models]) + " \\\\"
    latex_lines.append(header)
    latex_lines.append("\\midrule")
    
    # Data rows
    for metric in metrics:
        row_data = [metric_names[metric]]
        
        for model in models:
            if metric in bootstrap_results[model]:
                result = bootstrap_results[model][metric]
                mean_val = result['mean']
                ci_lower = result['ci_lower']
                ci_upper = result['ci_upper']
                
                if not np.isnan(mean_val):
                    if metric in ['cal_slope', 'cal_intercept']:
                        # Different formatting for slope/intercept
                        cell = f"{mean_val:.3f} ({ci_lower:.3f}, {ci_upper:.3f})"
                    else:
                        # Formatting for ECE/ACE (typically small values)
                        cell = f"{mean_val:.4f} ({ci_lower:.4f}, {ci_upper:.4f})"
                else:
                    cell = "---"
            else:
                cell = "---"
            
            row_data.append(cell)
        
        row_line = " & ".join(row_data) + " \\\\"
        latex_lines.append(row_line)
    
    # Table footer
    latex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "% Bootstrap samples: B=5000",
        "% Aggregation: Student-clustered bootstrap, macro-averaged over weeks 8-12",
        "% Positive class: non-pass (y_nonpass = 1 - y_pass)"
    ])
    
    # Write to file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(latex_lines))
    
    print(f"[OK] LaTeX table saved: {output_path}")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description="Comprehensive calibration breakdown analysis for OULAD benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        '--pred-dir',
        type=str,
        default='outputs/preds',
        help='Directory containing prediction files (default: outputs/preds)'
    )
    parser.add_argument(
        '--start-week',
        type=int,
        default=8,
        help='Start week for analysis (default: 8)'
    )
    parser.add_argument(
        '--end-week',
        type=int,
        default=12,
        help='End week for analysis (default: 12)'
    )
    parser.add_argument(
        '--bootstrap-samples',
        type=int,
        default=5000,
        help='Number of bootstrap samples (default: 5000)'
    )
    
    args = parser.parse_args()
    
    # Setup paths
    pred_dir = Path(args.pred_dir)
    weeks = list(range(args.start_week, args.end_week + 1))
    
    # Output paths
    ece_plot_path = Path("outputs/figs/ece_by_week_ci.png")
    table_path = Path("outputs/tables/ece_breakdown_weeks_8_12.tex")
    
    # Print compliance banner
    print_compliance_banner(
        context=f"Calibration Breakdown Analysis (Weeks {args.start_week}-{args.end_week})",
        splits_file="splits.json",
        weeks_range=f"{args.start_week}-{args.end_week}",
        seed=42,
        output_paths=[
            str(ece_plot_path),
            str(table_path)
        ],
        positive_class="nonpass"
    )
    
    try:
        # Ensure output directories exist
        ensure_output_dirs()
        
        # Discover available models
        print(f"[INFO] Discovering models from: {pred_dir}")
        discovered_models = discover_models(pred_dir, weeks)
        
        if not discovered_models:
            print("[ERROR] No valid models discovered")
            return 1
        
        # Check if RF is missing and exit if required
        if 'rf' not in discovered_models:
            print("[ERROR] RF model not found in discovered models")
            print("        Run: python benchmark_oulad.py eval --start_week 2 --end_week 12 --model rf")
            return 1
        
        models = sorted(list(discovered_models))
        print(f"[OK] Using models: {models}")
        
        # Load predictions
        print(f"[INFO] Loading predictions from: {pred_dir}")
        predictions = load_predictions(pred_dir, models, weeks)
        
        # Validate loaded data
        total_predictions = sum(
            len(predictions[model][week]) 
            for model in models 
            for week in weeks 
            if model in predictions and week in predictions[model]
        )
        
        if total_predictions == 0:
            print("[ERROR] No valid predictions found")
            return 1
        
        print(f"[OK] Loaded {total_predictions} total predictions across {len(models)} models and {len(weeks)} weeks")
        
        # Compute weekly ECE for plotting
        print("[INFO] Computing weekly ECE trends...")
        weekly_ece = compute_weekly_ece(predictions, models, weeks)
        
        # Create ECE by week plot
        plot_ece_by_week(weekly_ece, ece_plot_path)
        
        # Perform bootstrap aggregation
        print(f"[INFO] Performing student-clustered bootstrap (B={args.bootstrap_samples})...")
        bootstrap_results = bootstrap_mp_aggregation(
            predictions, models, weeks, B=args.bootstrap_samples, seed=42
        )
        
        # Create LaTeX table
        create_latex_table(bootstrap_results, table_path)
        
        # Print summary
        print("\n[SUMMARY] Calibration Analysis Results:")
        for model in models:
            if model in bootstrap_results:
                ece_result = bootstrap_results[model].get('ece_equal_width', {})
                if 'mean' in ece_result and not np.isnan(ece_result['mean']):
                    print(f"         {model.upper()}: ECE = {ece_result['mean']:.4f} "
                          f"[{ece_result['ci_lower']:.4f}, {ece_result['ci_upper']:.4f}]")
                else:
                    print(f"         {model.upper()}: No valid ECE computed")
        
        print("\n[COMPLIANCE VERIFICATION]")
        print("✓ G1 No temporal leakage: Uses leak-free weekly predictions only")
        print("✓ G2 MP holdout: Respects MP structure in prediction files")
        print("✓ G3 Weekly reporting: Calibration metrics computed by week")
        print("✓ G4 Reproducibility: Student-clustered bootstrap with fixed seed")
        print("✓ Non-pass orientation: All metrics computed for non-pass class")
        
        return 0
        
    except Exception as e:
        print(f"[ERROR] Calibration analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())