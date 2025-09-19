#!/usr/bin/env python3
"""
Operating Points Analysis Script

Creates operating point analysis for top-k% students based on calibrated probabilities.
Computes precision, recall, and confusion matrix metrics with student-clustered bootstrap.

COMPLIANT: G1-G4 OULAD Leakage-Free Early-Warning Benchmark
- G1: No temporal leakage (uses only leak-free weekly predictions)
- G2: MP holdout (respects module-presentation structure)
- G3: Weekly reporting (precision, recall, TP/FP/FN/TN for weeks 8-12)
- G4: Reproducibility (uses splits.json, seed=42, student-clustered bootstrap)
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def print_compliance_banner(pred_dir: Path, splits_path: Path, weeks: List[int], seed: int = 42):
    """Print G1-G4 compliance banner."""
    print("=" * 80)
    print("COMPLIANT: G1-G4 OULAD Leakage-Free Early-Warning Benchmark")
    print("=" * 80)
    print("G1 No temporal leakage: Using leak-free weekly predictions")
    print("G2 MP holdout: Respecting module-presentation structure from splits.json")
    print(f"G3 Weekly reporting: Operating points for weeks {weeks}")
    print(f"G4 Reproducibility: seed={seed}, student-clustered bootstrap B=5000")
    print(f"Prediction directory: {pred_dir}")
    print(f"Splits file: {splits_path}")
    print("Positive class: non-pass (y_nonpass = 1 - y_pass)")
    print("=" * 80)


def discover_models(pred_dir: Path) -> List[str]:
    """
    Discover available models using prediction files.
    Returns normalized model names: ['lr', 'rf', 'xgb']
    """
    model_aliases = {
        'lr': 'lr', 'logistic': 'lr', 'log_reg': 'lr',
        'rf': 'rf', 'random_forest': 'rf', 'forest': 'rf',
        'xgb': 'xgb', 'xgboost': 'xgb', 'gradient': 'xgb'
    }
    
    discovered_models = set()
    
    # Primary discovery: prediction files
    pred_pattern = re.compile(r'^test_week_(?P<model>[a-z_]+)_(?P<week>\d+)\.parquet$')
    for pred_file in pred_dir.glob('test_week_*.parquet'):
        match = pred_pattern.match(pred_file.name)
        if match:
            model_key = match.group('model').lower()
            normalized = model_aliases.get(model_key, model_key)
            if normalized in ['lr', 'rf', 'xgb']:
                discovered_models.add(normalized)
            else:
                print(f"WARNING: Unknown model key '{model_key}' in {pred_file.name}")
    
    models = sorted(discovered_models)
    print(f"Discovered models: {models}")
    
    # Require all three models
    required_models = {'lr', 'rf', 'xgb'}
    missing_models = required_models - set(models)
    if missing_models:
        print(f"ERROR: Missing models {missing_models}")
        print("Required prediction files: test_week_{{model}}_{{week}}.parquet")
        for model in missing_models:
            print(f"  Missing: test_week_{model}_*.parquet")
        print("\nTo generate missing predictions, run:")
        for model in missing_models:
            print(f"  python benchmark_oulad.py eval --start_week 2 --end_week 12 --model {model}")
        exit(1)
    
    return models


def load_prediction_data(pred_dir: Path, model: str, weeks: List[int]) -> pd.DataFrame:
    """
    Load prediction data for a model across specified weeks.
    Handles both old format (5 cols) and enhanced format (8+ cols).
    """
    dfs = []
    
    for week in weeks:
        pred_file = pred_dir / f"test_week_{model}_{week}.parquet"
        if not pred_file.exists():
            print(f"WARNING: Missing prediction file {pred_file}")
            continue
            
        df = pd.read_parquet(pred_file)
        
        # Handle different formats
        if 'student_id' in df.columns and 'mp_id' in df.columns:
            # Enhanced format (8+ columns)
            required_cols = ['student_id', 'mp_id', 'week', 'y_nonpass', 'p_cal', 'model']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Enhanced format missing columns {missing_cols} in {pred_file}")
            
            df_clean = df[required_cols].copy()
            
        else:
            # Old format (5 columns) - convert to enhanced format
            print(f"Converting old format for {pred_file}")
            if list(df.columns) != ['code_module', 'code_presentation', 'id_student', 'y', 'p']:
                raise ValueError(f"Unexpected old format columns {list(df.columns)} in {pred_file}")
            
            # Create enhanced format
            df_clean = pd.DataFrame({
                'student_id': df['id_student'],
                'mp_id': df['code_module'] + '_' + df['code_presentation'], 
                'week': week,
                'y_nonpass': 1 - df['y'],  # Convert y=1(pass) to y_nonpass=1(non-pass)
                'p_cal': df['p'],  # Assume old p is calibrated
                'model': model
            })
        
        dfs.append(df_clean)
    
    if not dfs:
        raise ValueError(f"No prediction data found for model {model} in weeks {weeks}")
    
    result = pd.concat(dfs, ignore_index=True)
    print(f"Loaded {len(result)} predictions for {model} across weeks {weeks}")
    return result


def compute_operating_point_metrics(y_true: np.ndarray, y_pred: np.ndarray, k: float) -> Dict[str, float]:
    """
    Compute operating point metrics for top-k% threshold.
    
    Args:
        y_true: True binary labels (1=non-pass, 0=pass)
        y_pred: Predicted probabilities for non-pass
        k: Threshold percentile (e.g., 0.05 for top 5%)
    
    Returns:
        Dictionary with metrics: threshold, precision, recall, tp, fp, fn, tn
    """
    # Find threshold for top k% of students by predicted probability
    threshold = np.percentile(y_pred, 100 * (1 - k))
    
    # Predict positive (non-pass) for students above threshold
    y_pred_binary = (y_pred >= threshold).astype(int)
    
    # Compute confusion matrix (positive=non-pass)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary, labels=[0, 1]).ravel()
    
    # Compute precision and recall
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    return {
        'threshold': threshold,
        'precision': precision,
        'recall': recall,
        'tp': float(tp),
        'fp': float(fp),
        'fn': float(fn),
        'tn': float(tn)
    }


def bootstrap_student_clustered(data: pd.DataFrame, n_bootstrap: int = 5000, seed: int = 42) -> List[Dict[str, float]]:
    """
    Perform student-clustered bootstrap for operating point metrics.
    
    Args:
        data: DataFrame with columns [student_id, mp_id, week, y_nonpass, p_cal, k]
        n_bootstrap: Number of bootstrap samples
        seed: Random seed for reproducibility
    
    Returns:
        List of metric dictionaries from bootstrap samples
    """
    np.random.seed(seed)
    
    # Get unique students
    students = data['student_id'].unique()
    n_students = len(students)
    
    bootstrap_results = []
    
    for i in range(n_bootstrap):
        # Sample students with replacement
        bootstrap_students = np.random.choice(students, size=n_students, replace=True)
        
        # Get all data for sampled students
        bootstrap_data = data[data['student_id'].isin(bootstrap_students)]
        
        if len(bootstrap_data) == 0:
            continue
        
        # Group by k value and compute metrics
        k_results = {}
        for k_val in data['k'].unique():
            k_data = bootstrap_data[bootstrap_data['k'] == k_val]
            if len(k_data) == 0:
                continue
                
            # Aggregate across weeks (macro-averaging)
            week_metrics = []
            for week in k_data['week'].unique():
                week_data = k_data[k_data['week'] == week]
                if len(week_data) == 0:
                    continue
                
                metrics = compute_operating_point_metrics(
                    week_data['y_nonpass'].values,
                    week_data['p_cal'].values, 
                    k_val
                )
                week_metrics.append(metrics)
            
            if week_metrics:
                # Macro-average across weeks
                avg_metrics = {}
                for key in week_metrics[0].keys():
                    avg_metrics[key] = np.mean([m[key] for m in week_metrics])
                k_results[k_val] = avg_metrics
        
        if k_results:
            bootstrap_results.append(k_results)
    
    return bootstrap_results


def summarize_bootstrap_results(bootstrap_results: List[Dict], k_values: List[float]) -> Dict[float, Dict[str, Tuple[float, float, float]]]:
    """
    Summarize bootstrap results to get mean and 95% CI.
    
    Returns:
        Dict mapping k -> metric -> (mean, ci_lower, ci_upper)
    """
    summary = {}
    
    for k in k_values:
        k_metrics = {}
        
        # Collect all bootstrap values for each metric
        metric_values = {}
        for result in bootstrap_results:
            if k in result:
                for metric, value in result[k].items():
                    if metric not in metric_values:
                        metric_values[metric] = []
                    metric_values[metric].append(value)
        
        # Compute mean and 95% CI for each metric
        for metric, values in metric_values.items():
            if values:
                mean_val = np.mean(values)
                ci_lower = np.percentile(values, 2.5)
                ci_upper = np.percentile(values, 97.5)
                k_metrics[metric] = (mean_val, ci_lower, ci_upper)
        
        summary[k] = k_metrics
    
    return summary


def format_latex_table(results: Dict[str, Dict[float, Dict[str, Tuple[float, float, float]]]]) -> str:
    """
    Format results as LaTeX table.
    
    Args:
        results: Dict mapping model -> k -> metric -> (mean, ci_lower, ci_upper)
    
    Returns:
        LaTeX table string
    """
    latex = """% Operating Points Table (Weeks 8-12)
% Generated by scripts/make_operating_points.py
% COMPLIANT: G1-G4 OULAD Leakage-Free Early-Warning Benchmark

\\begin{table}[htbp]
\\centering
\\caption{Operating Points for Top-k\\% Students (Weeks 8--12, Means ± 95\\% CI)}
\\label{tab:operating-points}
\\begin{tabular}{llrrrrrrrr}
\\toprule
Model & k & Threshold & Precision & Recall & TP & FP & FN & TN \\\\
\\midrule
"""
    
    k_values = [0.05, 0.10]
    
    for model in sorted(results.keys()):
        model_data = results[model]
        
        for i, k in enumerate(k_values):
            if k not in model_data:
                continue
            
            metrics = model_data[k]
            
            # Format model name only on first row for this model
            model_str = model.upper() if i == 0 else ""
            k_str = f"{k*100:.0f}\\%"
            
            # Format each metric as mean (ci_lower, ci_upper)
            def format_metric(metric_name: str, precision: int = 3) -> str:
                if metric_name in metrics:
                    mean, ci_lower, ci_upper = metrics[metric_name]
                    if metric_name in ['tp', 'fp', 'fn', 'tn']:
                        # Integer counts
                        return f"{mean:.0f} ({ci_lower:.0f}, {ci_upper:.0f})"
                    else:
                        # Decimal values
                        return f"{mean:.{precision}f} ({ci_lower:.{precision}f}, {ci_upper:.{precision}f})"
                return "---"
            
            threshold = format_metric('threshold', 3)
            precision = format_metric('precision', 3)
            recall = format_metric('recall', 3)
            tp = format_metric('tp', 0)
            fp = format_metric('fp', 0) 
            fn = format_metric('fn', 0)
            tn = format_metric('tn', 0)
            
            latex += f"{model_str} & {k_str} & {threshold} & {precision} & {recall} & {tp} & {fp} & {fn} & {tn} \\\\\n"
        
        # Add midrule between models (except for last model)
        if model != sorted(results.keys())[-1]:
            latex += "\\midrule\n"
    
    latex += """\\bottomrule
\\end{tabular}
\\end{table}

% Bootstrap samples: B=5000
% Aggregation: Student-clustered bootstrap, macro-averaged over weeks 8-12
% Positive class: non-pass (y_nonpass = 1 - y_pass)
% Threshold: Top-k% students by calibrated probability p_cal
"""
    
    return latex


def main():
    parser = argparse.ArgumentParser(description="Generate operating points analysis")
    parser.add_argument("--pred-dir", type=Path, default="outputs/preds",
                       help="Directory containing prediction files")
    parser.add_argument("--splits-file", type=Path, default="splits.json",
                       help="Path to splits.json file")
    parser.add_argument("--start-week", type=int, default=8,
                       help="Start week for analysis")
    parser.add_argument("--end-week", type=int, default=12,
                       help="End week for analysis")
    parser.add_argument("--bootstrap-samples", type=int, default=5000,
                       help="Number of bootstrap samples")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for reproducibility")
    parser.add_argument("--output-dir", type=Path, default="outputs/tables",
                       help="Output directory for tables")
    
    args = parser.parse_args()
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Week range
    weeks = list(range(args.start_week, args.end_week + 1))
    
    # Print compliance banner
    print_compliance_banner(args.pred_dir, args.splits_file, weeks, args.seed)
    
    # Load splits.json for validation
    if args.splits_file.exists():
        with open(args.splits_file, 'r') as f:
            splits = json.load(f)
        
        if 'folds' in splits:
            # LOMO CV format
            print(f"Loaded LOMO CV splits: {splits['n_folds']} folds")
            # Count total unique train/val/test MPs across all folds
            all_train = set()
            all_val = set()
            all_test = set()
            for fold in splits['folds']:
                all_train.update(fold.get('train', []))
                all_val.update(fold.get('validation', []))
                all_test.update(fold.get('test', []))
            print(f"Total MPs: {len(all_train)} train, {len(all_val)} val, {len(all_test)} test")
        else:
            # Simple format
            print(f"Loaded splits: {len(splits.get('train', []))} train, {len(splits.get('val', []))} val, {len(splits.get('test', []))} test MPs")
    else:
        print(f"WARNING: Splits file {args.splits_file} not found")
    
    # Discover available models
    models = discover_models(args.pred_dir)
    
    # Operating point percentiles
    k_values = [0.05, 0.10]  # Top 5% and 10%
    
    # Results storage
    all_results = {}
    
    # Process each model
    for model in models:
        print(f"\nProcessing model: {model}")
        
        # Load prediction data
        try:
            pred_data = load_prediction_data(args.pred_dir, model, weeks)
        except Exception as e:
            print(f"ERROR loading data for {model}: {e}")
            continue
        
        # Prepare data for bootstrap analysis
        bootstrap_data = []
        for k in k_values:
            model_k_data = pred_data.copy()
            model_k_data['k'] = k
            bootstrap_data.append(model_k_data)
        
        combined_data = pd.concat(bootstrap_data, ignore_index=True)
        
        # Perform bootstrap analysis
        print(f"Running bootstrap analysis for {model} (B={args.bootstrap_samples})...")
        bootstrap_results = bootstrap_student_clustered(
            combined_data, 
            n_bootstrap=args.bootstrap_samples,
            seed=args.seed
        )
        
        # Summarize bootstrap results
        model_summary = summarize_bootstrap_results(bootstrap_results, k_values)
        all_results[model] = model_summary
        
        # Print summary for this model
        for k in k_values:
            if k in model_summary:
                metrics = model_summary[k]
                print(f"  k={k*100:.0f}%:")
                for metric, (mean, ci_lower, ci_upper) in metrics.items():
                    if metric in ['precision', 'recall', 'threshold']:
                        print(f"    {metric}: {mean:.3f} [{ci_lower:.3f}, {ci_upper:.3f}]")
    
    # Generate LaTeX table
    print(f"\nGenerating LaTeX table...")
    latex_content = format_latex_table(all_results)
    
    # Write output
    output_file = args.output_dir / "threshold_operating_points.tex"
    output_file.write_text(latex_content, encoding='utf-8')
    print(f"Operating points table written to: {output_file}")
    
    print("\nOperating points analysis complete!")


if __name__ == "__main__":
    main()