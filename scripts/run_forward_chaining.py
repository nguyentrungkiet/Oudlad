#!/usr/bin/env python3
"""
Forward Chaining Analysis Script

Builds temporal forward chaining validation: train on 2013 MPs, test on 2014 MPs.
For each week t=2..12, trains models on 2013 data, calibrates on 2013 validation MPs,
and evaluates on all 2014 MPs. Reports macro-averaged metrics over weeks 8-12 with
student-clustered bootstrap confidence intervals.

COMPLIANT: G1-G4 OULAD Leakage-Free Early-Warning Benchmark
- G1: No temporal leakage (uses only leak-free weekly predictions)
- G2: MP holdout (2013 train/val, 2014 test structure)
- G3: Weekly reporting (AUC, PR-AUC for weeks 2-12, focus 8-12)
- G4: Reproducibility (seed=42, student-clustered bootstrap)
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import duckdb as ddb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("[WARN] XGBoost not available. Install with: pip install xgboost")


def print_compliance_banner(year_train: int, year_test: int, weeks: List[int], seed: int = 42):
    """Print G1-G4 compliance banner."""
    print("=" * 80)
    print("COMPLIANT: G1-G4 OULAD Leakage-Free Early-Warning Benchmark")
    print("=" * 80)
    print("G1 No temporal leakage: Using leak-free weekly features up to week t")
    print(f"G2 MP holdout: Train on {year_train} MPs, test on {year_test} MPs")
    print(f"G3 Weekly reporting: AUC/PR-AUC for weeks {weeks}, focus on 8-12")
    print(f"G4 Reproducibility: seed={seed}, student-clustered bootstrap")
    print("Forward chaining: Train -> Calibrate -> Test per week")
    print("Positive class: non-pass (y_nonpass = 1 - y_pass)")
    print("=" * 80)


def get_mp_splits_by_year(year_train: int, year_test: int) -> Tuple[List[str], List[str], List[str]]:
    """
    Create MP splits based on year: all train year MPs for training,
    subset for validation within train year, all test year MPs for testing.
    """
    # Hardcoded based on data examination
    all_2013_mps = [
        'AAA_2013J', 'BBB_2013B', 'BBB_2013J', 'DDD_2013B', 'DDD_2013J',
        'EEE_2013J', 'FFF_2013B', 'FFF_2013J', 'GGG_2013J'
    ]
    
    all_2014_mps = [
        'AAA_2014J', 'BBB_2014B', 'BBB_2014J', 'CCC_2014B', 'CCC_2014J',
        'DDD_2014B', 'DDD_2014J', 'EEE_2014B', 'EEE_2014J', 'FFF_2014B',
        'FFF_2014J', 'GGG_2014B', 'GGG_2014J'
    ]
    
    if year_train == 2013 and year_test == 2014:
        # Use majority of 2013 for training, some for validation
        train_mps = [
            'BBB_2013J', 'DDD_2013J', 'FFF_2013J',  # Large modules
            'BBB_2013B', 'DDD_2013B', 'FFF_2013B'   # February presentations
        ]
        val_mps = [
            'AAA_2013J', 'EEE_2013J', 'GGG_2013J'   # Smaller modules for validation
        ]
        test_mps = all_2014_mps  # All 2014 for testing
        
    else:
        raise ValueError(f"Unsupported year combination: train={year_train}, test={year_test}")
    
    print(f"Forward chaining splits:")
    print(f"  Train MPs ({year_train}): {len(train_mps)} = {train_mps}")
    print(f"  Val MPs ({year_train}): {len(val_mps)} = {val_mps}")
    print(f"  Test MPs ({year_test}): {len(test_mps)} = {test_mps}")
    
    return train_mps, val_mps, test_mps


def load_snapshot_data(mps: List[str], week: int) -> pd.DataFrame:
    """Load weekly snapshot data using DuckDB query."""
    parq_dir = Path("parquet")
    
    if not mps:
        return pd.DataFrame()
    
    # Convert MP IDs to (module, presentation) tuples
    mp_tuples = []
    for mp_id in mps:
        if '_' in mp_id:
            module, presentation = mp_id.split('_', 1)
            mp_tuples.append((module, presentation))
    
    if not mp_tuples:
        return pd.DataFrame()
    
    pairs = ",".join([f"('{m}','{p}')" for m, p in mp_tuples])
    
    # Use DuckDB to query the parquet files as in benchmark
    con = ddb.connect(":memory:")
    try:
        features_path = (parq_dir / 'features_by_week/*/*/*/*.parquet').as_posix()
        labels_path = (parq_dir / 'labels.parquet').as_posix()
        
        query = f"""
        WITH snap AS (
          SELECT * FROM parquet_scan('{features_path}', union_by_name=true)
          WHERE week={week} AND (code_module, code_presentation) IN ({pairs})
        )
        SELECT s.*, l.y
        FROM snap s
        JOIN parquet_scan('{labels_path}') l
          USING(code_module, code_presentation, id_student);
        """
        
        df = con.execute(query).df()
        return df
        
    finally:
        con.close()


def check_data_availability():
    """Check if the required parquet files exist."""
    parq_dir = Path("parquet")
    required_files = [
        parq_dir / "features_by_week",
        parq_dir / "labels.parquet"
    ]
    
    missing = []
    for file_path in required_files:
        if not file_path.exists():
            missing.append(str(file_path))
    
    if missing:
        print("Error: Missing required parquet files:")
        for file_path in missing:
            print(f"  {file_path}")
        print("\nMake sure to run the preprocessing pipeline first:")
        print("  python benchmark_oulad.py csv2parquet")
        print("  python benchmark_oulad.py build_weeks")
        print("  python benchmark_oulad.py build_features")
        print("  python benchmark_oulad.py build_labels")
        raise FileNotFoundError("Required parquet files not found")
    
    print("Data availability check passed")


def create_model(model_name: str, seed: int = 42):
    """Create model instance based on name following benchmark pipeline."""
    if model_name == "lr":
        # Logistic Regression with L1 regularization as in benchmark
        return Pipeline([
            ("scaler", StandardScaler(with_mean=False)),
            ("lr", LogisticRegression(penalty="l1", solver="saga", max_iter=500, random_state=seed))
        ])
    elif model_name == "xgb":
        if not HAS_XGBOOST:
            raise ImportError("XGBoost not available")
        # XGBoost with default parameters from benchmark
        return xgb.XGBClassifier(
            random_state=seed,
            eval_metric='logloss',
            tree_method='hist',
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1
        )
    elif model_name == "rf":
        # Random Forest with class balancing as in benchmark
        return RandomForestClassifier(
            n_estimators=500,
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed
        )
    else:
        raise ValueError(f"Unknown model: {model_name}. Use 'lr', 'xgb', or 'rf'")


def compute_ece(y_true, y_prob, n_bins=10):
    """Compute Expected Calibration Error (ECE)."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = y_true[in_bin].mean()
            avg_confidence_in_bin = y_prob[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    
    return ece


def evaluate_week(train_mps, val_mps, test_mps, week, model_name, seed=42):
    """
    Evaluate a single week with forward chaining setup using DuckDB queries.
    Returns metrics dict or None if insufficient data.
    """
    print(f"  Week {week}: Evaluating {model_name}...")
    
    # Load data for each split using DuckDB
    try:
        df_train = load_snapshot_data(train_mps, week)
        df_val = load_snapshot_data(val_mps, week)
        df_test = load_snapshot_data(test_mps, week)
    except Exception as e:
        print(f"    Error loading data for week {week}: {e}")
        return None
    
    print(f"    Train: {len(df_train)} samples, Val: {len(df_val)}, Test: {len(df_test)}")
    
    if len(df_train) == 0 or len(df_val) == 0 or len(df_test) == 0:
        print(f"    Insufficient data for week {week}")
        return None
    
    # Prepare features (exclude metadata columns)
    feature_cols = [c for c in df_train.columns 
                   if c not in {'code_module', 'code_presentation', 'id_student', 'week', 'y'}]
    
    if len(feature_cols) == 0:
        print(f"    No feature columns for week {week}")
        return None
    
    X_train = df_train[feature_cols].fillna(0).values
    y_train = df_train['y'].values.astype(int)
    X_val = df_val[feature_cols].fillna(0).values
    y_val = df_val['y'].values.astype(int)
    X_test = df_test[feature_cols].fillna(0).values
    y_test = df_test['y'].values.astype(int)
    
    # Check for sufficient positive cases
    if y_train.sum() < 2 or y_val.sum() < 1 or y_test.sum() < 1:
        print(f"    Insufficient positive cases for week {week}")
        return None
    
    try:
        # Train model
        model = create_model(model_name, seed)
        model.fit(X_train, y_train)
        
        # Calibrate on validation set
        calibrator = CalibratedClassifierCV(model, method="isotonic", cv="prefit")
        calibrator.fit(X_val, y_val)
        
        # Predict on test set
        y_pred_proba = calibrator.predict_proba(X_test)[:, 1]  # Probability of pass
        
        # Convert to non-pass orientation (positive = non-pass)
        y_test_nonpass = 1 - y_test  # y=1(pass) -> y_nonpass=0, y=0(fail) -> y_nonpass=1
        y_pred_nonpass = 1 - y_pred_proba  # p(pass) -> p(non-pass)
        
        # Compute metrics with non-pass as positive class
        if len(np.unique(y_test_nonpass)) > 1:
            auc = roc_auc_score(y_test_nonpass, y_pred_nonpass)
            pr_auc = average_precision_score(y_test_nonpass, y_pred_nonpass)
        else:
            auc = 0.0
            pr_auc = 0.0
        
        brier = brier_score_loss(y_test_nonpass, y_pred_nonpass)
        ece = compute_ece(y_test_nonpass, y_pred_nonpass)
        
        # Prepare prediction data for bootstrap (need MP IDs)
        pred_data = df_test[['code_module', 'code_presentation', 'id_student']].copy()
        pred_data['mp_id'] = pred_data['code_module'] + '_' + pred_data['code_presentation']
        pred_data['week'] = week
        pred_data['y_nonpass'] = y_test_nonpass
        pred_data['p_nonpass'] = y_pred_nonpass
        pred_data['student_id'] = pred_data['id_student']  # For bootstrap
        
        metrics = {
            'week': week,
            'model': model_name,
            'auc': auc,
            'pr_auc': pr_auc,
            'brier': brier,
            'ece': ece,
            'n_test': len(y_test),
            'pos_test': int(y_test_nonpass.sum()),
            'pred_data': pred_data  # For bootstrap analysis
        }
        
        print(f"    AUC: {auc:.3f}, PR-AUC: {pr_auc:.3f}, Brier: {brier:.3f}, ECE: {ece:.3f}")
        return metrics
        
    except Exception as e:
        print(f"    Error in week {week}: {e}")
        return None


def student_clustered_bootstrap(pred_data_list, n_bootstrap=5000, seed=42):
    """
    Perform student-clustered bootstrap on prediction data.
    
    Args:
        pred_data_list: List of prediction DataFrames from different weeks
        n_bootstrap: Number of bootstrap samples
        seed: Random seed
    
    Returns:
        List of metric dictionaries from bootstrap samples
    """
    np.random.seed(seed)
    
    # Combine all prediction data
    all_data = pd.concat(pred_data_list, ignore_index=True)
    
    # Get unique students across all weeks/MPs
    students = all_data['student_id'].unique()
    n_students = len(students)
    
    bootstrap_results = []
    
    for i in range(n_bootstrap):
        # Sample students with replacement
        bootstrap_students = np.random.choice(students, size=n_students, replace=True)
        
        # Get all data for sampled students
        bootstrap_data = all_data[all_data['student_id'].isin(bootstrap_students)]
        
        if len(bootstrap_data) == 0:
            continue
        
        # Compute metrics for each week, then macro-average
        week_metrics = []
        for week in bootstrap_data['week'].unique():
            week_data = bootstrap_data[bootstrap_data['week'] == week]
            if len(week_data) == 0:
                continue
            
            y_true = week_data['y_nonpass'].values
            y_pred = week_data['p_nonpass'].values
            
            if len(np.unique(y_true)) > 1:
                auc = roc_auc_score(y_true, y_pred)
                pr_auc = average_precision_score(y_true, y_pred)
            else:
                auc = 0.0
                pr_auc = 0.0
            
            week_metrics.append({'auc': auc, 'pr_auc': pr_auc})
        
        if week_metrics:
            # Macro-average across weeks
            avg_auc = np.mean([m['auc'] for m in week_metrics])
            avg_pr_auc = np.mean([m['pr_auc'] for m in week_metrics])
            bootstrap_results.append({'auc': avg_auc, 'pr_auc': avg_pr_auc})
    
    return bootstrap_results


def summarize_bootstrap_results(bootstrap_results):
    """Compute mean and 95% CI from bootstrap results."""
    if not bootstrap_results:
        return {}
    
    summary = {}
    for metric in ['auc', 'pr_auc']:
        values = [r[metric] for r in bootstrap_results if metric in r]
        if values:
            mean_val = np.mean(values)
            ci_lower = np.percentile(values, 2.5)
            ci_upper = np.percentile(values, 97.5)
            summary[metric] = (mean_val, ci_lower, ci_upper)
    
    return summary


def create_plots(results_by_model, output_dir):
    """Create comparison plots for forward chaining results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Prepare data for plotting
    plot_data = []
    for model, results in results_by_model.items():
        for result in results:
            plot_data.append({
                'model': model.upper(),
                'week': result['week'],
                'auc': result['auc'],
                'pr_auc': result['pr_auc']
            })
    
    if not plot_data:
        print("No data to plot")
        return
    
    df_plot = pd.DataFrame(plot_data)
    
    # Create PR-AUC by week plot
    plt.figure(figsize=(10, 6))
    
    for model in df_plot['model'].unique():
        model_data = df_plot[df_plot['model'] == model].sort_values('week')
        plt.plot(model_data['week'], model_data['pr_auc'], 
                marker='o', linewidth=2, markersize=6, label=model)
    
    plt.xlabel('Week')
    plt.ylabel('PR-AUC')
    plt.title('Forward Chaining: PR-AUC by Week (2013→2014)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(left=2)
    
    # Highlight weeks 8-12
    plt.axvspan(8, 12, alpha=0.1, color='gray', label='Focus weeks 8-12')
    
    output_file = output_dir / "forward_pr_auc_by_week.png"
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Plot saved to: {output_file}")


def create_latex_table(bootstrap_summaries, output_dir):
    """Create LaTeX table with bootstrap confidence intervals."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    latex = """% Forward Chaining Results Table (2013→2014)
% Generated by scripts/run_forward_chaining.py
% COMPLIANT: G1-G4 OULAD Leakage-Free Early-Warning Benchmark

\\begin{table}[htbp]
\\centering
\\caption{Forward Chaining Results: 2013→2014 (Weeks 8--12 Macro-Average ± 95\\% CI)}
\\label{tab:forward-chaining}
\\begin{tabular}{lrr}
\\toprule
Model & AUC & PR-AUC \\\\
\\midrule
"""
    
    for model in sorted(bootstrap_summaries.keys()):
        model_summary = bootstrap_summaries[model]
        model_str = model.upper()
        
        # Format AUC
        if 'auc' in model_summary:
            mean, ci_lower, ci_upper = model_summary['auc']
            auc_str = f"{mean:.3f} ({ci_lower:.3f}, {ci_upper:.3f})"
        else:
            auc_str = "---"
        
        # Format PR-AUC
        if 'pr_auc' in model_summary:
            mean, ci_lower, ci_upper = model_summary['pr_auc']
            pr_auc_str = f"{mean:.3f} ({ci_lower:.3f}, {ci_upper:.3f})"
        else:
            pr_auc_str = "---"
        
        latex += f"{model_str} & {auc_str} & {pr_auc_str} \\\\\n"
    
    latex += """\\bottomrule
\\end{tabular}
\\end{table}

% Bootstrap samples: B=5000
% Aggregation: Student-clustered bootstrap, macro-averaged over weeks 8-12
% Positive class: non-pass (y_nonpass = 1 - y_pass)
% Training: All 2013 module-presentations
% Testing: All 2014 module-presentations
"""
    
    output_file = output_dir / "forward_chaining_2013to2014.tex"
    output_file.write_text(latex, encoding='utf-8')
    print(f"LaTeX table saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Run forward chaining evaluation")
    parser.add_argument("--year-train", type=int, default=2013,
                       help="Training year")
    parser.add_argument("--year-test", type=int, default=2014,
                       help="Testing year")
    parser.add_argument("--start-week", type=int, default=2,
                       help="Start week for evaluation")
    parser.add_argument("--end-week", type=int, default=12,
                       help="End week for evaluation")
    parser.add_argument("--focus-start", type=int, default=8,
                       help="Start week for macro-averaging")
    parser.add_argument("--focus-end", type=int, default=12,
                       help="End week for macro-averaging")
    parser.add_argument("--models", nargs='+', default=['lr', 'xgb', 'rf'],
                       help="Models to evaluate")
    parser.add_argument("--bootstrap-samples", type=int, default=5000,
                       help="Number of bootstrap samples")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--output-dir", type=Path, default="outputs",
                       help="Output directory")
    
    args = parser.parse_args()
    
    # Create output directories
    fig_dir = args.output_dir / "figs"
    table_dir = args.output_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    
    # Week ranges
    eval_weeks = list(range(args.start_week, args.end_week + 1))
    focus_weeks = list(range(args.focus_start, args.focus_end + 1))
    
    # Print compliance banner
    print_compliance_banner(args.year_train, args.year_test, focus_weeks, args.seed)
    
    # Get MP splits
    train_mps, val_mps, test_mps = get_mp_splits_by_year(args.year_train, args.year_test)
    
    # Check data availability
    check_data_availability()
    
    # Evaluate each model
    results_by_model = {}
    
    for model in args.models:
        print(f"\nEvaluating model: {model.upper()}")
        model_results = []
        
        for week in eval_weeks:
            result = evaluate_week(
                train_mps, val_mps, test_mps, 
                week, model, args.seed
            )
            if result:
                model_results.append(result)
        
        results_by_model[model] = model_results
        
        if model_results:
            print(f"Completed {model}: {len(model_results)} weeks evaluated")
        else:
            print(f"No results for {model}")
    
    # Create plots
    print(f"\nGenerating plots...")
    create_plots(results_by_model, fig_dir)
    
    # Bootstrap analysis for focus weeks (8-12)
    print(f"\nRunning bootstrap analysis for weeks {focus_weeks}...")
    bootstrap_summaries = {}
    
    for model, results in results_by_model.items():
        # Filter to focus weeks and collect prediction data
        focus_results = [r for r in results if r['week'] in focus_weeks]
        if not focus_results:
            print(f"No focus week data for {model}")
            continue
        
        pred_data_list = [r['pred_data'] for r in focus_results]
        
        # Run bootstrap
        print(f"  {model}: {len(focus_results)} weeks, B={args.bootstrap_samples}")
        bootstrap_results = student_clustered_bootstrap(
            pred_data_list, n_bootstrap=args.bootstrap_samples, seed=args.seed
        )
        
        # Summarize
        summary = summarize_bootstrap_results(bootstrap_results)
        bootstrap_summaries[model] = summary
        
        # Print summary
        if 'auc' in summary:
            mean, ci_lower, ci_upper = summary['auc']
            print(f"    AUC: {mean:.3f} [{ci_lower:.3f}, {ci_upper:.3f}]")
        if 'pr_auc' in summary:
            mean, ci_lower, ci_upper = summary['pr_auc']
            print(f"    PR-AUC: {mean:.3f} [{ci_lower:.3f}, {ci_upper:.3f}]")
    
    # Create LaTeX table
    print(f"\nGenerating LaTeX table...")
    create_latex_table(bootstrap_summaries, table_dir)
    
    print("\nForward chaining analysis complete!")
    print(f"Outputs saved to:")
    print(f"  Plots: {fig_dir}")
    print(f"  Tables: {table_dir}")


if __name__ == "__main__":
    main()