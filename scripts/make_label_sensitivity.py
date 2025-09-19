#!/usr/bin/env python3
"""
Label Sensitivity Analysis for OULAD Early Warning System

Creates separate binary classification tasks for Fail vs (Pass/Distinction/Withdrawn) 
and Withdrawn vs (Pass/Distinction/Fail), then evaluates using the same leakage-free 
protocol as the main benchmark.

G1-G4 Compliance:
- G1: No temporal leakage (week-by-week evaluation)
- G2: MP holdout (using existing splits.json)
- G3: Weekly reporting (AUC, PR-AUC, Brier, ECE, P@5%, P@10%, R@5%, R@10%)
- G4: Reproducibility (seeded, preserved outputs)
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

import duckdb

# Global paths
SCRIPT_DIR = Path(__file__).parent
ROOT_DIR = SCRIPT_DIR.parent
PARQ_DIR = ROOT_DIR / "parquet"
OUT_DIR = ROOT_DIR / "outputs"


def print_compliance_banner(context: str = "Label Sensitivity Analysis", 
                          splits_file: str = "splits_original.json", 
                          weeks_range: str = "2-12", 
                          seed: int = 42, 
                          output_paths: list = None):
    """Print G1-G4 compliance banner for label sensitivity analysis."""
    print("=" * 80)
    print("🔒 COMPLIANT: G1-G4 Label Sensitivity Analysis")
    print("=" * 80)
    print("G1 ✅ No temporal leakage: Week-by-week evaluation with cutoff at week t")
    print("G2 ✅ MP holdout: Using preserved splits.json with proper train/val/test MPs")
    print("G3 ✅ Weekly reporting: AUC, PR-AUC, Brier, ECE, P@5%, P@10%, R@5%, R@10%")
    print("G4 ✅ Reproducibility: Fixed seeds, preserved outputs, documented protocol")
    print()
    print("📁 Key paths:")
    print(f"   - Splits: {splits_file}")
    print(f"   - Labels: fail_labels.parquet, withdrawn_labels.parquet") 
    print(f"   - Features: parquet/features_week_*.parquet")
    print(f"   - Weeks: {weeks_range}")
    print(f"   - Seed: {seed} (fixed for reproducibility)")
    if output_paths:
        for path in output_paths:
            print(f"   - Output: {path}")
    print("=" * 80)
    print()


def connect_duckdb() -> duckdb.DuckDBPyConnection:
    """Connect to DuckDB with extensions enabled."""
    con = duckdb.connect("work.duckdb")
    return con


def ensure_dirs():
    """Ensure output directories exist."""
    (OUT_DIR / "tables").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "figs").mkdir(parents=True, exist_ok=True)


def build_split_labels():
    """
    Create separate binary classification tasks:
    (A) y_fail = 1 if final_result == 'Fail', else 0
    (B) y_withdraw = 1 if final_result == 'Withdrawn', else 0
    """
    print("🏗️ Building split labels for sensitivity analysis...")
    con = connect_duckdb()
    
    # Build fail labels (Fail vs Pass/Distinction/Withdrawn)
    print("   📋 Creating fail labels (Fail vs other outcomes)...")
    con.execute(f"""
        CREATE OR REPLACE TABLE fail_labels AS
        SELECT code_module, code_presentation, id_student,
               CASE WHEN LOWER(final_result) = 'fail' THEN 1 ELSE 0 END AS y_fail,
               final_result
        FROM parquet_scan('{(PARQ_DIR / 'studentInfo.parquet').as_posix()}');
    """)
    
    # Build withdrawn labels (Withdrawn vs Pass/Distinction/Fail)
    print("   📋 Creating withdrawn labels (Withdrawn vs other outcomes)...")
    con.execute(f"""
        CREATE OR REPLACE TABLE withdrawn_labels AS
        SELECT code_module, code_presentation, id_student,
               CASE WHEN LOWER(final_result) = 'withdrawn' THEN 1 ELSE 0 END AS y_withdraw,
               final_result
        FROM parquet_scan('{(PARQ_DIR / 'studentInfo.parquet').as_posix()}');
    """)
    
    # Save to parquet for reuse
    con.execute(f"""
        COPY fail_labels TO '{(PARQ_DIR / 'fail_labels.parquet').as_posix()}' 
        (FORMAT PARQUET, COMPRESSION ZSTD);
    """)
    
    con.execute(f"""
        COPY withdrawn_labels TO '{(PARQ_DIR / 'withdrawn_labels.parquet').as_posix()}' 
        (FORMAT PARQUET, COMPRESSION ZSTD);
    """)
    
    # Print statistics for both tasks
    for task, label_col in [("fail", "y_fail"), ("withdrawn", "y_withdraw")]:
        stats = con.execute(f"""
            SELECT 
                COUNT(*) AS total_students,
                SUM({label_col}) AS positive_labels,
                COUNT(*) - SUM({label_col}) AS negative_labels,
                ROUND(AVG({label_col}), 3) AS positive_ratio
            FROM {task}_labels;
        """).fetchone()
        
        total, pos, neg, pos_ratio = stats
        print(f"   ✅ {task.title()} task: {total:,} students")
        print(f"      Positive ({task}): {pos:,} ({pos_ratio:.1%})")
        print(f"      Negative (other): {neg:,} ({1-pos_ratio:.1%})")
    
    con.close()
    print("   💾 Labels saved to fail_labels.parquet and withdrawn_labels.parquet")


def load_snapshot_with_labels(con: duckdb.DuckDBPyConnection, mps: List[str], week: int, task: str) -> pd.DataFrame:
    """
    Load features and labels for given MPs at given week.
    
    Args:
        con: DuckDB connection
        mps: List of MP strings like ["BBB_2014J", "FFF_2013B", ...]
        week: Week number
        task: Task name ("fail" or "withdrawn")
        
    Returns:
        DataFrame with features and labels
    """
    if not mps:
        return pd.DataFrame()
    
    # Convert MP strings back to (module, presentation) pairs for SQL
    mp_pairs = []
    for mp in mps:
        parts = mp.split('_')
        if len(parts) == 2:
            mp_pairs.append((parts[0], parts[1]))
    
    if not mp_pairs:
        return pd.DataFrame()
    
    pairs_sql = ",".join([f"('{m}','{p}')" for m, p in mp_pairs])
    
    # Use same approach as main benchmark script
    label_col = "y_fail" if task == "fail" else "y_withdraw"
    q = f"""
    WITH snap AS (
      SELECT * FROM parquet_scan('{(PARQ_DIR / 'features_by_week/*/*/*/*.parquet').as_posix()}', union_by_name=true)
      WHERE week={week} AND (code_module, code_presentation) IN ({pairs_sql})
    )
    SELECT s.*, l.{label_col} as y, l.final_result
    FROM snap s
    JOIN parquet_scan('{(PARQ_DIR / f'{task}_labels.parquet').as_posix()}') l
      USING(code_module, code_presentation, id_student);
    """
    
    return con.execute(q).df()


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE)."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = y_true[in_bin].mean()
            avg_confidence_in_bin = y_prob[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    
    return ece


def compute_topk_metrics(y_true: np.ndarray, y_prob: np.ndarray, k_pcts: List[float] = [0.05, 0.10]) -> Dict[str, float]:
    """Compute top-k precision and recall metrics."""
    metrics = {}
    n_samples = len(y_true)
    
    for k_pct in k_pcts:
        k = max(1, int(n_samples * k_pct))
        
        # Get indices of top-k predictions
        top_k_indices = np.argsort(y_prob)[-k:]
        
        # Compute precision@k and recall@k
        precision_k = y_true[top_k_indices].mean()
        recall_k = y_true[top_k_indices].sum() / max(1, y_true.sum())
        
        metrics[f'P@{int(k_pct*100)}%'] = precision_k
        metrics[f'R@{int(k_pct*100)}%'] = recall_k
    
    return metrics


def evaluate_task_by_week(task: str, start_week: int = 2, end_week: int = 12, 
                         model: str = "lr", save_preds: bool = True) -> pd.DataFrame:
    """
    Evaluate a single binary task (fail or withdrawn) week by week.
    
    Args:
        task: Either "fail" or "withdrawn"
        start_week: Starting week for evaluation
        end_week: Ending week for evaluation  
        model: Model type ("lr", "xgb", "rf")
        save_preds: Whether to save predictions
        
    Returns:
        DataFrame with weekly metrics
    """
    print(f"📊 Evaluating {task} task with {model.upper()} model (weeks {start_week}-{end_week})...")
    
    con = connect_duckdb()
    
    # Load splits
    splits_path = ROOT_DIR / "splits_original.json"
    if not splits_path.exists():
        raise FileNotFoundError("splits_original.json not found. Run 'make_splits' first.")
    
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    
    # Convert splits format: [[module, presentation], ...] to ["module_presentation", ...]
    train_mps = [f"{m}_{p}" for m, p in splits["train"]]
    val_mps = [f"{m}_{p}" for m, p in splits["val"]]
    test_mps = [f"{m}_{p}" for m, p in splits["test"]]
    
    print(f"   🎯 Train MPs: {train_mps}")
    print(f"   🎯 Val MPs: {val_mps}")  
    print(f"   🎯 Test MPs: {test_mps}")
    
    # Choose label column based on task
    label_col = f"y_{task}"
    label_table = f"{task}_labels"
    
    metrics_list = []
    
    for week in range(start_week, end_week + 1):
        print(f"   📅 Week {week}...")
        
        # Load training, validation, and test sets using snapshot approach
        df_train = load_snapshot_with_labels(con, train_mps, week, task)
        df_val = load_snapshot_with_labels(con, val_mps, week, task)
        df_test = load_snapshot_with_labels(con, test_mps, week, task)
        
        if len(df_train) == 0 or len(df_test) == 0:
            print(f"      ⚠️ Insufficient data for week {week}, skipping...")
            continue
        
        # Prepare features (exclude metadata and labels)
        feature_cols = [col for col in df_train.columns 
                       if col not in ['y', 'final_result', 'code_module', 'code_presentation', 'id_student']]
        
        X_train = df_train[feature_cols].fillna(0)
        y_train = df_train['y'].values
        
        X_val = df_val[feature_cols].fillna(0)
        y_val = df_val['y'].values
        
        X_test = df_test[feature_cols].fillna(0)
        y_test = df_test['y'].values
        
        # Check for positive cases
        if y_train.sum() == 0 or y_test.sum() == 0:
            print(f"      ⚠️ No positive cases in week {week}, skipping...")
            continue
        
        # Train model based on type
        if model == "lr":
            # Logistic Regression with scaling
            scaler = StandardScaler(with_mean=False)
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)
            X_test_scaled = scaler.transform(X_test)
            
            clf = LogisticRegression(
                penalty='l1', solver='saga', max_iter=300, 
                random_state=42, class_weight='balanced'
            )
            clf.fit(X_train_scaled, y_train)
            
            # Calibrate on validation set
            cal_clf = CalibratedClassifierCV(clf, method='isotonic', cv='prefit')
            cal_clf.fit(X_val_scaled, y_val)
            
            # Predict on test set
            y_prob = cal_clf.predict_proba(X_test_scaled)[:, 1]
            
        elif model == "xgb" and HAS_XGB:
            # XGBoost
            clf = xgb.XGBClassifier(
                tree_method='hist', max_depth=6, n_estimators=400,
                learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=2, random_state=42, eval_metric='logloss',
                scale_pos_weight=len(y_train) / max(1, y_train.sum()) - 1
            )
            clf.fit(X_train, y_train)
            
            # Calibrate on validation set
            cal_clf = CalibratedClassifierCV(clf, method='isotonic', cv='prefit')
            cal_clf.fit(X_val, y_val)
            
            # Predict on test set
            y_prob = cal_clf.predict_proba(X_test)[:, 1]
            
        elif model == "rf":
            # Random Forest
            clf = RandomForestClassifier(
                n_estimators=500, class_weight='balanced',
                n_jobs=-1, random_state=42
            )
            clf.fit(X_train, y_train)
            
            # Calibrate on validation set
            cal_clf = CalibratedClassifierCV(clf, method='isotonic', cv='prefit')
            cal_clf.fit(X_val, y_val)
            
            # Predict on test set
            y_prob = cal_clf.predict_proba(X_test)[:, 1]
            
        else:
            raise ValueError(f"Unknown model: {model}")
        
        # Compute metrics
        try:
            auc = roc_auc_score(y_test, y_prob)
            pr_auc = average_precision_score(y_test, y_prob)
            brier = brier_score_loss(y_test, y_prob)
            ece = compute_ece(y_test, y_prob)
            
            # Top-k metrics
            topk_metrics = compute_topk_metrics(y_test, y_prob, [0.05, 0.10])
            
            metrics = {
                'task': task,
                'model': model,
                'week': week,
                'auc': auc,
                'pr_auc': pr_auc,
                'brier': brier,
                'ece': ece,
                'n_test': len(y_test),
                'pos_test': int(y_test.sum()),
                'prevalence': y_test.mean(),
                **topk_metrics
            }
            
            metrics_list.append(metrics)
            
            print(f"      ✅ AUC={auc:.3f}, PR-AUC={pr_auc:.3f}, Brier={brier:.3f}, ECE={ece:.3f}")
            print(f"         P@5%={topk_metrics['P@5%']:.3f}, P@10%={topk_metrics['P@10%']:.3f}")
            print(f"         R@5%={topk_metrics['R@5%']:.3f}, R@10%={topk_metrics['R@10%']:.3f}")
            print(f"         n_test={len(y_test)}, pos={int(y_test.sum())} ({y_test.mean():.1%})")
            
            # Save predictions if requested
            if save_preds:
                pred_dir = OUT_DIR / "preds_sensitivity"
                pred_dir.mkdir(exist_ok=True)
                
                pred_df = pd.DataFrame({
                    'code_module': df_test['code_module'],
                    'code_presentation': df_test['code_presentation'], 
                    'id_student': df_test['id_student'],
                    'y_true': y_test,
                    'y_prob': y_prob,
                    'final_result': df_test['final_result']
                })
                
                pred_path = pred_dir / f"test_week_{task}_{model}_{week}.parquet"
                pred_df.to_parquet(pred_path, compression='zstd')
                
        except Exception as e:
            print(f"      ❌ Error computing metrics for week {week}: {e}")
            continue
    
    con.close()
    
    if metrics_list:
        return pd.DataFrame(metrics_list)
    else:
        return pd.DataFrame()


def student_clustered_bootstrap(df_preds: pd.DataFrame, B: int = 5000, seed: int = 42) -> Dict[str, Tuple[float, float]]:
    """
    Perform student-clustered bootstrap for confidence intervals.
    
    Args:
        df_preds: DataFrame with columns ['id_student', 'y_true', 'y_prob', ...]
        B: Number of bootstrap samples
        seed: Random seed
        
    Returns:
        Dictionary with metric -> (lower_ci, upper_ci) mappings
    """
    np.random.seed(seed)
    
    # Get unique students
    students = df_preds['id_student'].unique()
    n_students = len(students)
    
    bootstrap_metrics = []
    
    for b in range(B):
        # Resample students with replacement
        boot_students = np.random.choice(students, size=n_students, replace=True)
        
        # Get all predictions for these students
        boot_indices = df_preds['id_student'].isin(boot_students)
        boot_df = df_preds[boot_indices].copy()
        
        if len(boot_df) == 0 or boot_df['y_true'].sum() == 0:
            continue
            
        # Compute metrics for this bootstrap sample
        try:
            y_true = boot_df['y_true'].values
            y_prob = boot_df['y_prob'].values
            
            auc = roc_auc_score(y_true, y_prob)
            pr_auc = average_precision_score(y_true, y_prob)
            brier = brier_score_loss(y_true, y_prob)
            ece = compute_ece(y_true, y_prob)
            
            # Top-k metrics
            topk = compute_topk_metrics(y_true, y_prob, [0.05, 0.10])
            
            bootstrap_metrics.append({
                'auc': auc,
                'pr_auc': pr_auc, 
                'brier': brier,
                'ece': ece,
                **topk
            })
            
        except Exception:
            continue
    
    # Compute confidence intervals
    if not bootstrap_metrics:
        return {}
    
    boot_df = pd.DataFrame(bootstrap_metrics)
    ci_results = {}
    
    for metric in boot_df.columns:
        values = boot_df[metric].values
        lower, upper = np.percentile(values, [2.5, 97.5])
        ci_results[metric] = (lower, upper)
    
    return ci_results


def analyze_weeks_8_12(models: List[str] = ["lr", "xgb", "rf"]) -> pd.DataFrame:
    """
    Analyze both tasks for weeks 8-12 with bootstrap confidence intervals.
    
    Args:
        models: List of models to evaluate
        
    Returns:
        Combined DataFrame with metrics and CIs
    """
    print(f"\n🔬 Analyzing weeks 8-12 with bootstrap CIs...")
    print(f"   Models: {models}")
    print(f"   Tasks: fail, withdrawn")
    
    all_results = []
    
    for task in ["fail", "withdrawn"]:
        print(f"\n📊 Task: {task}")
        
        for model in models:
            if model == "xgb" and not HAS_XGB:
                print(f"   ⚠️ Skipping {model} (XGBoost not available)")
                continue
                
            print(f"   🤖 Model: {model}")
            
            # Evaluate weeks 8-12
            metrics_df = evaluate_task_by_week(
                task=task, start_week=8, end_week=12, 
                model=model, save_preds=True
            )
            
            if metrics_df.empty:
                print(f"      ❌ No results for {task} task with {model} model")
                continue
            
            # Load all predictions for weeks 8-12
            pred_dir = OUT_DIR / "preds_sensitivity"
            all_preds = []
            
            for week in range(8, 13):
                pred_path = pred_dir / f"test_week_{task}_{model}_{week}.parquet"
                if pred_path.exists():
                    week_df = pd.read_parquet(pred_path)
                    week_df['week'] = week
                    all_preds.append(week_df)
            
            if not all_preds:
                print(f"      ❌ No predictions found for bootstrap analysis")
                continue
            
            # Combine all predictions
            combined_preds = pd.concat(all_preds, ignore_index=True)
            
            # Compute bootstrap CIs
            print(f"      🔄 Computing bootstrap CIs (B=5000)...")
            ci_results = student_clustered_bootstrap(combined_preds, B=5000, seed=42)
            
            if not ci_results:
                print(f"      ❌ Bootstrap analysis failed")
                continue
            
            # Aggregate metrics across weeks 8-12
            agg_metrics = metrics_df.mean(numeric_only=True)
            
            result = {
                'task': task,
                'model': model.upper(),
                'weeks': '8-12',
                'auc_mean': agg_metrics['auc'],
                'pr_auc_mean': agg_metrics['pr_auc'],
                'brier_mean': agg_metrics['brier'],
                'ece_mean': agg_metrics['ece'],
                'p5_mean': agg_metrics['P@5%'],
                'p10_mean': agg_metrics['P@10%'],
                'r5_mean': agg_metrics['R@5%'],
                'r10_mean': agg_metrics['R@10%'],
                'prevalence_mean': agg_metrics['prevalence'],
                'n_total': int(metrics_df['n_test'].sum()),
                'pos_total': int(metrics_df['pos_test'].sum())
            }
            
            # Add confidence intervals
            for metric in ['auc', 'pr_auc', 'brier', 'ece', 'P@5%', 'P@10%', 'R@5%', 'R@10%']:
                if metric in ci_results:
                    lower, upper = ci_results[metric]
                    result[f'{metric}_ci_lower'] = lower
                    result[f'{metric}_ci_upper'] = upper
            
            all_results.append(result)
            
            print(f"      ✅ AUC: {result['auc_mean']:.3f} [{ci_results.get('auc', (0,0))[0]:.3f}, {ci_results.get('auc', (0,0))[1]:.3f}]")
            print(f"         PR-AUC: {result['pr_auc_mean']:.3f} [{ci_results.get('pr_auc', (0,0))[0]:.3f}, {ci_results.get('pr_auc', (0,0))[1]:.3f}]")
    
    return pd.DataFrame(all_results)


def generate_latex_table(results_df: pd.DataFrame, output_path: Path):
    """Generate LaTeX table for label sensitivity results."""
    
    if results_df.empty:
        print("❌ No results to generate LaTeX table")
        return
    
    latex_lines = []
    
    # Table header
    latex_lines.append("\\begin{table}[t]")
    latex_lines.append("\\centering")
    latex_lines.append("\\small")
    latex_lines.append("\\begin{tabular}{llcccccc}")
    latex_lines.append("\\toprule")
    latex_lines.append("Task & Model & AUC & PR-AUC & Brier & ECE & P@5\\% & P@10\\% \\\\")
    latex_lines.append("\\midrule")
    
    # Group by task
    for task in ["fail", "withdrawn"]:
        task_data = results_df[results_df['task'] == task]
        
        if task_data.empty:
            continue
            
        for i, (_, row) in enumerate(task_data.iterrows()):
            # Task name only for first model
            task_label = task.title() if i == 0 else ""
            
            # Format metrics with CIs
            auc_str = f"{row['auc_mean']:.3f}"
            if 'auc_ci_lower' in row and pd.notna(row['auc_ci_lower']):
                auc_str += f" [{row['auc_ci_lower']:.3f}, {row['auc_ci_upper']:.3f}]"
            
            pr_auc_str = f"{row['pr_auc_mean']:.3f}"
            if 'pr_auc_ci_lower' in row and pd.notna(row['pr_auc_ci_lower']):
                pr_auc_str += f" [{row['pr_auc_ci_lower']:.3f}, {row['pr_auc_ci_upper']:.3f}]"
            
            brier_str = f"{row['brier_mean']:.3f}"
            if 'brier_ci_lower' in row and pd.notna(row['brier_ci_lower']):
                brier_str += f" [{row['brier_ci_lower']:.3f}, {row['brier_ci_upper']:.3f}]"
            
            ece_str = f"{row['ece_mean']:.3f}"
            if 'ece_ci_lower' in row and pd.notna(row['ece_ci_lower']):
                ece_str += f" [{row['ece_ci_lower']:.3f}, {row['ece_ci_upper']:.3f}]"
            
            p5_str = f"{row['p5_mean']:.3f}"
            if 'P@5%_ci_lower' in row and pd.notna(row['P@5%_ci_lower']):
                p5_str += f" [{row['P@5%_ci_lower']:.3f}, {row['P@5%_ci_upper']:.3f}]"
            
            p10_str = f"{row['p10_mean']:.3f}"
            if 'P@10%_ci_lower' in row and pd.notna(row['P@10%_ci_lower']):
                p10_str += f" [{row['P@10%_ci_lower']:.3f}, {row['P@10%_ci_upper']:.3f}]"
            
            latex_lines.append(
                f"{task_label} & {row['model']} & {auc_str} & {pr_auc_str} & {brier_str} & {ece_str} & {p5_str} & {p10_str} \\\\"
            )
        
        # Add separator between tasks
        if task != "withdrawn":
            latex_lines.append("\\midrule")
    
    # Table footer
    latex_lines.append("\\bottomrule")
    latex_lines.append("\\end{tabular}")
    latex_lines.append("\\caption{Label sensitivity analysis across binary tasks (weeks 8--12). ")
    latex_lines.append("Fail task: Fail vs other outcomes. Withdrawn task: Withdrawn vs other outcomes. ")
    latex_lines.append("Values show mean [95\\% CI] from student-clustered bootstrap (B=5000).}")
    latex_lines.append("\\label{tab:label_sensitivity}")
    latex_lines.append("\\end{table}")
    
    # Save to file
    latex_content = "\n".join(latex_lines)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(latex_content)
    
    print(f"📄 LaTeX table saved to: {output_path}")


def plot_decision_curves(models: List[str] = ["lr", "xgb", "rf"]):
    """Generate decision/net-benefit curves for both tasks."""
    
    print(f"\n📈 Generating decision curves for both tasks...")
    
    # Set up the plot
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    tasks = ["fail", "withdrawn"]
    colors = {'LR': '#1f77b4', 'XGB': '#ff7f0e', 'RF': '#2ca02c'}
    
    for task_idx, task in enumerate(tasks):
        ax = axes[task_idx]
        
        print(f"   📊 Task: {task}")
        
        # Load predictions for all models and weeks 8-12
        pred_dir = OUT_DIR / "preds_sensitivity"
        
        for model in models:
            if model == "xgb" and not HAS_XGB:
                continue
                
            all_preds = []
            
            for week in range(8, 13):
                pred_path = pred_dir / f"test_week_{task}_{model}_{week}.parquet"
                if pred_path.exists():
                    week_df = pd.read_parquet(pred_path)
                    all_preds.append(week_df)
            
            if not all_preds:
                print(f"      ⚠️ No predictions found for {model}")
                continue
            
            # Combine predictions
            combined_df = pd.concat(all_preds, ignore_index=True)
            y_true = combined_df['y_true'].values
            y_prob = combined_df['y_prob'].values
            
            # Compute decision curve
            thresholds = np.linspace(0, 1, 101)
            net_benefits = []
            
            prevalence = y_true.mean()
            
            for threshold in thresholds:
                # Classify as positive if probability >= threshold
                y_pred = (y_prob >= threshold).astype(int)
                
                # True positives and false positives
                tp = ((y_pred == 1) & (y_true == 1)).sum()
                fp = ((y_pred == 1) & (y_true == 0)).sum()
                
                # Net benefit calculation
                # Assume intervention cost is proportional to threshold
                if threshold == 0:
                    net_benefit = prevalence  # Treat all
                elif threshold == 1:
                    net_benefit = 0  # Treat none
                else:
                    # Net benefit = (TP/N) - (FP/N) * (threshold / (1 - threshold))
                    net_benefit = (tp / len(y_true)) - (fp / len(y_true)) * (threshold / (1 - threshold))
                
                net_benefits.append(net_benefit)
            
            # Plot decision curve
            ax.plot(thresholds, net_benefits, label=f'{model.upper()}', 
                   color=colors.get(model.upper(), 'gray'), linewidth=2)
        
        # Add reference lines
        # Treat all patients
        ax.axhline(y=combined_df['y_true'].mean(), color='gray', linestyle='--', 
                  alpha=0.7, label='Treat All')
        # Treat no patients
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.7, label='Treat None')
        
        # Formatting
        ax.set_xlabel('Risk Threshold')
        ax.set_ylabel('Net Benefit')
        ax.set_title(f'Decision Curve: {task.title()} Task')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1)
    
    plt.tight_layout()
    
    # Save plot
    output_path = OUT_DIR / "figs" / "decision_curves_split.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📈 Decision curves saved to: {output_path}")


def main():
    """Main function for label sensitivity analysis."""
    parser = argparse.ArgumentParser(description="Label Sensitivity Analysis for OULAD")
    parser.add_argument("--models", nargs='+', default=["lr", "xgb", "rf"],
                       choices=["lr", "xgb", "rf"], help="Models to evaluate")
    parser.add_argument("--skip-build", action="store_true", 
                       help="Skip building split labels (use existing)")
    parser.add_argument("--skip-eval", action="store_true",
                       help="Skip evaluation (use existing results)")
    
    args = parser.parse_args()
    
    # Print compliance banner
    output_paths = [
        "outputs/tables/label_sensitivity_weeks_8_12.tex",
        "outputs/figs/decision_curves_split.png"
    ]
    print_compliance_banner(
        context="Label Sensitivity Analysis",
        splits_file="splits_original.json",
        weeks_range="2-12",
        seed=42,
        output_paths=output_paths
    )
    
    # Ensure output directories exist
    ensure_dirs()
    
    # Step 1: Build split labels
    if not args.skip_build:
        build_split_labels()
    else:
        print("⏭️ Skipping label building (using existing labels)")
    
    # Step 2: Evaluate both tasks for weeks 2-12 (individual evaluation)
    if not args.skip_eval:
        print(f"\n🔍 Evaluating both tasks for weeks 2-12...")
        
        for task in ["fail", "withdrawn"]:
            for model in args.models:
                if model == "xgb" and not HAS_XGB:
                    print(f"⚠️ Skipping {model} (XGBoost not available)")
                    continue
                    
                # Evaluate full range
                metrics_df = evaluate_task_by_week(
                    task=task, start_week=2, end_week=12,
                    model=model, save_preds=True
                )
                
                if not metrics_df.empty:
                    # Save individual results
                    csv_path = OUT_DIR / "tables" / f"metrics_by_week_{task}_{model}.csv"
                    metrics_df.to_csv(csv_path, index=False)
                    print(f"💾 Saved metrics to: {csv_path}")
    else:
        print("⏭️ Skipping evaluation (using existing results)")
    
    # Step 3: Analyze weeks 8-12 with bootstrap CIs
    print(f"\n🎯 Focusing on weeks 8-12 with bootstrap analysis...")
    results_df = analyze_weeks_8_12(models=args.models)
    
    if not results_df.empty:
        # Save detailed results
        detailed_csv = OUT_DIR / "tables" / "label_sensitivity_detailed_weeks_8_12.csv"
        results_df.to_csv(detailed_csv, index=False)
        print(f"💾 Detailed results saved to: {detailed_csv}")
        
        # Generate LaTeX table
        latex_path = OUT_DIR / "tables" / "label_sensitivity_weeks_8_12.tex"
        generate_latex_table(results_df, latex_path)
        
        # Generate decision curves
        plot_decision_curves(models=args.models)
        
        # Print summary
        print(f"\n📊 LABEL SENSITIVITY ANALYSIS SUMMARY")
        print("=" * 60)
        print(f"   Tasks evaluated: Fail, Withdrawn")
        print(f"   Models: {', '.join([m.upper() for m in args.models if not (m == 'xgb' and not HAS_XGB)])}")
        print(f"   Weeks analyzed: 8-12")
        print(f"   Bootstrap samples: 5000")
        
        print(f"\n📋 Key Results:")
        for task in ["fail", "withdrawn"]:
            task_data = results_df[results_df['task'] == task]
            if not task_data.empty:
                print(f"   {task.title()} Task:")
                for _, row in task_data.iterrows():
                    auc_ci = f"[{row.get('auc_ci_lower', 0):.3f}, {row.get('auc_ci_upper', 0):.3f}]"
                    print(f"     {row['model']}: AUC={row['auc_mean']:.3f} {auc_ci}, "
                          f"PR-AUC={row['pr_auc_mean']:.3f}, Prevalence={row['prevalence_mean']:.1%}")
        
        print(f"\n💡 Files generated:")
        print(f"   📄 LaTeX table: {latex_path}")
        print(f"   📈 Decision curves: {OUT_DIR}/figs/decision_curves_split.png")
        print(f"   📊 Detailed CSV: {detailed_csv}")
        
    else:
        print("❌ No results generated")
    
    print(f"\n✅ Label sensitivity analysis completed!")


if __name__ == "__main__":
    main()