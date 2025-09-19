#!/usr/bin/env python3
"""Test the new top-k precision/recall functions"""

import numpy as np
import pandas as pd
import sys
import os

# Add current directory to path to import benchmark_oulad
sys.path.insert(0, os.getcwd())

from benchmark_oulad import topk_precision_recall, prevalence, topk_by_week_macro

def test_topk_precision_recall():
    """Test the topk_precision_recall function"""
    print("🧪 Testing topk_precision_recall...")
    
    # Test case 1: Simple case
    y_true = [1, 0, 1, 0, 1]  # 3 positives out of 5
    y_score = [0.9, 0.1, 0.8, 0.2, 0.7]  # Sorted: [0.9, 0.8, 0.7, 0.2, 0.1]
    # Top-2 (k_pct=0.4): indices [0, 2] -> y_true=[1, 1] -> 2 positives
    
    prec, rec = topk_precision_recall(y_true, y_score, k_pct=0.4)
    print(f"   Test 1: P@40%={prec:.3f}, R@40%={rec:.3f}")
    # Expected: P@k = 2/2 = 1.0, R@k = 2/3 = 0.667
    assert abs(prec - 1.0) < 1e-6, f"Expected precision=1.0, got {prec}"
    assert abs(rec - 2/3) < 1e-6, f"Expected recall=0.667, got {rec}"
    
    # Test case 2: No positives
    y_true = [0, 0, 0, 0]
    y_score = [0.8, 0.6, 0.4, 0.2]
    
    prec, rec = topk_precision_recall(y_true, y_score, k_pct=0.5)
    print(f"   Test 2: P@50%={prec:.3f}, R@50%={rec:.3f}")
    # Expected: P@k = 0/2 = 0.0, R@k = 0/0 = 0.0 (by definition)
    assert prec == 0.0, f"Expected precision=0.0, got {prec}"
    assert rec == 0.0, f"Expected recall=0.0, got {rec}"
    
    # Test case 3: Edge case - k_pct rounds up
    y_true = [1, 0, 0]  # 1 positive out of 3
    y_score = [0.9, 0.5, 0.1]
    
    prec, rec = topk_precision_recall(y_true, y_score, k_pct=0.4)  # ceil(0.4*3) = 2
    print(f"   Test 3: P@40%={prec:.3f}, R@40%={rec:.3f}")
    # Expected: P@k = 1/2 = 0.5, R@k = 1/1 = 1.0
    assert abs(prec - 0.5) < 1e-6, f"Expected precision=0.5, got {prec}"
    assert abs(rec - 1.0) < 1e-6, f"Expected recall=1.0, got {rec}"
    
    print("   ✅ topk_precision_recall tests passed!")

def test_prevalence():
    """Test the prevalence function"""
    print("🧪 Testing prevalence...")
    
    # Test case 1: Normal case
    y_true = [1, 0, 1, 0, 1]
    prev = prevalence(y_true)
    print(f"   Test 1: prevalence={prev:.3f}")
    assert abs(prev - 0.6) < 1e-6, f"Expected prevalence=0.6, got {prev}"
    
    # Test case 2: All zeros
    y_true = [0, 0, 0]
    prev = prevalence(y_true)
    print(f"   Test 2: prevalence={prev:.3f}")
    assert prev == 0.0, f"Expected prevalence=0.0, got {prev}"
    
    # Test case 3: Empty array
    y_true = []
    prev = prevalence(y_true)
    print(f"   Test 3: prevalence={prev}")
    assert np.isnan(prev), f"Expected prevalence=NaN, got {prev}"
    
    print("   ✅ prevalence tests passed!")

def test_topk_by_week_macro():
    """Test the topk_by_week_macro function"""
    print("🧪 Testing topk_by_week_macro...")
    
    # Create test data
    data = []
    np.random.seed(42)
    
    # Model 1, Week 8
    for i in range(100):
        data.append({
            'model': 'lr',
            'week': 8,
            'y_true': np.random.binomial(1, 0.3),  # 30% positive rate
            'y_proba': np.random.beta(2, 5)  # Random scores
        })
    
    # Model 1, Week 9
    for i in range(100):
        data.append({
            'model': 'lr', 
            'week': 9,
            'y_true': np.random.binomial(1, 0.4),  # 40% positive rate
            'y_proba': np.random.beta(3, 4)  # Random scores
        })
    
    # Model 2, Week 8
    for i in range(100):
        data.append({
            'model': 'xgb',
            'week': 8,
            'y_true': np.random.binomial(1, 0.25),  # 25% positive rate
            'y_proba': np.random.beta(1, 3)  # Random scores
        })
    
    df = pd.DataFrame(data)
    
    # Test macro averaging
    result_df = topk_by_week_macro(
        df, 
        k_pcts=(0.05, 0.10),
        y_col="y_true",
        p_col="y_proba", 
        week_col="week",
        group_cols=("model",),
        keep_weekly=False
    )
    
    print(f"   Result shape: {result_df.shape}")
    print(f"   Models: {result_df['model'].unique()}")
    print(f"   Metrics: {result_df['metric'].unique()}")
    
    # Should have 2 models × 5 metrics = 10 rows
    # Metrics: prevalence, precision_at_5pct, recall_at_5pct, precision_at_10pct, recall_at_10pct
    expected_metrics = {'prevalence', 'precision_at_5pct', 'recall_at_5pct', 
                       'precision_at_10pct', 'recall_at_10pct'}
    actual_metrics = set(result_df['metric'].unique())
    
    assert actual_metrics == expected_metrics, f"Expected metrics {expected_metrics}, got {actual_metrics}"
    assert len(result_df) == 10, f"Expected 10 rows, got {len(result_df)}"  # 2 models × 5 metrics
    
    # Test with weekly results
    result_weekly = topk_by_week_macro(
        df,
        k_pcts=(0.05, 0.10),
        keep_weekly=True
    )
    
    print(f"   Weekly result shape: {result_weekly.shape}")
    
    # Should have weekly results + macro results
    weekly_rows = result_weekly[result_weekly['week'] != 'macro']
    macro_rows = result_weekly[result_weekly['week'] == 'macro']
    
    print(f"   Weekly rows: {len(weekly_rows)}, Macro rows: {len(macro_rows)}")
    
    assert len(macro_rows) == 10, f"Expected 10 macro rows, got {len(macro_rows)}"
    
    print("   ✅ topk_by_week_macro tests passed!")

if __name__ == "__main__":
    print("🚀 Running top-k precision/recall tests...")
    print()
    
    test_topk_precision_recall()
    print()
    
    test_prevalence()
    print()
    
    test_topk_by_week_macro()
    print()
    
    print("🎉 All tests passed!")
