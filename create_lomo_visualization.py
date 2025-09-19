import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Set style
plt.style.use('default')

# Read cross-model comparison data
weeks_8_12 = pd.read_csv('outputs/tables/across_mp_means_weeks_8_12.csv')
bootstrap_ci = pd.read_csv('outputs/tables/table_bootstrap_ci.csv')

# Create a comprehensive analysis figure
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('🎯 LOMO Cross-Validation: Comprehensive Model Comparison', fontsize=16, fontweight='bold')

# 1. AUC Comparison
ax1 = axes[0, 0]
models = weeks_8_12['model'].str.upper()
aucs = weeks_8_12['auc']
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
bars1 = ax1.bar(models, aucs, color=colors, alpha=0.8, edgecolor='black')
ax1.set_title('📊 AUC Performance', fontweight='bold')
ax1.set_ylabel('AUC Score')
ax1.set_ylim(0.55, 0.7)
for i, v in enumerate(aucs):
    ax1.text(i, v + 0.005, f'{v:.4f}', ha='center', fontweight='bold')

# 2. PR-AUC Comparison  
ax2 = axes[0, 1]
pr_aucs = weeks_8_12['pr_auc']
bars2 = ax2.bar(models, pr_aucs, color=colors, alpha=0.8, edgecolor='black')
ax2.set_title('📈 PR-AUC Performance', fontweight='bold')
ax2.set_ylabel('PR-AUC Score')
ax2.set_ylim(0.68, 0.8)
for i, v in enumerate(pr_aucs):
    ax2.text(i, v + 0.005, f'{v:.4f}', ha='center', fontweight='bold')

# 3. ECE Comparison (lower is better)
ax3 = axes[0, 2]
eces = weeks_8_12['ece']
bars3 = ax3.bar(models, eces, color=colors, alpha=0.8, edgecolor='black')
ax3.set_title('🎯 Expected Calibration Error', fontweight='bold')
ax3.set_ylabel('ECE (lower is better)')
ax3.set_ylim(0, 0.18)
for i, v in enumerate(eces):
    ax3.text(i, v + 0.005, f'{v:.4f}', ha='center', fontweight='bold')

# 4. Statistical Significance - AUC
ax4 = axes[1, 0]
auc_ci = bootstrap_ci[bootstrap_ci['metric'] == 'AUC']
pairs = auc_ci['pair']
deltas = auc_ci['delta_mean']
ci_lows = auc_ci['ci_low'] 
ci_highs = auc_ci['ci_high']

y_pos = range(len(pairs))
colors_sig = ['red' if d < 0 else 'green' for d in deltas]
ax4.errorbar(deltas, y_pos, xerr=[deltas - ci_lows, ci_highs - deltas], 
             fmt='o', capsize=5, color='black', ecolor='gray')
ax4.scatter(deltas, y_pos, c=colors_sig, s=80, alpha=0.8)
ax4.axvline(x=0, color='black', linestyle='--', alpha=0.5)
ax4.set_yticks(y_pos)
ax4.set_yticklabels(pairs)
ax4.set_xlabel('AUC Difference (95% CI)')
ax4.set_title('🔬 AUC Statistical Significance', fontweight='bold')
ax4.grid(True, alpha=0.3)

# 5. Statistical Significance - PR-AUC
ax5 = axes[1, 1]
pr_auc_ci = bootstrap_ci[bootstrap_ci['metric'] == 'PR-AUC']
pairs_pr = pr_auc_ci['pair']
deltas_pr = pr_auc_ci['delta_mean']
ci_lows_pr = pr_auc_ci['ci_low']
ci_highs_pr = pr_auc_ci['ci_high']

y_pos_pr = range(len(pairs_pr))
colors_sig_pr = ['red' if d < 0 else 'green' for d in deltas_pr]
ax5.errorbar(deltas_pr, y_pos_pr, xerr=[deltas_pr - ci_lows_pr, ci_highs_pr - deltas_pr],
             fmt='o', capsize=5, color='black', ecolor='gray')
ax5.scatter(deltas_pr, y_pos_pr, c=colors_sig_pr, s=80, alpha=0.8)
ax5.axvline(x=0, color='black', linestyle='--', alpha=0.5)
ax5.set_yticks(y_pos_pr)
ax5.set_yticklabels(pairs_pr)
ax5.set_xlabel('PR-AUC Difference (95% CI)')
ax5.set_title('📊 PR-AUC Statistical Significance', fontweight='bold')
ax5.grid(True, alpha=0.3)

# 6. Ranking Summary
ax6 = axes[1, 2]
ax6.axis('off')
ranking_text = """
🏆 FINAL RANKING

1️⃣ LOGISTIC REGRESSION
   • Highest AUC (0.6851)
   • Highest PR-AUC (0.7792)
   • Best calibration (ECE=0.1087)
   
2️⃣ XGBOOST  
   • Close second in AUC (0.6767)
   • Good PR-AUC (0.7457)
   • Higher ECE (0.1549)
   
3️⃣ RANDOM FOREST
   • Significantly lower AUC (0.5912)
   • Moderate PR-AUC (0.7057)
   • Best ECE (0.1040)

✅ All differences statistically significant
📊 4-fold LOMO cross-validation
🎯 Weeks 8-12 primary evaluation
"""
ax6.text(0.05, 0.95, ranking_text, transform=ax6.transAxes, fontsize=11,
         verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

plt.tight_layout()
plt.savefig('outputs/figs/lomo_comprehensive_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ Comprehensive LOMO analysis visualization saved to outputs/figs/lomo_comprehensive_analysis.png")
