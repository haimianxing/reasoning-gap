#!/usr/bin/env python3
"""
Recalculate Levene's test for variance equality between reasoning and knowledge
across 12 languages (data from Table 2 in main.tex).
"""

from scipy import stats
import numpy as np

# Data from Table 2 (tab:main_results)
# 12 languages: EN, ZH, JA, DE, FR, ES, RU, BN, TH, KO, SW, TE
languages = ['EN', 'ZH', 'JA', 'DE', 'FR', 'ES', 'RU',
             'BN', 'TH', 'KO',
             'SW', 'TE']

reasoning = [71.2, 90.4, 76.8, 74.0, 72.8, 65.2, 70.8,
              54.8, 58.8, 61.6,
              62.8, 39.6]

knowledge = [65.0, 64.0, 65.0, 67.0, 66.0, 69.0, 67.0,
             67.0, 61.0, 65.0,
             63.0, 60.0]

# Calculate sample variances (ddof=1 for sample variance)
reasoning_var = np.var(reasoning, ddof=1)
knowledge_var = np.var(knowledge, ddof=1)

# Levene's test for equality of variances
# F(1, N-2) where N = 24 (12 languages × 2 metrics)
stat, p_val = stats.levene(reasoning, knowledge)

# Calculate variance ratio
variance_ratio = reasoning_var / knowledge_var

print("=" * 60)
print("Levene's Test Recalculation for 12 Languages")
print("=" * 60)
print(f"\nSample Statistics:")
print(f"  Reasoning variance: {reasoning_var:.2f} (σ = {np.sqrt(reasoning_var):.2f})")
print(f"  Knowledge variance: {knowledge_var:.2f} (σ = {np.sqrt(knowledge_var):.2f})")
print(f"  Variance ratio: {variance_ratio:.1f}×")
print(f"\nLevene's Test:")
print(f"  F(1, 22) = {stat:.2f}")
print(f"  p = {p_val:.3f}")
print(f"\nInterpretation:")
if p_val < 0.001:
    print(f"  ✅ Significant at p < 0.001")
elif p_val < 0.01:
    print(f"  ✅ Significant at p < 0.01")
elif p_val < 0.05:
    print(f"  ✅ Significant at p < 0.05")
else:
    print(f"  ❌ Not significant (p ≥ 0.05)")
print(f"\nLaTeX format:")
print(f"  $F(1, 22) = {stat:.2f}$, $p = {p_val:.3f}$")
print("=" * 60)
