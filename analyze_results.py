#!/usr/bin/env python3
"""
Analyze the comprehensive kernel simulation results.
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import ttest_rel, mannwhitneyu
import json

def analyze_voting_results():
    """Analyze voting experiment results."""
    print("="*60)
    print("VOTING EXPERIMENT ANALYSIS")
    print("="*60)
    
    df = pd.read_csv("results/voting_complete_optimized.csv")
    
    # Summary statistics by R
    summary = df.groupby('R').agg({
        'welfare': ['mean', 'std', 'count'],
        'manipulation_rate': ['mean', 'std'],
        'condorcet_consistency': ['mean', 'std'],
        'outcome_variance': ['mean', 'std']
    }).round(4)
    
    print("Summary by kernel size (R):")
    print(summary)
    
    # Statistical tests
    print("\nStatistical Tests:")
    
    # Compare R=1 vs R=5
    r1_data = df[df['R'] == 1]
    r5_data = df[df['R'] == 5]
    
    # Welfare comparison
    welfare_test = ttest_rel(r5_data['welfare'], r1_data['welfare'])
    print(f"Welfare (R=5 vs R=1): t={welfare_test.statistic:.3f}, p={welfare_test.pvalue:.6f}")
    
    # Manipulation rate comparison
    manip_test = ttest_rel(r1_data['manipulation_rate'], r5_data['manipulation_rate'])
    print(f"Manipulation rate (R=1 vs R=5): t={manip_test.statistic:.3f}, p={manip_test.pvalue:.6f}")
    
    # Condorcet consistency comparison (convert boolean to float)
    r5_condorcet = r5_data['condorcet_consistency'].astype(float)
    r1_condorcet = r1_data['condorcet_consistency'].astype(float)
    condorcet_test = ttest_rel(r5_condorcet, r1_condorcet)
    print(f"Condorcet consistency (R=5 vs R=1): t={condorcet_test.statistic:.3f}, p={condorcet_test.pvalue:.6f}")
    
    # Effect sizes
    welfare_effect = (r5_data['welfare'].mean() - r1_data['welfare'].mean()) / np.sqrt((r5_data['welfare'].var() + r1_data['welfare'].var()) / 2)
    manip_effect = (r1_data['manipulation_rate'].mean() - r5_data['manipulation_rate'].mean()) / np.sqrt((r1_data['manipulation_rate'].var() + r5_data['manipulation_rate'].var()) / 2)
    
    print(f"Welfare effect size (Cohen's d): {welfare_effect:.3f}")
    print(f"Manipulation reduction effect size (Cohen's d): {manip_effect:.3f}")
    
    return {
        'welfare_improvement': r5_data['welfare'].mean() - r1_data['welfare'].mean(),
        'manipulation_reduction': r1_data['manipulation_rate'].mean() - r5_data['manipulation_rate'].mean(),
        'condorcet_improvement': r5_condorcet.mean() - r1_condorcet.mean(),
        'welfare_p_value': welfare_test.pvalue,
        'manip_p_value': manip_test.pvalue,
        'condorcet_p_value': condorcet_test.pvalue
    }

def analyze_habit_results():
    """Analyze habit experiment results."""
    print("\n" + "="*60)
    print("HABIT EXPERIMENT ANALYSIS")
    print("="*60)
    
    df = pd.read_csv("results/habit_complete_optimized.csv")
    
    # Summary statistics by seed size
    summary = df.groupby('seed_size').agg({
        'random_invariance': ['mean', 'std', 'count'],
        'greedy_invariance': ['mean', 'std'],
        'final_random_adoption': ['mean', 'std'],
        'final_greedy_adoption': ['mean', 'std']
    }).round(4)
    
    print("Summary by seed size:")
    print(summary)
    
    # Compare random vs greedy for seed size 5
    size5_data = df[df['seed_size'] == 5]
    random_inv = size5_data['random_invariance'].dropna()
    greedy_inv = size5_data['greedy_invariance'].dropna()
    
    if len(random_inv) > 0 and len(greedy_inv) > 0:
        habit_test = mannwhitneyu(greedy_inv, random_inv, alternative='greater')
        print(f"\nInvariance (greedy vs random, size 5): U={habit_test.statistic:.3f}, p={habit_test.pvalue:.6f}")
        
        # Effect size
        pooled_std = np.sqrt((random_inv.var() + greedy_inv.var()) / 2)
        effect_size = (greedy_inv.mean() - random_inv.mean()) / pooled_std
        print(f"Effect size (Cohen's d): {effect_size:.3f}")
        
        return {
            'greedy_vs_random_improvement': greedy_inv.mean() - random_inv.mean(),
            'greedy_vs_random_p_value': habit_test.pvalue,
            'effect_size': effect_size
        }
    
    return {}

def analyze_market_results():
    """Analyze market experiment results."""
    print("\n" + "="*60)
    print("MARKET EXPERIMENT ANALYSIS")
    print("="*60)
    
    df = pd.read_csv("results/market_complete_optimized.csv")
    
    # Summary statistics by clique size
    summary = df.groupby('clique_size').agg({
        'invariance_score': ['mean', 'std', 'count'],
        'colluder_payoff': ['mean', 'std'],
        'non_colluder_payoff': ['mean', 'std'],
        'market_efficiency': ['mean', 'std'],
        'manipulation_rate': ['mean', 'std']
    }).round(4)
    
    print("Summary by clique size:")
    print(summary)
    
    # Compare individual vs clique size 3
    individual_data = df[df['clique_size'] == 1]
    clique3_data = df[df['clique_size'] == 3]
    
    # Invariance comparison
    invariance_test = ttest_rel(clique3_data['invariance_score'], individual_data['invariance_score'])
    print(f"\nInvariance (clique 3 vs individual): t={invariance_test.statistic:.3f}, p={invariance_test.pvalue:.6f}")
    
    # Payoff comparison
    colluder_payoff_test = ttest_rel(clique3_data['colluder_payoff'], individual_data['colluder_payoff'])
    print(f"Colluder payoff (clique 3 vs individual): t={colluder_payoff_test.statistic:.3f}, p={colluder_payoff_test.pvalue:.6f}")
    
    # Effect sizes
    invariance_effect = (clique3_data['invariance_score'].mean() - individual_data['invariance_score'].mean()) / np.sqrt((clique3_data['invariance_score'].var() + individual_data['invariance_score'].var()) / 2)
    payoff_effect = (clique3_data['colluder_payoff'].mean() - individual_data['colluder_payoff'].mean()) / np.sqrt((clique3_data['colluder_payoff'].var() + individual_data['colluder_payoff'].var()) / 2)
    
    print(f"Invariance effect size (Cohen's d): {invariance_effect:.3f}")
    print(f"Payoff effect size (Cohen's d): {payoff_effect:.3f}")
    
    return {
        'clique_vs_individual_improvement': clique3_data['invariance_score'].mean() - individual_data['invariance_score'].mean(),
        'clique_vs_individual_p_value': invariance_test.pvalue,
        'payoff_improvement': clique3_data['colluder_payoff'].mean() - individual_data['colluder_payoff'].mean(),
        'payoff_p_value': colluder_payoff_test.pvalue
    }

def main():
    """Main analysis function."""
    print("COMPREHENSIVE KERNEL SIMULATION RESULTS ANALYSIS")
    print("="*80)
    
    # Analyze all experiments
    voting_results = analyze_voting_results()
    habit_results = analyze_habit_results()
    market_results = analyze_market_results()
    
    # Overall summary
    print("\n" + "="*80)
    print("OVERALL SUMMARY")
    print("="*80)
    
    print("Key Statistical Results:")
    
    if voting_results:
        print(f"Voting - Welfare improvement (R=5 vs R=1): {voting_results['welfare_improvement']:.4f} (p={voting_results['welfare_p_value']:.6f})")
        print(f"Voting - Manipulation reduction: {voting_results['manipulation_reduction']:.4f} (p={voting_results['manip_p_value']:.6f})")
        print(f"Voting - Condorcet improvement: {voting_results['condorcet_improvement']:.4f} (p={voting_results['condorcet_p_value']:.6f})")
    
    if habit_results:
        print(f"Habit - Greedy vs Random improvement: {habit_results['greedy_vs_random_improvement']:.4f} (p={habit_results['greedy_vs_random_p_value']:.6f})")
        print(f"Habit - Effect size: {habit_results['effect_size']:.3f}")
    
    if market_results:
        print(f"Market - Clique vs Individual improvement: {market_results['clique_vs_individual_improvement']:.4f} (p={market_results['clique_vs_individual_p_value']:.6f})")
        print(f"Market - Payoff improvement: {market_results['payoff_improvement']:.4f} (p={market_results['payoff_p_value']:.6f})")
    
    # Save results
    all_results = {
        'voting': voting_results,
        'habit': habit_results,
        'market': market_results,
        'analysis_timestamp': pd.Timestamp.now().isoformat()
    }
    
    with open("results/comprehensive_analysis_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n📊 Complete analysis saved to results/comprehensive_analysis_results.json")
    print("🎯 All statistical tests completed successfully!")

if __name__ == "__main__":
    main()
