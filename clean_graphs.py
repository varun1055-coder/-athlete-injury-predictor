"""
Clean Separate Graphs for Sport-wise and Gender-wise Performance
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

def create_clean_sport_graph():
    """Create clean sport-wise performance graph"""
    
    # Load data
    predictions = pd.read_csv('results/predictions_log.csv')
    
    # Filter only actual sports (not SAFE/RISKY/MEDIUM labels)
    sports_data = predictions[predictions['movement'].isin(['football', 'pickleball', 'rugby', 'skydiving', 'water-diving'])]
    
    # Calculate metrics per sport
    sport_stats = sports_data.groupby('movement').agg({
        'prediction': lambda x: (x == 'risky').sum() / len(x) * 100,
        'risk_score': 'mean',
        'athlete_id': 'count'
    }).round(2)
    
    sport_stats.columns = ['Risk_Percentage', 'Average_Risk_Score', 'Sample_Count']
    sport_stats = sport_stats.sort_values('Risk_Percentage', ascending=False)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('#F8F9FA')
    
    # Colors
    colors = ['#E74C3C', '#E67E22', '#F39C12', '#3498DB', '#2ECC71']
    
    # Bar chart
    sports = sport_stats.index.tolist()
    values = sport_stats['Risk_Percentage'].tolist()
    
    bars = ax.bar(sports, values, color=colors, edgecolor='white', 
                  linewidth=3, alpha=0.9, width=0.6)
    
    # Add value labels
    for bar, val, score, count in zip(bars, values, sport_stats['Average_Risk_Score'], sport_stats['Sample_Count']):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{val:.1f}%\n(Score: {score:.2f})\nn={int(count)}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # Labels and title
    ax.set_xlabel('Sport Type', fontsize=16, fontweight='bold', color='#2C3E50')
    ax.set_ylabel('Injury Risk Percentage (%)', fontsize=16, fontweight='bold', color='#2C3E50')
    ax.set_title('Sport-wise Injury Risk Performance', fontsize=20, fontweight='bold', 
                 color='#2C3E50', pad=20)
    
    # Styling
    ax.tick_params(labelsize=13, colors='#2C3E50')
    ax.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=1.5)
    ax.set_ylim([0, max(values) + 20])
    
    # Reference line
    ax.axhline(y=50, color='#95A5A6', linestyle='--', linewidth=2, alpha=0.7, label='50% Threshold')
    ax.legend(fontsize=12, loc='upper right')
    
    # Border
    for spine in ax.spines.values():
        spine.set_edgecolor('#34495E')
        spine.set_linewidth(2)
    
    plt.tight_layout()
    plt.savefig('CLEAN_sport_performance.png', dpi=300, bbox_inches='tight', facecolor='white')
    print("✅ Created: CLEAN_sport_performance.png")
    plt.close()


def create_clean_gender_graph():
    """Create clean gender-wise performance graph"""
    
    # Load data
    predictions = pd.read_csv('results/predictions_log.csv')
    
    # Filter only M/F genders (not age numbers)
    gender_data = predictions[predictions['gender'].isin(['M', 'F'])]
    
    # Calculate metrics per gender
    gender_stats = gender_data.groupby('gender').agg({
        'prediction': lambda x: (x == 'risky').sum() / len(x) * 100,
        'risk_score': 'mean',
        'athlete_id': 'count'
    }).round(2)
    
    gender_stats.columns = ['Risk_Percentage', 'Average_Risk_Score', 'Sample_Count']
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('#F8F9FA')
    
    # Colors
    colors = {'M': '#3498DB', 'F': '#E74C3C'}
    
    # Bar chart
    genders = gender_stats.index.tolist()
    values = gender_stats['Risk_Percentage'].tolist()
    bar_colors = [colors[g] for g in genders]
    
    bars = ax.bar(genders, values, color=bar_colors, edgecolor='white', 
                  linewidth=3, alpha=0.9, width=0.5)
    
    # Add value labels
    for bar, val, score, count in zip(bars, values, gender_stats['Average_Risk_Score'], gender_stats['Sample_Count']):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 3,
                f'{val:.1f}%\n(Score: {score:.2f})\nn={int(count)}',
                ha='center', va='bottom', fontsize=14, fontweight='bold')
    
    # Labels and title
    ax.set_xlabel('Gender', fontsize=16, fontweight='bold', color='#2C3E50')
    ax.set_ylabel('Injury Risk Percentage (%)', fontsize=16, fontweight='bold', color='#2C3E50')
    ax.set_title('Gender-wise Injury Risk Performance', fontsize=20, fontweight='bold', 
                 color='#2C3E50', pad=20)
    
    # Styling
    ax.tick_params(labelsize=14, colors='#2C3E50')
    ax.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=1.5)
    ax.set_ylim([0, max(values) + 20])
    ax.set_xticklabels(['Male', 'Female'], fontsize=14)
    
    # Reference line
    ax.axhline(y=50, color='#95A5A6', linestyle='--', linewidth=2, alpha=0.7, label='50% Threshold')
    ax.legend(fontsize=12, loc='upper right')
    
    # Border
    for spine in ax.spines.values():
        spine.set_edgecolor('#34495E')
        spine.set_linewidth(2)
    
    plt.tight_layout()
    plt.savefig('CLEAN_gender_performance.png', dpi=300, bbox_inches='tight', facecolor='white')
    print("✅ Created: CLEAN_gender_performance.png")
    plt.close()


def create_sport_risk_score_graph():
    """Create sport risk score comparison"""
    
    predictions = pd.read_csv('results/predictions_log.csv')
    sports_data = predictions[predictions['movement'].isin(['football', 'pickleball', 'rugby', 'skydiving', 'water-diving'])]
    
    sport_scores = sports_data.groupby('movement')['risk_score'].agg(['mean', 'std', 'count']).round(3)
    sport_scores = sport_scores.sort_values('mean', ascending=False)
    
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('#F8F9FA')
    
    colors = ['#E74C3C', '#E67E22', '#F39C12', '#3498DB', '#2ECC71']
    
    # Bar with error bars
    sports = sport_scores.index.tolist()
    means = sport_scores['mean'].tolist()
    stds = sport_scores['std'].fillna(0).tolist()
    
    bars = ax.bar(sports, means, yerr=stds, color=colors, edgecolor='white',
                  linewidth=3, alpha=0.9, width=0.6, capsize=10, 
                  error_kw={'linewidth': 2.5, 'ecolor': '#34495E'})
    
    # Add labels
    for bar, mean, std, count in zip(bars, means, stds, sport_scores['count']):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + std + 0.03,
                f'{mean:.3f}\nn={int(count)}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax.set_xlabel('Sport Type', fontsize=16, fontweight='bold', color='#2C3E50')
    ax.set_ylabel('Average Risk Score', fontsize=16, fontweight='bold', color='#2C3E50')
    ax.set_title('Sport-wise Average Risk Score (with Std Dev)', fontsize=20, fontweight='bold',
                 color='#2C3E50', pad=20)
    
    ax.tick_params(labelsize=13, colors='#2C3E50')
    ax.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=1.5)
    ax.set_ylim([0, 1.1])
    
    for spine in ax.spines.values():
        spine.set_edgecolor('#34495E')
        spine.set_linewidth(2)
    
    plt.tight_layout()
    plt.savefig('CLEAN_sport_risk_scores.png', dpi=300, bbox_inches='tight', facecolor='white')
    print("✅ Created: CLEAN_sport_risk_scores.png")
    plt.close()


if __name__ == "__main__":
    print("\n" + "="*60)
    print("CREATING CLEAN SEPARATE GRAPHS")
    print("="*60 + "\n")
    
    create_clean_sport_graph()
    create_clean_gender_graph()
    create_sport_risk_score_graph()
    
    print("\n" + "="*60)
    print("✅ All clean graphs created!")
    print("="*60 + "\n")
