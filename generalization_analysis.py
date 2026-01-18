"""
Generalization Analysis - Sport-wise and Gender-wise Performance
Analyzes model performance across different sports and genders
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
import warnings
warnings.filterwarnings('ignore')

# Enhanced styling
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def load_prediction_data():
    """Load prediction results and training data"""
    print("="*70)
    print("LOADING GENERALIZATION DATA")
    print("="*70)
    
    # Load predictions log
    predictions = pd.read_csv('results/predictions_log.csv')
    print(f"\n✓ Loaded {len(predictions)} prediction records")
    
    # Load training data for reference
    training_data = pd.read_csv('data/pose_features.csv')
    print(f"✓ Loaded {len(training_data)} training samples")
    
    return predictions, training_data

def create_sport_wise_performance_graph(predictions):
    """Create comprehensive sport-wise performance visualization"""
    print("\n" + "="*70)
    print("GENERATING SPORT-WISE PERFORMANCE GRAPHS")
    print("="*70)
    
    # Calculate metrics per sport
    sport_stats = predictions.groupby('movement').agg({
        'prediction': lambda x: (x == 'risky').sum() / len(x) * 100,  # Risk percentage
        'risk_score': ['mean', 'std', 'min', 'max'],
        'athlete_id': 'count'
    }).round(2)
    
    sport_stats.columns = ['Risk_%', 'Mean_Risk', 'Std_Risk', 'Min_Risk', 'Max_Risk', 'Count']
    sport_stats = sport_stats.reset_index()
    
    print(f"\n✓ Analyzed {len(sport_stats)} different sports")
    print(f"\n{sport_stats.to_string(index=False)}")
    
    # Create figure with 3 subplots
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    # Define vibrant color palette
    colors = ['#3498DB', '#E74C3C', '#2ECC71', '#F39C12', '#9B59B6', '#1ABC9C']
    sport_colors = {sport: colors[i % len(colors)] for i, sport in enumerate(sport_stats['movement'])}
    
    # 1. Risk Percentage by Sport (Bar Chart)
    ax1 = fig.add_subplot(gs[0, 0])
    bars = ax1.bar(sport_stats['movement'], sport_stats['Risk_%'], 
                   color=[sport_colors[sport] for sport in sport_stats['movement']], 
                   edgecolor='white', linewidth=2, alpha=0.85)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax1.set_ylabel('Risk Percentage (%)', fontsize=13, fontweight='bold', color='#2C3E50')
    ax1.set_xlabel('Sport Type', fontsize=13, fontweight='bold', color='#2C3E50')
    ax1.set_title('Injury Risk Distribution Across Sports', fontsize=15, fontweight='bold', 
                  color='#2C3E50', pad=15)
    ax1.set_ylim([0, max(sport_stats['Risk_%']) + 15])
    ax1.tick_params(axis='x', rotation=45, labelsize=10)
    ax1.tick_params(axis='y', labelsize=10)
    ax1.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax1.set_facecolor('#F8F9FA')
    
    # Add horizontal reference line at 50%
    ax1.axhline(y=50, color='#E74C3C', linestyle='--', linewidth=2, alpha=0.6, label='50% Threshold')
    ax1.legend(loc='upper right', fontsize=10)
    
    # 2. Mean Risk Score by Sport (Box Plot style)
    ax2 = fig.add_subplot(gs[0, 1])
    
    # Create box plot data
    sport_names = sport_stats['movement'].tolist()
    positions = np.arange(len(sport_names))
    
    # Plot mean with error bars
    ax2.errorbar(positions, sport_stats['Mean_Risk'], yerr=sport_stats['Std_Risk'],
                fmt='o', markersize=12, capsize=8, capthick=2, linewidth=2.5,
                color='#2ECC71', ecolor='#95A5A6', elinewidth=2.5, markeredgecolor='white',
                markeredgewidth=2, alpha=0.9, label='Mean ± Std')
    
    # Add min-max range bars
    for i, (sport, row) in enumerate(sport_stats.iterrows()):
        ax2.vlines(i, row['Min_Risk'], row['Max_Risk'], colors='#3498DB', 
                  linewidth=8, alpha=0.3, label='Range' if i == 0 else '')
    
    ax2.set_xticks(positions)
    ax2.set_xticklabels(sport_names, rotation=45, ha='right')
    ax2.set_ylabel('Risk Score', fontsize=13, fontweight='bold', color='#2C3E50')
    ax2.set_xlabel('Sport Type', fontsize=13, fontweight='bold', color='#2C3E50')
    ax2.set_title('Risk Score Variability Across Sports', fontsize=15, fontweight='bold',
                 color='#2C3E50', pad=15)
    ax2.tick_params(labelsize=10)
    ax2.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax2.set_facecolor('#F8F9FA')
    ax2.legend(loc='upper right', fontsize=10)
    ax2.set_ylim([0, 1.0])
    
    # 3. Sample Count by Sport (Horizontal Bar Chart)
    ax3 = fig.add_subplot(gs[1, 0])
    bars = ax3.barh(sport_stats['movement'], sport_stats['Count'],
                   color=[sport_colors[sport] for sport in sport_stats['movement']],
                   edgecolor='white', linewidth=2, alpha=0.85)
    
    # Add value labels
    for bar in bars:
        width = bar.get_width()
        ax3.text(width + 1, bar.get_y() + bar.get_height()/2.,
                f'{int(width)}', ha='left', va='center', fontsize=11, fontweight='bold')
    
    ax3.set_xlabel('Number of Predictions', fontsize=13, fontweight='bold', color='#2C3E50')
    ax3.set_ylabel('Sport Type', fontsize=13, fontweight='bold', color='#2C3E50')
    ax3.set_title('Dataset Distribution Across Sports', fontsize=15, fontweight='bold',
                 color='#2C3E50', pad=15)
    ax3.tick_params(labelsize=10)
    ax3.grid(True, alpha=0.3, axis='x', linestyle='--')
    ax3.set_facecolor('#F8F9FA')
    
    # 4. Heatmap of Risk Levels
    ax4 = fig.add_subplot(gs[1, 1])
    
    # Prepare heatmap data (Risk categories: Low, Medium, High)
    heatmap_data = []
    for _, row in sport_stats.iterrows():
        # Categorize based on mean risk score
        low = 100 - row['Risk_%'] if row['Mean_Risk'] < 0.4 else 0
        medium = row['Risk_%'] if 0.4 <= row['Mean_Risk'] < 0.7 else 0
        high = row['Risk_%'] if row['Mean_Risk'] >= 0.7 else 100 - low - medium
        heatmap_data.append([low, medium, high])
    
    heatmap_df = pd.DataFrame(heatmap_data, 
                             columns=['Low Risk\n(0-40%)', 'Medium Risk\n(40-70%)', 'High Risk\n(70-100%)'],
                             index=sport_stats['movement'])
    
    # Create heatmap
    sns.heatmap(heatmap_df, annot=True, fmt='.1f', cmap='RdYlGn_r', 
               cbar_kws={'label': 'Percentage (%)'}, linewidths=2, linecolor='white',
               ax=ax4, vmin=0, vmax=100, annot_kws={'fontsize': 11, 'fontweight': 'bold'})
    
    ax4.set_title('Risk Level Distribution Heatmap', fontsize=15, fontweight='bold',
                 color='#2C3E50', pad=15)
    ax4.set_ylabel('Sport Type', fontsize=13, fontweight='bold', color='#2C3E50')
    ax4.set_xlabel('Risk Category', fontsize=13, fontweight='bold', color='#2C3E50')
    ax4.tick_params(labelsize=10)
    
    # Overall title
    fig.suptitle('Sport-wise Performance Analysis - BRG-Fusion Model Generalization', 
                fontsize=18, fontweight='bold', color='#2C3E50', y=0.98)
    
    # Save
    plt.savefig('sport_wise_performance.png', dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n✓ Sport-wise performance graph saved as 'sport_wise_performance.png'")
    plt.close()

def create_gender_wise_performance_graph(predictions):
    """Create comprehensive gender-wise performance visualization"""
    print("\n" + "="*70)
    print("GENERATING GENDER-WISE PERFORMANCE GRAPHS")
    print("="*70)
    
    # Calculate metrics per gender
    gender_stats = predictions.groupby('gender').agg({
        'prediction': lambda x: (x == 'risky').sum() / len(x) * 100,
        'risk_score': ['mean', 'std', 'min', 'max'],
        'athlete_id': 'count'
    }).round(2)
    
    gender_stats.columns = ['Risk_%', 'Mean_Risk', 'Std_Risk', 'Min_Risk', 'Max_Risk', 'Count']
    gender_stats = gender_stats.reset_index()
    
    print(f"\n✓ Analyzed {len(gender_stats)} gender categories")
    print(f"\n{gender_stats.to_string(index=False)}")
    
    # Create figure with 2x2 layout
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    fig.patch.set_facecolor('white')
    
    # Color scheme
    gender_colors = {'M': '#3498DB', 'F': '#E74C3C', 'Other': '#9B59B6'}
    colors = [gender_colors.get(g, '#95A5A6') for g in gender_stats['gender']]
    
    # 1. Risk Percentage Comparison (Grouped Bar)
    ax1.bar(gender_stats['gender'], gender_stats['Risk_%'], color=colors, 
           edgecolor='white', linewidth=3, alpha=0.85, width=0.6)
    
    # Add value labels
    for i, (gender, risk) in enumerate(zip(gender_stats['gender'], gender_stats['Risk_%'])):
        ax1.text(i, risk + 2, f'{risk:.1f}%', ha='center', va='bottom', 
                fontsize=14, fontweight='bold')
    
    ax1.set_ylabel('Risk Percentage (%)', fontsize=13, fontweight='bold', color='#2C3E50')
    ax1.set_xlabel('Gender', fontsize=13, fontweight='bold', color='#2C3E50')
    ax1.set_title('Injury Risk Distribution by Gender', fontsize=15, fontweight='bold',
                 color='#2C3E50', pad=15)
    ax1.set_ylim([0, max(gender_stats['Risk_%']) + 15])
    ax1.tick_params(labelsize=12)
    ax1.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax1.set_facecolor('#F8F9FA')
    ax1.axhline(y=50, color='gray', linestyle='--', linewidth=2, alpha=0.5)
    
    # 2. Mean Risk Score with Error Bars
    ax2.errorbar(range(len(gender_stats)), gender_stats['Mean_Risk'], 
                yerr=gender_stats['Std_Risk'], fmt='o', markersize=20, 
                capsize=10, capthick=3, linewidth=3, elinewidth=3,
                color='#2ECC71', ecolor='#95A5A6', markeredgecolor='white',
                markeredgewidth=3, alpha=0.9)
    
    # Add min-max range
    for i, row in gender_stats.iterrows():
        ax2.vlines(i, row['Min_Risk'], row['Max_Risk'], colors=colors[i], 
                  linewidth=12, alpha=0.3)
    
    ax2.set_xticks(range(len(gender_stats)))
    ax2.set_xticklabels(gender_stats['gender'])
    ax2.set_ylabel('Risk Score', fontsize=13, fontweight='bold', color='#2C3E50')
    ax2.set_xlabel('Gender', fontsize=13, fontweight='bold', color='#2C3E50')
    ax2.set_title('Mean Risk Score by Gender (with Std Dev)', fontsize=15, fontweight='bold',
                 color='#2C3E50', pad=15)
    ax2.tick_params(labelsize=12)
    ax2.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax2.set_facecolor('#F8F9FA')
    ax2.set_ylim([0, 1.0])
    
    # 3. Sample Distribution (Pie Chart)
    explode = [0.05] * len(gender_stats)
    wedges, texts, autotexts = ax3.pie(gender_stats['Count'], labels=gender_stats['gender'], 
                                       autopct='%1.1f%%', startangle=90, colors=colors,
                                       explode=explode, shadow=True, textprops={'fontsize': 12})
    
    # Enhance text
    for text in texts:
        text.set_fontsize(14)
        text.set_fontweight('bold')
        text.set_color('#2C3E50')
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontsize(12)
        autotext.set_fontweight('bold')
    
    ax3.set_title('Dataset Distribution by Gender', fontsize=15, fontweight='bold',
                 color='#2C3E50', pad=15)
    
    # 4. Gender-Sport Cross Analysis
    if 'movement' in predictions.columns:
        gender_sport = predictions.groupby(['gender', 'movement']).size().unstack(fill_value=0)
        
        # Create grouped bar chart
        x = np.arange(len(gender_sport.columns))
        width = 0.35 if len(gender_sport) == 2 else 0.25
        
        for i, (gender, row) in enumerate(gender_sport.iterrows()):
            offset = (i - len(gender_sport)/2 + 0.5) * width
            ax4.bar(x + offset, row.values, width, label=gender, 
                   color=gender_colors.get(gender, '#95A5A6'), alpha=0.85,
                   edgecolor='white', linewidth=1.5)
        
        ax4.set_xlabel('Sport Type', fontsize=13, fontweight='bold', color='#2C3E50')
        ax4.set_ylabel('Number of Athletes', fontsize=13, fontweight='bold', color='#2C3E50')
        ax4.set_title('Gender Distribution Across Sports', fontsize=15, fontweight='bold',
                     color='#2C3E50', pad=15)
        ax4.set_xticks(x)
        ax4.set_xticklabels(gender_sport.columns, rotation=45, ha='right')
        ax4.legend(title='Gender', fontsize=11, title_fontsize=12)
        ax4.tick_params(labelsize=10)
        ax4.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax4.set_facecolor('#F8F9FA')
    
    # Overall title
    fig.suptitle('Gender-wise Performance Analysis - BRG-Fusion Model Generalization',
                fontsize=18, fontweight='bold', color='#2C3E50', y=0.98)
    
    plt.tight_layout()
    plt.savefig('gender_wise_performance.png', dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n✓ Gender-wise performance graph saved as 'gender_wise_performance.png'")
    plt.close()

def create_combined_generalization_summary(predictions):
    """Create combined summary visualization"""
    print("\n" + "="*70)
    print("GENERATING COMBINED GENERALIZATION SUMMARY")
    print("="*70)
    
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # 1. Overall Risk Distribution
    ax1 = fig.add_subplot(gs[0, :2])
    
    # Group by sport and gender
    sport_gender = predictions.groupby(['movement', 'gender']).agg({
        'prediction': lambda x: (x == 'risky').sum() / len(x) * 100,
        'athlete_id': 'count'
    }).reset_index()
    sport_gender.columns = ['Sport', 'Gender', 'Risk_%', 'Count']
    
    # Pivot for grouped bar
    pivot_data = sport_gender.pivot(index='Sport', columns='Gender', values='Risk_%').fillna(0)
    
    pivot_data.plot(kind='bar', ax=ax1, color=['#3498DB', '#E74C3C', '#9B59B6'],
                   width=0.8, edgecolor='white', linewidth=2, alpha=0.85)
    
    ax1.set_ylabel('Risk Percentage (%)', fontsize=13, fontweight='bold', color='#2C3E50')
    ax1.set_xlabel('Sport Type', fontsize=13, fontweight='bold', color='#2C3E50')
    ax1.set_title('Risk Distribution: Sport × Gender', fontsize=15, fontweight='bold',
                 color='#2C3E50', pad=15)
    ax1.tick_params(axis='x', rotation=45, labelsize=11)
    ax1.tick_params(axis='y', labelsize=11)
    ax1.legend(title='Gender', fontsize=11, title_fontsize=12)
    ax1.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax1.set_facecolor('#F8F9FA')
    
    # 2. Risk Score Statistics Table
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis('off')
    
    # Overall statistics
    overall_stats = [
        ['Metric', 'Value'],
        ['Total Athletes', f"{predictions['athlete_id'].nunique()}"],
        ['Total Predictions', f"{len(predictions)}"],
        ['Overall Risk %', f"{(predictions['prediction'] == 'risky').sum() / len(predictions) * 100:.1f}%"],
        ['Mean Risk Score', f"{predictions['risk_score'].mean():.3f}"],
        ['Std Risk Score', f"{predictions['risk_score'].std():.3f}"],
        ['Sports Analyzed', f"{predictions['movement'].nunique()}"],
        ['Gender Categories', f"{predictions['gender'].nunique()}"]
    ]
    
    table = ax2.table(cellText=overall_stats, cellLoc='left', loc='center',
                     colWidths=[0.6, 0.4])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.5)
    
    # Style header
    for i in range(2):
        table[(0, i)].set_facecolor('#3498DB')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Alternate row colors
    for i in range(1, len(overall_stats)):
        for j in range(2):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#ECF0F1')
    
    ax2.set_title('Overall Statistics', fontsize=15, fontweight='bold',
                 color='#2C3E50', pad=15)
    
    # 3. Sport Risk Ranking
    ax3 = fig.add_subplot(gs[1, :])
    
    sport_risk = predictions.groupby('movement').agg({
        'risk_score': 'mean',
        'prediction': lambda x: (x == 'risky').sum() / len(x) * 100
    }).round(2)
    sport_risk.columns = ['Mean_Risk_Score', 'Risk_Percentage']
    sport_risk = sport_risk.sort_values('Risk_Percentage', ascending=True)
    
    # Horizontal bar with gradient
    colors_gradient = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(sport_risk)))
    bars = ax3.barh(sport_risk.index, sport_risk['Risk_Percentage'], 
                   color=colors_gradient, edgecolor='white', linewidth=2, alpha=0.85)
    
    # Add value labels
    for bar, score in zip(bars, sport_risk['Mean_Risk_Score']):
        width = bar.get_width()
        ax3.text(width + 1, bar.get_y() + bar.get_height()/2.,
                f'{width:.1f}% (score: {score:.2f})',
                ha='left', va='center', fontsize=11, fontweight='bold')
    
    ax3.set_xlabel('Risk Percentage (%)', fontsize=13, fontweight='bold', color='#2C3E50')
    ax3.set_ylabel('Sport Type', fontsize=13, fontweight='bold', color='#2C3E50')
    ax3.set_title('Sport Risk Ranking (Low to High)', fontsize=15, fontweight='bold',
                 color='#2C3E50', pad=15)
    ax3.tick_params(labelsize=11)
    ax3.grid(True, alpha=0.3, axis='x', linestyle='--')
    ax3.set_facecolor('#F8F9FA')
    ax3.set_xlim([0, max(sport_risk['Risk_Percentage']) + 15])
    
    # Overall title
    fig.suptitle('Comprehensive Generalization Analysis - Model Performance Across Demographics',
                fontsize=18, fontweight='bold', color='#2C3E50', y=0.98)
    
    plt.savefig('generalization_summary.png', dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n✓ Generalization summary saved as 'generalization_summary.png'")
    plt.close()

def main():
    """Main analysis pipeline"""
    print("\n" + "="*70)
    print("GENERALIZATION ANALYSIS - SPORT & GENDER PERFORMANCE")
    print("="*70)
    
    # Load data
    predictions, training = load_prediction_data()
    
    # Generate visualizations
    create_sport_wise_performance_graph(predictions)
    create_gender_wise_performance_graph(predictions)
    create_combined_generalization_summary(predictions)
    
    print("\n" + "="*70)
    print("📁 Generated Files:")
    print("  1. sport_wise_performance.png - 4-panel sport analysis")
    print("  2. gender_wise_performance.png - 4-panel gender analysis")
    print("  3. generalization_summary.png - Combined summary dashboard")
    print("="*70)
    
    print("\n✅ Generalization analysis complete!\n")

if __name__ == "__main__":
    main()
