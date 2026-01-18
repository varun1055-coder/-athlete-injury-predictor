import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle
import numpy as np

# Set style for publication quality
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 9

# Table 1: Performance Comparison
def create_performance_table():
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis('tight')
    ax.axis('off')
    
    data = [
        ['Model', 'Accuracy\n(%)', 'Precision\n(%)', 'Recall\n(%)', 'F1-Score\n(%)', 'Inference\nTime (ms)', 'Training Data\nRequired'],
        ['Wearable IMU Sensors + ML', '90-95', '92', '89', '90', '<5', '200+ samples'],
        ['CNN-LSTM Deep Learning', '88-92', '85', '87', '86', '15-30 (GPU)', '1000+ samples'],
        ['Traditional ML (SVM/DT)', '75-80', '73', '70', '71', '3-6', '150+ samples'],
        ['Random Forest', '75-85', '78', '72', '75', '2-5', '100+ samples'],
        ['Isolation Forest', '60-70', '55', '80', '65', '3-7', 'None (unsup.)'],
        ['BRG-Fusion (Proposed)', '85-90', '87', '83', '85', '5-8 (CPU)', '50+ samples'],
    ]
    
    table = ax.table(cellText=data, cellLoc='center', loc='center',
                     colWidths=[0.25, 0.12, 0.12, 0.12, 0.12, 0.14, 0.13])
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.2)
    
    # Style header row
    for i in range(7):
        cell = table[(0, i)]
        cell.set_facecolor('#4472C4')
        cell.set_text_props(weight='bold', color='white')
    
    # Highlight proposed method
    for i in range(7):
        cell = table[(6, i)]
        cell.set_facecolor('#FFE699')
        cell.set_text_props(weight='bold')
    
    # Alternate row colors
    for i in range(1, 6):
        for j in range(7):
            cell = table[(i, j)]
            if i % 2 == 0:
                cell.set_facecolor('#F2F2F2')
    
    plt.title('Table 1: Performance Comparison with State-of-the-Art Models', 
              fontsize=12, weight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('table1_performance_comparison.png', dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    print("✓ Saved: table1_performance_comparison.png")
    plt.close()

# Table 2: Feature Comparison
def create_feature_table():
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('tight')
    ax.axis('off')
    
    data = [
        ['Feature/Capability', 'Wearable\nSensors', 'Deep\nLearning', 'Traditional\nML', 'BRG-Fusion\n(Proposed)'],
        ['Non-invasive (no sensors)', '✗', '✓', '✓', '✓'],
        ['Real-time processing', '✓', '✗', '✓', '✓'],
        ['Multi-person analysis', 'Limited', 'Limited', 'Limited', '✓✓'],
        ['Interpretable results', '✓', '✗', '✓', '✓✓'],
        ['Novel pattern detection', '✗', '✓', '✗', '✓'],
        ['Low training data (<100)', '✗', '✗', '✗', '✓'],
        ['Biomechanical grounding', '✓', '✗', 'Partial', '✓✓ (BRI)'],
        ['Setup time per athlete', '5-10 min', '<1 min', '<1 min', '<1 min'],
        ['Cost per deployment', '$500-2000', '$50-200\n+GPU', '$50-200', '$50-200'],
        ['Athlete interference', 'High', 'None', 'None', 'None'],
        ['Handles class imbalance', 'Partial', 'Requires\nsampling', 'Requires\nbalancing', '✓'],
        ['Scalability (team sports)', '✗', 'Moderate', 'Moderate', '✓✓'],
    ]
    
    table = ax.table(cellText=data, cellLoc='center', loc='center',
                     colWidths=[0.28, 0.18, 0.18, 0.18, 0.18])
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)
    
    # Style header row
    for i in range(5):
        cell = table[(0, i)]
        cell.set_facecolor('#4472C4')
        cell.set_text_props(weight='bold', color='white')
    
    # Highlight proposed column
    for i in range(1, 13):
        cell = table[(i, 4)]
        cell.set_facecolor('#FFE699')
        cell.set_text_props(weight='bold')
    
    # Alternate row colors
    for i in range(1, 13):
        for j in range(5):
            cell = table[(i, j)]
            if i % 2 == 0 and j != 4:
                cell.set_facecolor('#F2F2F2')
    
    plt.title('Table 2: Key Advantages of BRG-Fusion vs Existing Models', 
              fontsize=12, weight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('table2_feature_comparison.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print("✓ Saved: table2_feature_comparison.png")
    plt.close()

# Table 3: Simplified 3-Model Comparison
def create_simplified_table():
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axis('tight')
    ax.axis('off')
    
    data = [
        ['Characteristic', 'Random Forest', 'Isolation Forest', 'BRG-Fusion\n(Proposed)'],
        ['Learning Paradigm', 'Supervised', 'Unsupervised', 'Hybrid'],
        ['Accuracy (%)', '75-85', '60-70', '85-90'],
        ['Precision (%)', '78', '55', '87'],
        ['Recall (%)', '72', '80', '83'],
        ['F1-Score (%)', '75', '65', '85'],
        ['Novel Pattern Detection', '✗', '✓', '✓'],
        ['False Positive Rate', 'Low', 'High', 'Low'],
        ['Interpretability', 'Moderate', 'Low', 'High'],
        ['Biomechanical Grounding', '✗', '✗', '✓ (BRI weighting)'],
        ['Training Data Required', '100+ samples', 'None', '50+ samples'],
        ['Inference Time (ms)', '2-5', '3-7', '5-8'],
    ]
    
    table = ax.table(cellText=data, cellLoc='center', loc='center',
                     colWidths=[0.30, 0.23, 0.23, 0.24])
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.0)
    
    # Style header row
    for i in range(4):
        cell = table[(0, i)]
        cell.set_facecolor('#4472C4')
        cell.set_text_props(weight='bold', color='white')
    
    # Highlight proposed column
    for i in range(1, 12):
        cell = table[(i, 3)]
        cell.set_facecolor('#FFE699')
        cell.set_text_props(weight='bold')
    
    # Alternate row colors
    for i in range(1, 12):
        for j in range(4):
            cell = table[(i, j)]
            if i % 2 == 0 and j != 3:
                cell.set_facecolor('#F2F2F2')
    
    plt.title('Table 3: Model Characteristics Comparison', 
              fontsize=12, weight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('table3_simplified_comparison.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print("✓ Saved: table3_simplified_comparison.png")
    plt.close()

if __name__ == "__main__":
    print("Generating comparison tables...")
    print("-" * 50)
    create_performance_table()
    create_feature_table()
    create_simplified_table()
    print("-" * 50)
    print("All tables generated successfully!")
    print("\nGenerated files:")
    print("  1. table1_performance_comparison.png")
    print("  2. table2_feature_comparison.png")
    print("  3. table3_simplified_comparison.png")
