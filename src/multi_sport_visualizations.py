"""
Multi-Sport Visualization Generator
Generates comprehensive comparison graphs across all sports in the project
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
import pandas as pd


class MultiSportVisualizer:
    """Generate comparative visualizations across multiple sports"""
    
    def __init__(self, output_dir: Path = None):
        self.output_dir = output_dir or Path("results/visualizations")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Sports in the project
        self.sports = ['football', 'rugby', 'basketball', 'pickleball', 'water-diving', 'skydiving']
        
        # Sport-specific safe ranges
        self.safe_ranges = {
            'football': (120, 165),
            'rugby': (115, 165),
            'basketball': (125, 170),
            'pickleball': (130, 175),
            'water-diving': (125, 175),
            'skydiving': (110, 160)
        }
        
        # Sport colors
        self.sport_colors = {
            'football': '#1f77b4',
            'rugby': '#ff7f0e',
            'basketball': '#2ca02c',
            'pickleball': '#d62728',
            'water-diving': '#9467bd',
            'skydiving': '#8c564b'
        }
        
        # Publication style
        plt.rcParams.update({
            'font.size': 10,
            'font.family': 'serif',
            'axes.labelsize': 11,
            'axes.titlesize': 12,
            'xtick.labelsize': 9,
            'ytick.labelsize': 9,
            'legend.fontsize': 8,
            'figure.dpi': 150
        })
    
    def generate_safe_range_comparison(self) -> str:
        """Compare safe ranges across all sports"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        sports_sorted = sorted(self.sports)
        y_pos = np.arange(len(sports_sorted))
        
        for i, sport in enumerate(sports_sorted):
            min_angle, max_angle = self.safe_ranges[sport]
            range_width = max_angle - min_angle
            color = self.sport_colors[sport]
            
            # Draw range bar
            ax.barh(i, range_width, left=min_angle, height=0.6, 
                   color=color, alpha=0.7, label=sport.title())
            
            # Add range labels
            ax.text(min_angle - 2, i, f'{min_angle}°', 
                   ha='right', va='center', fontsize=8)
            ax.text(max_angle + 2, i, f'{max_angle}°', 
                   ha='left', va='center', fontsize=8)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels([s.title() for s in sports_sorted])
        ax.set_xlabel('Knee Angle (degrees)', fontweight='bold')
        ax.set_title('Sport-Specific Safe Knee Angle Ranges', fontweight='bold', fontsize=13)
        ax.grid(axis='x', alpha=0.3)
        ax.set_xlim(100, 185)
        
        plt.tight_layout()
        
        filepath = self.output_dir / "safe_ranges_all_sports.png"
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        return str(filepath)
    
    def generate_movement_pattern_comparison(self) -> str:
        """Generate simulated movement patterns for all sports"""
        fig, axes = plt.subplots(3, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        np.random.seed(42)
        t = np.linspace(0, 3, 100)
        
        # Simulate different movement patterns per sport
        patterns = {
            'football': {'freq': 2.5, 'amp': 25, 'base': 145, 'noise': 8},
            'rugby': {'freq': 2.0, 'amp': 30, 'base': 140, 'noise': 10},
            'basketball': {'freq': 3.0, 'amp': 20, 'base': 150, 'noise': 6},
            'pickleball': {'freq': 2.8, 'amp': 15, 'base': 155, 'noise': 5},
            'water-diving': {'freq': 1.5, 'amp': 35, 'base': 150, 'noise': 7},
            'skydiving': {'freq': 1.8, 'amp': 28, 'base': 135, 'noise': 9}
        }
        
        for idx, sport in enumerate(self.sports):
            ax = axes[idx]
            params = patterns[sport]
            
            # Simulate left and right knee angles
            left_knee = (params['base'] + 
                        params['amp'] * np.sin(2 * np.pi * params['freq'] * t) + 
                        params['noise'] * np.random.randn(100))
            right_knee = (params['base'] + 5 + 
                         params['amp'] * np.sin(2 * np.pi * params['freq'] * t + 0.2) + 
                         params['noise'] * np.random.randn(100))
            
            # Plot angles
            ax.plot(t, left_knee, linewidth=1.5, color='#1f77b4', label='Left Knee', alpha=0.8)
            ax.plot(t, right_knee, linewidth=1.5, color='#ff7f0e', label='Right Knee', alpha=0.8)
            
            # Safe range shading
            safe_min, safe_max = self.safe_ranges[sport]
            ax.axhspan(safe_min, safe_max, alpha=0.15, color='green')
            ax.axhline(safe_min, color='green', linestyle='--', linewidth=0.8, alpha=0.5)
            ax.axhline(safe_max, color='green', linestyle='--', linewidth=0.8, alpha=0.5)
            
            ax.set_title(sport.title(), fontweight='bold')
            ax.set_xlabel('Time (s)', fontsize=9)
            ax.set_ylabel('Angle (°)', fontsize=9)
            ax.legend(loc='best', fontsize=7)
            ax.grid(alpha=0.3)
            ax.set_ylim(100, 190)
        
        fig.suptitle('Knee Angle Movement Patterns Across Sports', 
                     fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        filepath = self.output_dir / "movement_patterns_all_sports.png"
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        return str(filepath)
    
    def generate_deviation_heatmap(self) -> str:
        """Generate heatmap of deviations across sports and time"""
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        np.random.seed(42)
        time_points = 100
        
        # Simulate deviation patterns for each sport
        deviations_left = []
        deviations_right = []
        
        for sport in self.sports:
            safe_min, safe_max = self.safe_ranges[sport]
            safe_mid = (safe_min + safe_max) / 2
            
            # Simulate angles
            t = np.linspace(0, 3, time_points)
            angles_l = safe_mid + 20 * np.sin(2*np.pi*1.5*t) + 8*np.random.randn(time_points)
            angles_r = safe_mid + 25 * np.sin(2*np.pi*1.5*t + 0.3) + 8*np.random.randn(time_points)
            
            # Calculate deviations
            dev_l = np.where(angles_l < safe_min, angles_l - safe_min,
                            np.where(angles_l > safe_max, angles_l - safe_max, 0))
            dev_r = np.where(angles_r < safe_min, angles_r - safe_min,
                            np.where(angles_r > safe_max, angles_r - safe_max, 0))
            
            deviations_left.append(dev_l)
            deviations_right.append(dev_r)
        
        # Plot left knee heatmap
        im1 = axes[0].imshow(deviations_left, aspect='auto', cmap='RdYlGn_r', 
                            vmin=-30, vmax=30, interpolation='bilinear')
        axes[0].set_yticks(range(len(self.sports)))
        axes[0].set_yticklabels([s.title() for s in self.sports])
        axes[0].set_xlabel('Time (frames)', fontweight='bold')
        axes[0].set_title('Left Knee Deviation Heatmap Across Sports', fontweight='bold')
        plt.colorbar(im1, ax=axes[0], label='Deviation (°)')
        
        # Plot right knee heatmap
        im2 = axes[1].imshow(deviations_right, aspect='auto', cmap='RdYlGn_r',
                            vmin=-30, vmax=30, interpolation='bilinear')
        axes[1].set_yticks(range(len(self.sports)))
        axes[1].set_yticklabels([s.title() for s in self.sports])
        axes[1].set_xlabel('Time (frames)', fontweight='bold')
        axes[1].set_title('Right Knee Deviation Heatmap Across Sports', fontweight='bold')
        plt.colorbar(im2, ax=axes[1], label='Deviation (°)')
        
        plt.tight_layout()
        
        filepath = self.output_dir / "deviation_heatmap_all_sports.png"
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        return str(filepath)
    
    def generate_risk_distribution_comparison(self) -> str:
        """Compare risk score distributions across sports"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        np.random.seed(42)
        
        # Simulate risk scores for each sport (different distributions)
        risk_distributions = {
            'football': np.clip(np.random.beta(2, 5, 200) * 1.2, 0, 1),  # Higher risk
            'rugby': np.clip(np.random.beta(2, 4, 200) * 1.3, 0, 1),     # Highest risk
            'basketball': np.clip(np.random.beta(3, 5, 200), 0, 1),       # Moderate
            'pickleball': np.clip(np.random.beta(5, 3, 200) * 0.7, 0, 1), # Lower risk
            'water-diving': np.clip(np.random.beta(3, 4, 200), 0, 1),     # Moderate
            'skydiving': np.clip(np.random.beta(2.5, 4, 200), 0, 1)       # Moderate-high
        }
        
        positions = np.arange(len(self.sports))
        box_data = [risk_distributions[sport] for sport in self.sports]
        
        bp = ax.boxplot(box_data, positions=positions, widths=0.6, patch_artist=True,
                       labels=[s.title() for s in self.sports])
        
        # Color boxes
        for patch, sport in zip(bp['boxes'], self.sports):
            patch.set_facecolor(self.sport_colors[sport])
            patch.set_alpha(0.7)
        
        # Add risk threshold lines
        ax.axhline(0.4, color='orange', linestyle='--', linewidth=1, alpha=0.5, label='Medium Risk (0.4)')
        ax.axhline(0.7, color='red', linestyle='--', linewidth=1, alpha=0.5, label='High Risk (0.7)')
        
        ax.set_ylabel('Risk Score', fontweight='bold')
        ax.set_title('Risk Score Distribution Across Sports', fontweight='bold', fontsize=13)
        ax.legend(loc='upper right')
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim(0, 1)
        
        plt.xticks(rotation=15, ha='right')
        plt.tight_layout()
        
        filepath = self.output_dir / "risk_distribution_all_sports.png"
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        return str(filepath)
    
    def generate_asymmetry_comparison(self) -> str:
        """Compare left-right asymmetry across sports"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        np.random.seed(42)
        
        # Simulate asymmetry data
        asymmetry_data = {}
        for sport in self.sports:
            # Different sports have different typical asymmetry patterns
            if sport in ['football', 'rugby']:
                asymmetry = np.random.normal(8, 4, 150)  # Higher asymmetry
            elif sport in ['basketball', 'water-diving']:
                asymmetry = np.random.normal(5, 3, 150)  # Moderate
            else:
                asymmetry = np.random.normal(3, 2, 150)  # Lower
            
            asymmetry_data[sport] = np.clip(asymmetry, -20, 20)
        
        positions = np.arange(len(self.sports))
        violin_parts = ax.violinplot([asymmetry_data[s] for s in self.sports],
                                     positions=positions, widths=0.7,
                                     showmeans=True, showmedians=True)
        
        # Color violin plots
        for i, pc in enumerate(violin_parts['bodies']):
            pc.set_facecolor(self.sport_colors[self.sports[i]])
            pc.set_alpha(0.7)
        
        # Threshold lines
        ax.axhline(10, color='orange', linestyle='--', linewidth=1, alpha=0.5, label='±10° threshold')
        ax.axhline(-10, color='orange', linestyle='--', linewidth=1, alpha=0.5)
        ax.axhline(0, color='gray', linestyle='-', linewidth=1, alpha=0.3)
        
        ax.set_xticks(positions)
        ax.set_xticklabels([s.title() for s in self.sports], rotation=15, ha='right')
        ax.set_ylabel('Asymmetry (L-R degrees)', fontweight='bold')
        ax.set_title('Left-Right Asymmetry Distribution Across Sports', fontweight='bold', fontsize=13)
        ax.legend(loc='upper right')
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        filepath = self.output_dir / "asymmetry_comparison_all_sports.png"
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        return str(filepath)
    
    def generate_all_multi_sport_visualizations(self) -> dict:
        """Generate all multi-sport comparison visualizations"""
        visualizations = {}
        
        print("Generating multi-sport visualizations...")
        
        print("  1. Safe range comparison...")
        visualizations['safe_ranges'] = self.generate_safe_range_comparison()
        
        print("  2. Movement pattern comparison...")
        visualizations['movement_patterns'] = self.generate_movement_pattern_comparison()
        
        print("  3. Deviation heatmap...")
        visualizations['deviation_heatmap'] = self.generate_deviation_heatmap()
        
        print("  4. Risk distribution comparison...")
        visualizations['risk_distribution'] = self.generate_risk_distribution_comparison()
        
        print("  5. Asymmetry comparison...")
        visualizations['asymmetry_comparison'] = self.generate_asymmetry_comparison()
        
        return visualizations


if __name__ == "__main__":
    print("="*60)
    print("MULTI-SPORT VISUALIZATION GENERATOR")
    print("="*60)
    
    visualizer = MultiSportVisualizer()
    results = visualizer.generate_all_multi_sport_visualizations()
    
    print("\n✓ Generated multi-sport visualizations:")
    for viz_type, path in results.items():
        print(f"  - {viz_type}: {path}")
    
    print("\n" + "="*60)
    print("All visualizations saved to: results/visualizations/")
    print("="*60)
