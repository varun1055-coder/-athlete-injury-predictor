"""
Visualization Generator for Research Paper
Generates deviation analysis graphs for knee angles across movement segments
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server
from pathlib import Path
import pandas as pd
from scipy.signal import find_peaks
from typing import Dict, List, Tuple


class MovementSegmenter:
    """Automatically segments movement into phases based on angle patterns"""
    
    def __init__(self):
        self.segment_names = {
            'football': ['stance', 'cutting', 'recovery'],
            'basketball': ['stance', 'jump', 'landing'],
            'rugby': ['stance', 'contact', 'recovery'],
            'pickleball': ['ready', 'swing', 'follow-through'],
            'water-diving': ['stance', 'air flip', 'entry'],
            'skydiving': ['freefall', 'deployment', 'landing'],
            'general': ['phase1', 'phase2', 'phase3']
        }
    
    def segment_movement(self, angles: np.ndarray, sport: str = 'general', n_segments: int = 3) -> List[Tuple[int, int, str]]:
        """
        Segment movement into phases based on angle velocity changes
        
        Returns:
            List of (start_idx, end_idx, segment_name) tuples
        """
        # Get segment names for sport
        names = self.segment_names.get(sport, self.segment_names['general'])
        
        # Calculate velocity (first derivative)
        velocity = np.diff(angles, prepend=angles[0])
        
        # Find major transition points using velocity peaks
        # Ensure distance is at least 1
        min_distance = max(1, len(angles)//n_segments)
        peaks, _ = find_peaks(np.abs(velocity), distance=min_distance)
        
        # Create segment boundaries
        boundaries = [0] + sorted(peaks.tolist()) + [len(angles)]
        
        # Ensure we have exactly n_segments
        if len(boundaries) - 1 > n_segments:
            # Take most significant peaks
            boundaries = [0] + sorted(peaks[:n_segments-1].tolist()) + [len(angles)]
        elif len(boundaries) - 1 < n_segments:
            # Divide equally
            boundaries = [int(i * len(angles) / n_segments) for i in range(n_segments + 1)]
        
        # Create segments
        segments = []
        for i in range(len(boundaries) - 1):
            start = boundaries[i]
            end = boundaries[i + 1]
            name = names[i] if i < len(names) else f'phase{i+1}'
            segments.append((start, end, name))
        
        return segments


class DeviationAnalyzer:
    """Analyzes angle deviations from sport-specific safe ranges"""
    
    # Sport-specific safe ranges (from BRG-Fusion)
    SAFE_RANGES = {
        'football': (120, 165),
        'rugby': (115, 165),
        'basketball': (125, 170),
        'pickleball': (130, 175),
        'water-diving': (125, 175),
        'skydiving': (110, 160),
        'general': (120, 170)
    }
    
    def compute_deviation(self, angles: np.ndarray, sport: str = 'general') -> np.ndarray:
        """
        Compute deviation from safe range
        
        Returns:
            Deviation array (negative = below safe, positive = above safe, 0 = within safe)
        """
        safe_min, safe_max = self.SAFE_RANGES.get(sport, self.SAFE_RANGES['general'])
        
        deviations = np.zeros_like(angles)
        
        for i, angle in enumerate(angles):
            if angle < safe_min:
                deviations[i] = angle - safe_min  # Negative value
            elif angle > safe_max:
                deviations[i] = angle - safe_max  # Positive value
            else:
                deviations[i] = 0  # Within safe range
        
        return deviations


class ResearchGraphGenerator:
    """Generates publication-quality graphs for research papers"""
    
    def __init__(self, output_dir: Path = None):
        self.output_dir = output_dir or Path("results/visualizations")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.segmenter = MovementSegmenter()
        self.analyzer = DeviationAnalyzer()
        
        # Publication style settings
        plt.rcParams.update({
            'font.size': 10,
            'font.family': 'serif',
            'axes.labelsize': 11,
            'axes.titlesize': 12,
            'xtick.labelsize': 9,
            'ytick.labelsize': 9,
            'legend.fontsize': 9,
            'figure.figsize': (8, 6),
            'figure.dpi': 150
        })
    
    def generate_deviation_analysis(
        self,
        left_angles: np.ndarray,
        right_angles: np.ndarray,
        sport: str = 'general',
        athlete_id: str = 'athlete_01',
        fps: float = 30.0,
        n_segments: int = 3
    ) -> str:
        """
        Generate deviation analysis graph similar to research paper figure
        
        Args:
            left_angles: Left knee angles over time
            right_angles: Right knee angles over time
            sport: Sport type for safe range
            athlete_id: Athlete identifier
            fps: Frames per second for time axis
            n_segments: Number of movement segments
        
        Returns:
            Path to saved figure
        """
        # Create time axis
        time_left = np.arange(len(left_angles)) / fps
        time_right = np.arange(len(right_angles)) / fps
        
        # Compute deviations
        left_dev = self.analyzer.compute_deviation(left_angles, sport)
        right_dev = self.analyzer.compute_deviation(right_angles, sport)
        
        # Segment movements
        left_segments = self.segmenter.segment_movement(left_angles, sport, n_segments)
        right_segments = self.segmenter.segment_movement(right_angles, sport, n_segments)
        
        # Create figure
        fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        
        # Segment colors
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
        # ========== RIGHT KNEE DEVIATION (Top) ==========
        ax_right = axes[0]
        
        # Plot deviation line
        for i, (start, end, name) in enumerate(right_segments):
            color = colors[i % len(colors)]
            ax_right.plot(
                time_right[start:end],
                right_dev[start:end],
                linewidth=2,
                color=color,
                label=name
            )
        
        ax_right.axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
        ax_right.set_ylabel('Deviation (degrees)', fontweight='bold')
        ax_right.set_title(f'Right Knee Deviation in {n_segments} Segments', fontweight='bold')
        ax_right.legend(loc='upper right', framealpha=0.9)
        ax_right.grid(True, alpha=0.3)
        
        # ========== LEFT KNEE DEVIATION (Bottom) ==========
        ax_left = axes[1]
        
        # Plot deviation line
        for i, (start, end, name) in enumerate(left_segments):
            color = colors[i % len(colors)]
            ax_left.plot(
                time_left[start:end],
                left_dev[start:end],
                linewidth=2,
                color=color,
                label=name
            )
        
        ax_left.axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
        ax_left.set_xlabel('Time (seconds)', fontweight='bold')
        ax_left.set_ylabel('Deviation (degrees)', fontweight='bold')
        ax_left.set_title(f'Left Knee Deviation in {n_segments} Segments', fontweight='bold')
        ax_left.legend(loc='upper right', framealpha=0.9)
        ax_left.grid(True, alpha=0.3)
        
        # Overall title
        fig.suptitle(
            f'Deviation Analysis - {sport.title()} - {athlete_id}',
            fontsize=13,
            fontweight='bold',
            y=0.995
        )
        
        plt.tight_layout()
        
        # Save figure
        filename = f"deviation_analysis_{athlete_id}_{sport}.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        return str(filepath)
    
    def generate_angle_comparison(
        self,
        left_angles: np.ndarray,
        right_angles: np.ndarray,
        sport: str = 'general',
        athlete_id: str = 'athlete_01',
        fps: float = 30.0
    ) -> str:
        """
        Generate left vs right knee angle comparison over time
        """
        time = np.arange(max(len(left_angles), len(right_angles))) / fps
        
        fig, ax = plt.subplots(figsize=(10, 5))
        
        # Plot angles
        ax.plot(time[:len(left_angles)], left_angles, 
                linewidth=2, color='#1f77b4', label='Left Knee', alpha=0.8)
        ax.plot(time[:len(right_angles)], right_angles, 
                linewidth=2, color='#ff7f0e', label='Right Knee', alpha=0.8)
        
        # Safe range shading
        safe_min, safe_max = self.analyzer.SAFE_RANGES.get(sport, self.analyzer.SAFE_RANGES['general'])
        ax.axhspan(safe_min, safe_max, alpha=0.2, color='green', label='Safe Range')
        ax.axhline(y=safe_min, color='green', linestyle='--', linewidth=1, alpha=0.5)
        ax.axhline(y=safe_max, color='green', linestyle='--', linewidth=1, alpha=0.5)
        
        ax.set_xlabel('Time (seconds)', fontweight='bold')
        ax.set_ylabel('Knee Angle (degrees)', fontweight='bold')
        ax.set_title(f'Bilateral Knee Angle Comparison - {sport.title()} - {athlete_id}', 
                     fontweight='bold', fontsize=12)
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        filename = f"angle_comparison_{athlete_id}_{sport}.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        return str(filepath)
    
    def generate_asymmetry_plot(
        self,
        left_angles: np.ndarray,
        right_angles: np.ndarray,
        athlete_id: str = 'athlete_01',
        fps: float = 30.0
    ) -> str:
        """
        Generate asymmetry (left-right difference) plot over time
        """
        min_len = min(len(left_angles), len(right_angles))
        time = np.arange(min_len) / fps
        
        asymmetry = left_angles[:min_len] - right_angles[:min_len]
        
        fig, ax = plt.subplots(figsize=(10, 5))
        
        ax.plot(time, asymmetry, linewidth=2, color='#d62728')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5)
        ax.axhline(y=10, color='orange', linestyle='--', linewidth=1, alpha=0.7, label='±10° threshold')
        ax.axhline(y=-10, color='orange', linestyle='--', linewidth=1, alpha=0.7)
        ax.fill_between(time, -10, 10, alpha=0.1, color='green', label='Normal asymmetry')
        
        ax.set_xlabel('Time (seconds)', fontweight='bold')
        ax.set_ylabel('Asymmetry (L-R degrees)', fontweight='bold')
        ax.set_title(f'Left-Right Knee Asymmetry Over Time - {athlete_id}', 
                     fontweight='bold', fontsize=12)
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        filename = f"asymmetry_plot_{athlete_id}.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        return str(filepath)
    
    def generate_all_visualizations(
        self,
        left_angles: np.ndarray,
        right_angles: np.ndarray,
        sport: str = 'general',
        athlete_id: str = 'athlete_01',
        fps: float = 30.0,
        n_segments: int = 3
    ) -> Dict[str, str]:
        """
        Generate all visualization types
        
        Returns:
            Dictionary mapping visualization type to filepath
        """
        visualizations = {}
        
        visualizations['deviation_analysis'] = self.generate_deviation_analysis(
            left_angles, right_angles, sport, athlete_id, fps, n_segments
        )
        
        visualizations['angle_comparison'] = self.generate_angle_comparison(
            left_angles, right_angles, sport, athlete_id, fps
        )
        
        visualizations['asymmetry_plot'] = self.generate_asymmetry_plot(
            left_angles, right_angles, athlete_id, fps
        )
        
        return visualizations


# Standalone function for easy imports
def generate_research_graphs(
    left_angles: np.ndarray,
    right_angles: np.ndarray,
    sport: str = 'general',
    athlete_id: str = 'athlete_01',
    output_dir: Path = None
) -> Dict[str, str]:
    """
    Convenience function to generate all research graphs
    
    Args:
        left_angles: Array of left knee angles
        right_angles: Array of right knee angles
        sport: Sport type
        athlete_id: Athlete identifier
        output_dir: Output directory for figures
    
    Returns:
        Dictionary of visualization paths
    """
    generator = ResearchGraphGenerator(output_dir)
    return generator.generate_all_visualizations(
        left_angles, right_angles, sport, athlete_id
    )


if __name__ == "__main__":
    # Test with synthetic data
    print("Generating sample research visualizations...")
    
    # Simulate movement data
    np.random.seed(42)
    t = np.linspace(0, 3, 100)
    
    # Simulate diving movement: stance → air flip → entry
    left_knee = 150 + 20*np.sin(2*np.pi*t) + 10*np.random.randn(100)
    right_knee = 145 + 25*np.sin(2*np.pi*t + 0.3) + 10*np.random.randn(100)
    
    # Generate graphs
    generator = ResearchGraphGenerator()
    results = generator.generate_all_visualizations(
        left_angles=left_knee,
        right_angles=right_knee,
        sport='water-diving',
        athlete_id='demo_athlete',
        fps=30.0,
        n_segments=3
    )
    
    print("\n✓ Generated visualizations:")
    for viz_type, path in results.items():
        print(f"  - {viz_type}: {path}")
