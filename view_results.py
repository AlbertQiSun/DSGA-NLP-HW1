#!/usr/bin/env python3
"""
Quick script to view the experiment results and plots.
"""

import json
import os
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from glob import glob

def view_latest_results():
    """View the latest experiment results."""
    
    # Find the latest experiment file
    experiment_files = glob("./outputs/LR/experiments_*.json")
    if not experiment_files:
        print("No experiment results found!")
        return
    
    latest_file = max(experiment_files)
    print(f"Loading results from: {latest_file}")
    
    # Load results
    with open(latest_file, 'r') as f:
        results = json.load(f)
    
    print(f"\nLoaded {len(results)} experiments")
    
    # Find best results
    best_acc = max(results, key=lambda x: x['dev_acc'])
    best_f1 = max(results, key=lambda x: x['dev_f1'])
    
    print("\n" + "="*50)
    print("BEST RESULTS SUMMARY")
    print("="*50)
    print(f"Best Accuracy: {best_acc['dev_acc']:.4f}")
    print(f"  - LR: {best_acc['lr']}, Epochs: {best_acc['num_epochs']}")
    print(f"  - F1: {best_acc['dev_f1']:.4f}")
    
    print(f"\nBest F1: {best_f1['dev_f1']:.4f}")
    print(f"  - LR: {best_f1['lr']}, Epochs: {best_f1['num_epochs']}")
    print(f"  - Accuracy: {best_f1['dev_acc']:.4f}")
    
    # Show available plots
    plot_dir = "./outputs/LR/plots"
    plot_files = glob(f"{plot_dir}/*.png")
    
    if plot_files:
        print(f"\nAvailable plots in {plot_dir}:")
        for plot_file in sorted(plot_files):
            print(f"  - {os.path.basename(plot_file)}")
        
        # Display plots
        print("\nDisplaying plots...")
        for plot_file in sorted(plot_files):
            if 'test_plot' in plot_file:
                continue  # Skip test plot
            
            print(f"\nShowing: {os.path.basename(plot_file)}")
            img = mpimg.imread(plot_file)
            plt.figure(figsize=(12, 8))
            plt.imshow(img)
            plt.axis('off')
            plt.title(os.path.basename(plot_file))
            plt.tight_layout()
            plt.show()
    else:
        print("No plots found!")

if __name__ == "__main__":
    view_latest_results()
