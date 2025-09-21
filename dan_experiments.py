#!/usr/bin/env python3
"""
Deep Averaging Network Hyperparameter Experiment Script

This script runs the DAN model with different combinations of learning rate, epochs, and hidden size,
then generates visualizations showing the performance changes.
"""

import subprocess
import json
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import pandas as pd

def run_dan_experiment(lr, num_epochs, hidden_size=100):
    """
    Run a single DAN experiment with given hyperparameters.
    
    Args:
        lr (float): Learning rate
        num_epochs (int): Number of epochs
        hidden_size (int): Hidden layer size (default: 100)
    
    Returns:
        dict: Results dictionary containing dev_acc, dev_f1, execution_time
    """
    print(f"Running experiment: lr={lr}, epochs={num_epochs}, hidden_size={hidden_size}")
    
    cmd = [
        'python', 'sentiment_classifier.py',
        '--model', 'DAN',
        '--lr', str(lr),
        '--num_epochs', str(num_epochs),
        '--hidden_size', str(hidden_size),
        '--no_run_on_test'  # Skip test predictions to speed up experiments
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)  # Longer timeout for neural network
        
        if result.returncode != 0:
            print(f"Error running experiment: {result.stderr}")
            return None
        
        # Parse the JSON output from the last few lines
        output_lines = result.stdout.strip().split('\n')
        json_start = -1
        for i, line in enumerate(output_lines):
            if line.strip() == '=====Results=====':
                json_start = i + 1
                break
        
        if json_start == -1:
            print("Could not find results in output")
            return None
        
        json_lines = output_lines[json_start:]
        json_str = '\n'.join(json_lines)
        
        try:
            results = json.loads(json_str)
            results['lr'] = lr
            results['num_epochs'] = num_epochs
            results['hidden_size'] = hidden_size
            return results
        except json.JSONDecodeError as e:
            print(f"Error parsing JSON: {e}")
            print(f"JSON string: {json_str}")
            return None
            
    except subprocess.TimeoutExpired:
        print(f"Experiment timed out: lr={lr}, epochs={num_epochs}, hidden_size={hidden_size}")
        return None
    except Exception as e:
        print(f"Unexpected error: {e}")
        return None

def run_experiments():
    """
    Run experiments with different hyperparameter combinations.
    
    Returns:
        list: List of result dictionaries
    """
    # Define parameter ranges
    lr_values = [0.001, 0.005, 0.01, 0.02]  # Different range for neural networks
    epoch_values = [5, 10, 20, 30]  # Fewer epochs as neural networks train slower
    hidden_size_values = [50, 100, 200]  # Different hidden sizes to explore
    
    results = []
    total_experiments = len(lr_values) * len(epoch_values) * len(hidden_size_values)
    current_exp = 0
    
    print(f"Starting {total_experiments} experiments...")
    print("=" * 50)
    
    for lr in lr_values:
        for epochs in epoch_values:
            for hidden_size in hidden_size_values:
                current_exp += 1
                print(f"Experiment {current_exp}/{total_experiments}")
                
                result = run_dan_experiment(lr, epochs, hidden_size)
                if result is not None:
                    results.append(result)
                    print(f"✓ Success: dev_acc={result['dev_acc']:.4f}, dev_f1={result['dev_f1']:.4f}")
                else:
                    print("✗ Failed")
                print("-" * 30)
    
    print(f"Completed {len(results)}/{total_experiments} experiments successfully")
    return results

def create_visualizations(results):
    """
    Create visualizations showing the relationship between hyperparameters and performance.
    
    Args:
        results (list): List of experiment results
    """
    if not results:
        print("No results to visualize")
        return
    
    # Convert to DataFrame for easier manipulation
    df = pd.DataFrame(results)
    
    # Set up the plotting style
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")
    
    # Create output directory for plots
    plot_dir = "./outputs/DAN/plots"
    os.makedirs(plot_dir, exist_ok=True)
    
    # 1. Heatmaps for different hidden sizes
    unique_hidden_sizes = sorted(df['hidden_size'].unique())
    
    fig, axes = plt.subplots(len(unique_hidden_sizes), 2, figsize=(16, 6 * len(unique_hidden_sizes)))
    if len(unique_hidden_sizes) == 1:
        axes = axes.reshape(1, -1)
    
    for i, hidden_size in enumerate(unique_hidden_sizes):
        df_subset = df[df['hidden_size'] == hidden_size]
        
        # Pivot data for heatmaps
        acc_pivot = df_subset.pivot(index='lr', columns='num_epochs', values='dev_acc')
        f1_pivot = df_subset.pivot(index='lr', columns='num_epochs', values='dev_f1')
        
        # Dev Accuracy Heatmap
        sns.heatmap(acc_pivot, annot=True, fmt='.3f', cmap='YlOrRd', ax=axes[i, 0])
        axes[i, 0].set_title(f'Dev Accuracy (Hidden Size: {hidden_size})')
        axes[i, 0].set_xlabel('Number of Epochs')
        axes[i, 0].set_ylabel('Learning Rate')
        
        # Dev F1 Heatmap
        sns.heatmap(f1_pivot, annot=True, fmt='.3f', cmap='YlGnBu', ax=axes[i, 1])
        axes[i, 1].set_title(f'Dev F1 Score (Hidden Size: {hidden_size})')
        axes[i, 1].set_xlabel('Number of Epochs')
        axes[i, 1].set_ylabel('Learning Rate')
    
    plt.tight_layout()
    plt.savefig(f'{plot_dir}/heatmaps.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 2. Line plots showing trends
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Dev Acc vs Epochs for different LRs (averaged over hidden sizes)
    for lr in sorted(df['lr'].unique()):
        lr_data = df[df['lr'] == lr].groupby('num_epochs').agg({
            'dev_acc': 'mean', 'dev_f1': 'mean'
        }).reset_index()
        ax1.plot(lr_data['num_epochs'], lr_data['dev_acc'], 
                marker='o', label=f'LR={lr}', linewidth=2, markersize=6)
    ax1.set_xlabel('Number of Epochs')
    ax1.set_ylabel('Development Accuracy')
    ax1.set_title('Dev Accuracy vs Epochs (by Learning Rate, avg over hidden sizes)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Dev F1 vs Epochs for different LRs (averaged over hidden sizes)
    for lr in sorted(df['lr'].unique()):
        lr_data = df[df['lr'] == lr].groupby('num_epochs').agg({
            'dev_acc': 'mean', 'dev_f1': 'mean'
        }).reset_index()
        ax2.plot(lr_data['num_epochs'], lr_data['dev_f1'], 
                marker='s', label=f'LR={lr}', linewidth=2, markersize=6)
    ax2.set_xlabel('Number of Epochs')
    ax2.set_ylabel('Development F1 Score')
    ax2.set_title('Dev F1 vs Epochs (by Learning Rate, avg over hidden sizes)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Dev Acc vs Hidden Size for different LRs (averaged over epochs)
    for lr in sorted(df['lr'].unique()):
        lr_data = df[df['lr'] == lr].groupby('hidden_size').agg({
            'dev_acc': 'mean', 'dev_f1': 'mean'
        }).reset_index()
        ax3.plot(lr_data['hidden_size'], lr_data['dev_acc'], 
                marker='o', label=f'LR={lr}', linewidth=2, markersize=6)
    ax3.set_xlabel('Hidden Size')
    ax3.set_ylabel('Development Accuracy')
    ax3.set_title('Dev Accuracy vs Hidden Size (by Learning Rate, avg over epochs)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Dev F1 vs Hidden Size for different LRs (averaged over epochs)
    for lr in sorted(df['lr'].unique()):
        lr_data = df[df['lr'] == lr].groupby('hidden_size').agg({
            'dev_acc': 'mean', 'dev_f1': 'mean'
        }).reset_index()
        ax4.plot(lr_data['hidden_size'], lr_data['dev_f1'], 
                marker='s', label=f'LR={lr}', linewidth=2, markersize=6)
    ax4.set_xlabel('Hidden Size')
    ax4.set_ylabel('Development F1 Score')
    ax4.set_title('Dev F1 vs Hidden Size (by Learning Rate, avg over epochs)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{plot_dir}/line_plots.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 3. 3D Surface plots
    fig = plt.figure(figsize=(20, 6))
    
    # Create separate surface plots for each hidden size
    for idx, hidden_size in enumerate(sorted(df['hidden_size'].unique())):
        df_subset = df[df['hidden_size'] == hidden_size]
        
        # Prepare data for 3D plots
        lr_mesh, epoch_mesh = np.meshgrid(sorted(df_subset['lr'].unique()), 
                                          sorted(df_subset['num_epochs'].unique()))
        acc_mesh = np.zeros_like(lr_mesh)
        
        for i, lr in enumerate(sorted(df_subset['lr'].unique())):
            for j, epochs in enumerate(sorted(df_subset['num_epochs'].unique())):
                result = df_subset[(df_subset['lr'] == lr) & (df_subset['num_epochs'] == epochs)]
                if not result.empty:
                    acc_mesh[j, i] = result['dev_acc'].iloc[0]
        
        # 3D Surface plot for accuracy
        ax = fig.add_subplot(1, len(unique_hidden_sizes), idx + 1, projection='3d')
        surf = ax.plot_surface(lr_mesh, epoch_mesh, acc_mesh, cmap='YlOrRd', alpha=0.8)
        ax.set_xlabel('Learning Rate')
        ax.set_ylabel('Number of Epochs')
        ax.set_zlabel('Development Accuracy')
        ax.set_title(f'Dev Accuracy Surface (Hidden Size: {hidden_size})')
        fig.colorbar(surf, ax=ax, shrink=0.5)
    
    plt.tight_layout()
    plt.savefig(f'{plot_dir}/surface_plots.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 4. Summary statistics
    print("\n" + "="*60)
    print("EXPERIMENT SUMMARY")
    print("="*60)
    
    best_acc = df.loc[df['dev_acc'].idxmax()]
    best_f1 = df.loc[df['dev_f1'].idxmax()]
    
    print(f"Best Dev Accuracy: {best_acc['dev_acc']:.4f}")
    print(f"  - Learning Rate: {best_acc['lr']}")
    print(f"  - Epochs: {best_acc['num_epochs']}")
    print(f"  - Hidden Size: {best_acc['hidden_size']}")
    print(f"  - F1 Score: {best_acc['dev_f1']:.4f}")
    print(f"  - Execution Time: {best_acc['execution_time']:.2f}s")
    
    print(f"\nBest Dev F1 Score: {best_f1['dev_f1']:.4f}")
    print(f"  - Learning Rate: {best_f1['lr']}")
    print(f"  - Epochs: {best_f1['num_epochs']}")
    print(f"  - Hidden Size: {best_f1['hidden_size']}")
    print(f"  - Accuracy: {best_f1['dev_acc']:.4f}")
    print(f"  - Execution Time: {best_f1['execution_time']:.2f}s")
    
    print(f"\nOverall Statistics:")
    print(f"  - Mean Dev Accuracy: {df['dev_acc'].mean():.4f} ± {df['dev_acc'].std():.4f}")
    print(f"  - Mean Dev F1: {df['dev_f1'].mean():.4f} ± {df['dev_f1'].std():.4f}")
    print(f"  - Mean Execution Time: {df['execution_time'].mean():.2f}s ± {df['execution_time'].std():.2f}s")
    
    # Analysis by hyperparameter
    print(f"\nHyperparameter Analysis:")
    print("Learning Rate Performance:")
    lr_stats = df.groupby('lr').agg({'dev_acc': ['mean', 'std'], 'dev_f1': ['mean', 'std']}).round(4)
    print(lr_stats)
    
    print("\nHidden Size Performance:")
    hidden_stats = df.groupby('hidden_size').agg({'dev_acc': ['mean', 'std'], 'dev_f1': ['mean', 'std']}).round(4)
    print(hidden_stats)
    
    print("\nEpoch Performance:")
    epoch_stats = df.groupby('num_epochs').agg({'dev_acc': ['mean', 'std'], 'dev_f1': ['mean', 'std']}).round(4)
    print(epoch_stats)
    
    print(f"\nPlots saved to: {plot_dir}/")
    
    return df

def save_results(results):
    """
    Save experiment results to JSON file.
    
    Args:
        results (list): List of experiment results
    """
    if not results:
        return
    
    output_dir = "./outputs/DAN"
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f"{output_dir}/experiments_{timestamp}.json"
    
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to: {results_file}")

def main():
    """
    Main function to run the hyperparameter experiments.
    """
    print("Deep Averaging Network Hyperparameter Experiment")
    print("=" * 50)
    
    # Check if required packages are available
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        import pandas as pd
    except ImportError as e:
        print(f"Missing required package: {e}")
        print("Please install required packages:")
        print("pip install matplotlib seaborn pandas")
        return
    
    # Run experiments
    results = run_experiments()
    
    if not results:
        print("No successful experiments to analyze")
        return
    
    # Save results
    save_results(results)
    
    # Create visualizations
    df = create_visualizations(results)
    
    print("\nExperiment completed successfully!")

if __name__ == "__main__":
    main()
