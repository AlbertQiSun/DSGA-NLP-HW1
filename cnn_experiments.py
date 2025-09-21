#!/usr/bin/env python3
"""
Convolutional Neural Network Hyperparameter Experiment Script

This script runs the CNN model with different combinations of learning rate, epochs, 
number of filters, and dropout rate, then generates visualizations showing the performance changes.
"""

import subprocess
import json
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import pandas as pd

def run_cnn_experiment(lr, num_epochs, num_filters=100, dropout=0.5):
    """
    Run a single CNN experiment with given hyperparameters.
    
    Args:
        lr (float): Learning rate
        num_epochs (int): Number of epochs
        num_filters (int): Number of filters (default: 100)
        dropout (float): Dropout rate (default: 0.5)
    
    Returns:
        dict: Results dictionary containing dev_acc, dev_f1, execution_time
    """
    print(f"Running experiment: lr={lr}, epochs={num_epochs}, num_filters={num_filters}, dropout={dropout}")
    
    cmd = [
        'python', 'sentiment_classifier.py',
        '--model', 'CNN',
        '--lr', str(lr),
        '--num_epochs', str(num_epochs),
        '--num_filters', str(num_filters),
        '--filter_sizes', '3', '4', '5',  # Fixed filter sizes
        '--dropout', str(dropout),
        '--no_run_on_test'  # Skip test predictions to speed up experiments
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=800)  # Longer timeout for CNN
        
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
            results['num_filters'] = num_filters
            results['dropout'] = dropout
            return results
        except json.JSONDecodeError as e:
            print(f"Error parsing JSON: {e}")
            print(f"JSON string: {json_str}")
            return None
            
    except subprocess.TimeoutExpired:
        print(f"Experiment timed out: lr={lr}, epochs={num_epochs}, num_filters={num_filters}, dropout={dropout}")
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
    lr_values = [0.001, 0.005, 0.01]  # Learning rates for CNN
    epoch_values = [10, 15, 20]  # Epochs
    num_filters_values = [50, 100, 200]  # Number of filters
    dropout_values = [0.3, 0.5, 0.7]  # Dropout rates
    
    results = []
    total_experiments = len(lr_values) * len(epoch_values) * len(num_filters_values) * len(dropout_values)
    current_exp = 0
    
    print(f"Starting {total_experiments} experiments...")
    print("=" * 50)
    
    for lr in lr_values:
        for epochs in epoch_values:
            for num_filters in num_filters_values:
                for dropout in dropout_values:
                    current_exp += 1
                    print(f"Experiment {current_exp}/{total_experiments}")
                    
                    result = run_cnn_experiment(lr, epochs, num_filters, dropout)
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
    plot_dir = "./outputs/CNN/plots"
    os.makedirs(plot_dir, exist_ok=True)
    
    # 1. Heatmaps for different parameter combinations
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    
    # Heatmap 1: LR vs Epochs (averaged over other params)
    lr_epoch_data = df.groupby(['lr', 'num_epochs']).agg({'dev_acc': 'mean', 'dev_f1': 'mean'}).reset_index()
    acc_pivot = lr_epoch_data.pivot(index='lr', columns='num_epochs', values='dev_acc')
    sns.heatmap(acc_pivot, annot=True, fmt='.3f', cmap='YlOrRd', ax=axes[0, 0])
    axes[0, 0].set_title('Dev Accuracy: Learning Rate vs Epochs')
    axes[0, 0].set_xlabel('Number of Epochs')
    axes[0, 0].set_ylabel('Learning Rate')
    
    # Heatmap 2: Num Filters vs Dropout (averaged over other params)
    filter_dropout_data = df.groupby(['num_filters', 'dropout']).agg({'dev_acc': 'mean', 'dev_f1': 'mean'}).reset_index()
    acc_pivot2 = filter_dropout_data.pivot(index='num_filters', columns='dropout', values='dev_acc')
    sns.heatmap(acc_pivot2, annot=True, fmt='.3f', cmap='YlGnBu', ax=axes[0, 1])
    axes[0, 1].set_title('Dev Accuracy: Num Filters vs Dropout')
    axes[0, 1].set_xlabel('Dropout Rate')
    axes[0, 1].set_ylabel('Number of Filters')
    
    # Heatmap 3: LR vs Num Filters (averaged over other params)
    lr_filter_data = df.groupby(['lr', 'num_filters']).agg({'dev_acc': 'mean', 'dev_f1': 'mean'}).reset_index()
    acc_pivot3 = lr_filter_data.pivot(index='lr', columns='num_filters', values='dev_acc')
    sns.heatmap(acc_pivot3, annot=True, fmt='.3f', cmap='plasma', ax=axes[1, 0])
    axes[1, 0].set_title('Dev Accuracy: Learning Rate vs Num Filters')
    axes[1, 0].set_xlabel('Number of Filters')
    axes[1, 0].set_ylabel('Learning Rate')
    
    # Heatmap 4: Epochs vs Dropout (averaged over other params)
    epoch_dropout_data = df.groupby(['num_epochs', 'dropout']).agg({'dev_acc': 'mean', 'dev_f1': 'mean'}).reset_index()
    acc_pivot4 = epoch_dropout_data.pivot(index='num_epochs', columns='dropout', values='dev_acc')
    sns.heatmap(acc_pivot4, annot=True, fmt='.3f', cmap='viridis', ax=axes[1, 1])
    axes[1, 1].set_title('Dev Accuracy: Epochs vs Dropout')
    axes[1, 1].set_xlabel('Dropout Rate')
    axes[1, 1].set_ylabel('Number of Epochs')
    
    plt.tight_layout()
    plt.savefig(f'{plot_dir}/heatmaps.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 2. Line plots showing trends
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Dev Acc vs Epochs for different LRs (averaged over other params)
    for lr in sorted(df['lr'].unique()):
        lr_data = df[df['lr'] == lr].groupby('num_epochs').agg({
            'dev_acc': 'mean', 'dev_f1': 'mean'
        }).reset_index()
        ax1.plot(lr_data['num_epochs'], lr_data['dev_acc'], 
                marker='o', label=f'LR={lr}', linewidth=2, markersize=6)
    ax1.set_xlabel('Number of Epochs')
    ax1.set_ylabel('Development Accuracy')
    ax1.set_title('Dev Accuracy vs Epochs (by Learning Rate)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Dev Acc vs Num Filters for different dropouts (averaged over other params)
    for dropout in sorted(df['dropout'].unique()):
        dropout_data = df[df['dropout'] == dropout].groupby('num_filters').agg({
            'dev_acc': 'mean', 'dev_f1': 'mean'
        }).reset_index()
        ax2.plot(dropout_data['num_filters'], dropout_data['dev_acc'], 
                marker='s', label=f'Dropout={dropout}', linewidth=2, markersize=6)
    ax2.set_xlabel('Number of Filters')
    ax2.set_ylabel('Development Accuracy')
    ax2.set_title('Dev Accuracy vs Num Filters (by Dropout)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Dev F1 vs LR for different epochs (averaged over other params)
    for epochs in sorted(df['num_epochs'].unique()):
        epoch_data = df[df['num_epochs'] == epochs].groupby('lr').agg({
            'dev_acc': 'mean', 'dev_f1': 'mean'
        }).reset_index()
        ax3.plot(epoch_data['lr'], epoch_data['dev_f1'], 
                marker='o', label=f'{epochs} epochs', linewidth=2, markersize=6)
    ax3.set_xlabel('Learning Rate')
    ax3.set_ylabel('Development F1 Score')
    ax3.set_title('Dev F1 vs Learning Rate (by Epochs)')
    ax3.set_xscale('log')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Dev F1 vs Dropout for different num_filters (averaged over other params)
    for num_filters in sorted(df['num_filters'].unique()):
        filter_data = df[df['num_filters'] == num_filters].groupby('dropout').agg({
            'dev_acc': 'mean', 'dev_f1': 'mean'
        }).reset_index()
        ax4.plot(filter_data['dropout'], filter_data['dev_f1'], 
                marker='s', label=f'{num_filters} filters', linewidth=2, markersize=6)
    ax4.set_xlabel('Dropout Rate')
    ax4.set_ylabel('Development F1 Score')
    ax4.set_title('Dev F1 vs Dropout (by Num Filters)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{plot_dir}/line_plots.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 3. Box plots for parameter analysis
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Box plot 1: Dev Acc by Learning Rate
    df.boxplot(column='dev_acc', by='lr', ax=ax1)
    ax1.set_title('Dev Accuracy Distribution by Learning Rate')
    ax1.set_xlabel('Learning Rate')
    ax1.set_ylabel('Development Accuracy')
    
    # Box plot 2: Dev Acc by Number of Filters
    df.boxplot(column='dev_acc', by='num_filters', ax=ax2)
    ax2.set_title('Dev Accuracy Distribution by Number of Filters')
    ax2.set_xlabel('Number of Filters')
    ax2.set_ylabel('Development Accuracy')
    
    # Box plot 3: Dev Acc by Dropout Rate
    df.boxplot(column='dev_acc', by='dropout', ax=ax3)
    ax3.set_title('Dev Accuracy Distribution by Dropout Rate')
    ax3.set_xlabel('Dropout Rate')
    ax3.set_ylabel('Development Accuracy')
    
    # Box plot 4: Dev Acc by Number of Epochs
    df.boxplot(column='dev_acc', by='num_epochs', ax=ax4)
    ax4.set_title('Dev Accuracy Distribution by Number of Epochs')
    ax4.set_xlabel('Number of Epochs')
    ax4.set_ylabel('Development Accuracy')
    
    plt.tight_layout()
    plt.savefig(f'{plot_dir}/box_plots.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 4. Summary statistics
    print("\n" + "="*60)
    print("CNN EXPERIMENT SUMMARY")
    print("="*60)
    
    best_acc = df.loc[df['dev_acc'].idxmax()]
    best_f1 = df.loc[df['dev_f1'].idxmax()]
    
    print(f"Best Dev Accuracy: {best_acc['dev_acc']:.4f}")
    print(f"  - Learning Rate: {best_acc['lr']}")
    print(f"  - Epochs: {best_acc['num_epochs']}")
    print(f"  - Num Filters: {best_acc['num_filters']}")
    print(f"  - Dropout: {best_acc['dropout']}")
    print(f"  - F1 Score: {best_acc['dev_f1']:.4f}")
    print(f"  - Execution Time: {best_acc['execution_time']:.2f}s")
    
    print(f"\nBest Dev F1 Score: {best_f1['dev_f1']:.4f}")
    print(f"  - Learning Rate: {best_f1['lr']}")
    print(f"  - Epochs: {best_f1['num_epochs']}")
    print(f"  - Num Filters: {best_f1['num_filters']}")
    print(f"  - Dropout: {best_f1['dropout']}")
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
    
    print("\nNumber of Filters Performance:")
    filter_stats = df.groupby('num_filters').agg({'dev_acc': ['mean', 'std'], 'dev_f1': ['mean', 'std']}).round(4)
    print(filter_stats)
    
    print("\nDropout Rate Performance:")
    dropout_stats = df.groupby('dropout').agg({'dev_acc': ['mean', 'std'], 'dev_f1': ['mean', 'std']}).round(4)
    print(dropout_stats)
    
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
    
    output_dir = "./outputs/CNN"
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
    print("Convolutional Neural Network Hyperparameter Experiment")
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






