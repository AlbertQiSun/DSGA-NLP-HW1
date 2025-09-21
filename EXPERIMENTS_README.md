# Logistic Regression Hyperparameter Experiments

This directory contains scripts for running comprehensive hyperparameter experiments on the Logistic Regression model.

## Files

### Core Scripts
- **`lr_experiments.py`** - Main experiment script that runs LR with different hyperparameter combinations
- **`view_results.py`** - Script to view the latest experiment results and plots
- **`LR.sh`** - Shell script for running single LR experiments
- **`DAN.sh`** - Shell script for running DAN experiments

### Generated Outputs
- **`outputs/LR/experiments_YYYYMMDD_HHMMSS.json`** - Detailed experiment results in JSON format
- **`outputs/LR/plots/`** - Directory containing visualization plots:
  - `heatmaps.png` - Heatmaps showing performance across parameter combinations
  - `line_plots.png` - Line plots showing trends vs epochs and learning rates
  - `surface_plots.png` - 3D surface plots of the performance landscape

## Usage

### Running Full Experiments
```bash
# Run all hyperparameter combinations (20 experiments)
python lr_experiments.py
```

This will test:
- **Learning rates**: 0.1, 0.05, 0.02, 0.01
- **Epochs**: 5, 10, 20, 50, 100
- **Total combinations**: 4 × 5 = 20 experiments

### Viewing Results
```bash
# View the latest experiment results and plots
python view_results.py
```

### Individual Runs
```bash
# Run single experiment with specific parameters
./LR.sh

# Or with custom parameters
python sentiment_classifier.py --model LR --lr 0.05 --num_epochs 20
```

## Experiment Results

The script automatically:
1. **Runs experiments** with all parameter combinations
2. **Saves detailed results** to timestamped JSON files
3. **Generates visualizations**:
   - Heatmaps showing performance across all parameter combinations
   - Line plots showing trends for different learning rates and epochs
   - 3D surface plots showing the performance landscape
4. **Provides summary statistics** including best parameters and overall performance

### Key Findings

Based on the experiment results:
- **Best Performance**: Learning Rate = 0.05, Epochs = 20
  - Dev Accuracy: ~78.2%
  - Dev F1 Score: ~79.0%
- **Performance is relatively stable** across different hyperparameter combinations
- **Higher learning rates** (0.1) can sometimes lead to slight overfitting with many epochs
- **Lower learning rates** (0.01) require more epochs to converge

## Visualization Details

### 1. Heatmaps (`heatmaps.png`)
- Shows dev accuracy and F1 scores as color-coded matrices
- X-axis: Number of epochs
- Y-axis: Learning rate
- Darker colors indicate better performance

### 2. Line Plots (`line_plots.png`)
- Four subplots showing different perspectives:
  - Dev Accuracy vs Epochs (by Learning Rate)
  - Dev F1 vs Epochs (by Learning Rate)  
  - Dev Accuracy vs Learning Rate (by Epochs)
  - Dev F1 vs Learning Rate (by Epochs)

### 3. Surface Plots (`surface_plots.png`)
- 3D surface plots showing the performance landscape
- Helps visualize the interaction between learning rate and epochs
- Separate surfaces for accuracy and F1 score

## Requirements

```bash
pip install matplotlib seaborn pandas
```

## Output File Structure

```
outputs/LR/
├── experiments_YYYYMMDD_HHMMSS.json    # Detailed results
├── output_N.txt                        # Individual run predictions  
├── output_N.json                       # Individual run results
└── plots/
    ├── heatmaps.png
    ├── line_plots.png
    └── surface_plots.png
```

## Customization

To modify the experiment parameters, edit the `lr_experiments.py` file:

```python
# In run_experiments() function
lr_values = [0.1, 0.05, 0.02, 0.01]      # Modify learning rates
epoch_values = [5, 10, 20, 50, 100]      # Modify epoch values
```

You can also add different feature types by modifying the `feats` parameter in the `run_lr_experiment()` function.
