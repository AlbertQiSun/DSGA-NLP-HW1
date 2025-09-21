#!/bin/bash

# Deep Averaging Network training script
# This script runs the DAN model with default parameters

python sentiment_classifier.py \
    --model DAN \
    --lr 0.001 \
    --num_epochs 10 \
    --hidden_size 100
