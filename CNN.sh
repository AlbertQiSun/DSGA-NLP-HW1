#!/bin/bash

# Convolutional Neural Network training script
# This script runs the CNN model with default parameters

python sentiment_classifier.py \
    --model CNN \
    --lr 0.001 \
    --num_epochs 15 \
    --num_filters 100 \
    --filter_sizes 3 4 5 \
    --dropout 0.5






