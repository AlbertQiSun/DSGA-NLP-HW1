#!/bin/bash

# Recurrent Neural Network (LSTM) training script
# This script runs the RNN model with default parameters

python sentiment_classifier.py \
    --model RNN \
    --lr 0.001 \
    --num_epochs 10 \
    --hidden_size 100 \
    --num_layers 2 \
    --dropout 0.5






