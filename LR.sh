#!/bin/bash

# Logistic Regression training script
# This script runs the logistic regression model with default parameters

python sentiment_classifier.py \
    --model LR \
    --feats UNIGRAM \
    --lr 0.1 \
    --num_epochs 20