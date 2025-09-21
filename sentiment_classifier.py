# sentiment_classifier.py

import argparse
import json
import sys
import time
import os
import glob
from models import *
from sentiment_data import *
from typing import List

####################################################
# DO NOT MODIFY THIS FILE IN YOUR FINAL SUBMISSION #
####################################################


def get_next_output_index(output_dir: str) -> int:
    """
    Get the next available index for output files in the specified directory.
    :param output_dir: directory to check for existing output files
    :return: next available index
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        return 1
    
    # Find all existing output files
    existing_files = glob.glob(os.path.join(output_dir, "output_*.txt"))
    existing_json_files = glob.glob(os.path.join(output_dir, "output_*.json"))
    
    indices = []
    for file_path in existing_files + existing_json_files:
        filename = os.path.basename(file_path)
        try:
            # Extract index from filename like "output_1.txt" or "output_1.json"
            index_part = filename.split('_')[1].split('.')[0]
            indices.append(int(index_part))
        except (IndexError, ValueError):
            continue
    
    return max(indices) + 1 if indices else 1


def save_output_files(model_name: str, test_exs_predicted: List, results_data: dict, index: int):
    """
    Save output files with the specified index.
    :param model_name: name of the model (LR, DAN, etc.)
    :param test_exs_predicted: predicted test examples
    :param results_data: results dictionary to save as JSON
    :param index: index for the output files
    """
    output_dir = f"./outputs/{model_name}"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save prediction output
    output_txt_path = os.path.join(output_dir, f"output_{index}.txt")
    write_sentiment_examples(test_exs_predicted, output_txt_path)
    print(f"Predictions saved to: {output_txt_path}")
    
    # Save JSON results
    output_json_path = os.path.join(output_dir, f"output_{index}.json")
    with open(output_json_path, 'w') as f:
        json.dump(results_data, f, indent=2)
    print(f"Results saved to: {output_json_path}")


def _parse_args():
    """
    Command-line arguments to the system. --model switches between the main modes you'll need to use. The other arguments
    are provided for convenience.
    :return: the parsed args bundle
    """
    parser = argparse.ArgumentParser(description='trainer.py')
    parser.add_argument('--model', type=str, default='DAN', help='model to run (TRIVIAL, LR, DAN, CNN, or RNN)')
    parser.add_argument('--train_path', type=str, default='data/train.txt', help='path to train set (you should not need to modify)')
    parser.add_argument('--dev_path', type=str, default='data/dev.txt', help='path to dev set (you should not need to modify)')
    parser.add_argument('--blind_test_path', type=str, default='data/test-blind.txt', help='path to blind test set (you should not need to modify)')
    parser.add_argument('--test_output_path', type=str, default='test-blind.output.txt', help='output path for test predictions')
    parser.add_argument('--no_run_on_test', dest='run_on_test', default=True, action='store_false', help='skip printing output on the test set')
    parser.add_argument('--word_vecs_path', type=str, default='data/glove.6B.300d-relativized.txt', help='path to word embeddings to use')
    # Some common args have been pre-populated for you. Again, you can add more during development, but your code needs
    # to run with the default neural_sentiment_classifier for submission.
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--feats', type=str, default='UNIGRAM', help='features if using linear model')
    parser.add_argument('--num_epochs', type=int, default=10, help='number of epochs to train for')
    parser.add_argument('--hidden_size', type=int, default=100, help='hidden layer size')
    parser.add_argument('--batch_size', type=int, default=1, help='training batch size; 1 by default and you do not need to batch unless you want to')
    # CNN-specific parameters
    parser.add_argument('--num_filters', type=int, default=100, help='number of filters for CNN')
    parser.add_argument('--filter_sizes', type=int, nargs='+', default=[3, 4, 5], help='filter sizes for CNN')
    parser.add_argument('--dropout', type=float, default=0.5, help='dropout rate')
    # RNN-specific parameters
    parser.add_argument('--num_layers', type=int, default=2, help='number of layers for RNN')
    args = parser.parse_args()
    return args


def evaluate(classifier, exs):
    """
    Evaluates a given classifier on the given examples
    :param classifier: classifier to evaluate
    :param exs: the list of SentimentExamples to evaluate on
    :return: None (but prints output)
    """
    return print_evaluation([ex.label for ex in exs], classifier.predict_all([ex.words for ex in exs]))


def print_evaluation(golds: List[int], predictions: List[int]):
    """
    Prints evaluation statistics comparing golds and predictions, each of which is a sequence of 0/1 labels.
    Prints accuracy as well as precision/recall/F1 of the positive class, which can sometimes be informative if either
    the golds or predictions are highly biased.

    :param golds: gold labels
    :param predictions: pred labels
    :return:
    """
    num_correct = 0
    num_pos_correct = 0
    num_pred = 0
    num_gold = 0
    num_total = 0
    if len(golds) != len(predictions):
        raise Exception("Mismatched gold/pred lengths: %i / %i" % (len(golds), len(predictions)))
    for idx in range(0, len(golds)):
        gold = golds[idx]
        prediction = predictions[idx]
        if prediction == gold:
            num_correct += 1
        if prediction == 1:
            num_pred += 1
        if gold == 1:
            num_gold += 1
        if prediction == 1 and gold == 1:
            num_pos_correct += 1
        num_total += 1
    acc = float(num_correct) / num_total
    output_str = "Accuracy: %i / %i = %f" % (num_correct, num_total, acc)
    prec = float(num_pos_correct) / num_pred if num_pred > 0 else 0.0
    rec = float(num_pos_correct) / num_gold if num_gold > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec > 0 and rec > 0 else 0.0
    output_str += ";\nPrecision (fraction of predicted positives that are correct): %i / %i = %f" % (num_pos_correct, num_pred, prec)
    output_str += ";\nRecall (fraction of true positives predicted correctly): %i / %i = %f" % (num_pos_correct, num_gold, rec)
    output_str += ";\nF1 (harmonic mean of precision and recall): %f;\n" % f1
    print(output_str)
    return acc, f1, output_str


if __name__ == '__main__':
    args = _parse_args()
    print(args)

    # Load train, dev, and test exs and index the words.
    train_exs = read_sentiment_examples(args.train_path)
    dev_exs = read_sentiment_examples(args.dev_path)
    test_exs = read_blind_sst_examples(args.blind_test_path)
    print(repr(len(train_exs)) + " / " + repr(len(dev_exs)) + " / " + repr(len(test_exs)) + " train/dev/test examples")

    word_embeddings = read_word_embeddings(args.word_vecs_path)

    # Train and evaluate
    start_time = time.time()
    if args.model == "DAN":
        model = train_deep_averaging_network(args, train_exs, dev_exs, word_embeddings)
    elif args.model == "CNN":
        model = train_convolutional_network(args, train_exs, dev_exs, word_embeddings)
    elif args.model == "RNN":
        model = train_recurrent_network(args, train_exs, dev_exs, word_embeddings)
    elif args.model == "LR":
        model = train_linear_model(args, train_exs, dev_exs)
    else:
        model = TrivialSentimentClassifier()
    print("=====Train Accuracy=====")
    train_acc, train_f1, train_out = evaluate(model, train_exs)
    print("=====Dev Accuracy=====")
    dev_acc, dev_f1, dev_out = evaluate(model, dev_exs)
    train_eval_time = time.time() - start_time
    print("Time for training and evaluation: %.2f seconds" % train_eval_time)

    # Prepare results data
    data = {'dev_acc': dev_acc, 'dev_f1': dev_f1, 'execution_time': train_eval_time, 'output': dev_out}
    print("=====Results=====")
    print(json.dumps(data, indent=2))

    # Write the test set output with automatic file management
    if args.run_on_test:
        test_exs_predicted = [SentimentExample(words, model.predict(words)) for words in test_exs]
        
        # Get next available index and save files
        output_dir = f"./outputs/{args.model}"
        next_index = get_next_output_index(output_dir)
        save_output_files(args.model, test_exs_predicted, data, next_index)
        
        # Also save to the original path for backward compatibility
        write_sentiment_examples(test_exs_predicted, args.test_output_path)
