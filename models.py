# models.py

import torch
import torch.nn as nn
from torch import optim
import numpy as np
import random
from typing import List
from sentiment_data import *
from utils import *
from collections import Counter

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

class SentimentClassifier(object):
    """
    Sentiment classifier base type
    """

    def predict(self, ex_words: List[str]) -> int:
        """
        Makes a prediction on the given sentence
        :param ex_words: words to predict on
        :return: 0 or 1 with the label
        """
        raise Exception("Don't call me, call my subclasses")

    def predict_all(self, all_ex_words: List[List[str]]) -> List[int]:
        """
        You can leave this method with its default implementation, or you can override it to a batched version of
        prediction if you'd like. Since testing only happens once, this is less critical to optimize than training
        for the purposes of this assignment.
        :param all_ex_words: A list of all exs to do prediction on
        :return:
        """
        return [self.predict(ex_words) for ex_words in all_ex_words]


class TrivialSentimentClassifier(SentimentClassifier):
    def predict(self, ex_words: List[str]) -> int:
        """
        :param ex:
        :return: 1, always predicts positive class
        """
        return 1


class FeatureExtractor(object):
    """
    Feature extraction base type. Takes a sentence and returns an indexed list of features.
    """

    def get_indexer(self):
        raise Exception("Don't call me, call my subclasses")

    def extract_features(self, sentence: List[str], add_to_indexer: bool = False) -> Counter:
        """
        Extract features from a sentence represented as a list of words. Includes a flag add_to_indexer to
        :param sentence: words in the example to featurize
        :param add_to_indexer: True if we should grow the dimensionality of the featurizer if new features are encountered.
        At test time, any unseen features should be discarded, but at train time, we probably want to keep growing it.
        :return: A feature vector. We suggest using a Counter[int], which can encode a sparse feature vector (only
        a few indices have nonzero value) in essentially the same way as a map. However, you can use whatever data
        structure you prefer, since this does not interact with the framework code.
        """
        raise Exception("Don't call me, call my subclasses")


class UnigramFeatureExtractor(FeatureExtractor):
    """
    Extracts unigram bag-of-words features from a sentence. It's up to you to decide how you want to handle counts
    and any additional preprocessing you want to do.
    """

    def __init__(self, indexer: Indexer):
        self.indexer = indexer

    def get_indexer(self):
        return self.indexer

    def extract_features(self, sentence: List[str], add_to_indexer: bool = False) -> Counter:
        """
        Extract unigram features from a sentence
        :param sentence: list of words in the sentence
        :param add_to_indexer: whether to add new words to the indexer
        :return: Counter mapping feature indices to counts
        """
        feature_counter = Counter()
        
        for word in sentence:
            # Get the index of the word, adding it if add_to_indexer is True
            word_idx = self.indexer.add_and_get_index(word, add=add_to_indexer)
            if word_idx != -1:  # Only add if word is in indexer
                feature_counter[word_idx] += 1
                
        return feature_counter


class BigramFeatureExtractor(FeatureExtractor):
    """
    Bigram feature extractor analogous to the unigram one.
    """

    def __init__(self, indexer: Indexer):
        self.indexer = indexer

    def get_indexer(self):
        return self.indexer

    def extract_features(self, sentence: List[str], add_to_indexer: bool = False) -> Counter:
        """
        Extract bigram features from a sentence
        :param sentence: list of words in the sentence
        :param add_to_indexer: whether to add new bigrams to the indexer
        :return: Counter mapping feature indices to counts
        """
        feature_counter = Counter()
        
        # Add unigram features
        for word in sentence:
            word_idx = self.indexer.add_and_get_index(word, add=add_to_indexer)
            if word_idx != -1:
                feature_counter[word_idx] += 1
        
        # Add bigram features
        for i in range(len(sentence) - 1):
            bigram = sentence[i] + "_" + sentence[i + 1]
            bigram_idx = self.indexer.add_and_get_index(bigram, add=add_to_indexer)
            if bigram_idx != -1:
                feature_counter[bigram_idx] += 1
                
        return feature_counter


class BetterFeatureExtractor(FeatureExtractor):
    """
    Better feature extractor...try whatever you can think of!
    """

    def __init__(self, indexer: Indexer):
        self.indexer = indexer

    def get_indexer(self):
        return self.indexer

    def extract_features(self, sentence: List[str], add_to_indexer: bool = False) -> Counter:
        """
        Extract enhanced features from a sentence including unigrams, bigrams, and additional features
        :param sentence: list of words in the sentence
        :param add_to_indexer: whether to add new features to the indexer
        :return: Counter mapping feature indices to counts
        """
        feature_counter = Counter()
        
        # Add unigram features
        for word in sentence:
            word_idx = self.indexer.add_and_get_index(word, add=add_to_indexer)
            if word_idx != -1:
                feature_counter[word_idx] += 1
        
        # Add bigram features
        for i in range(len(sentence) - 1):
            bigram = sentence[i] + "_" + sentence[i + 1]
            bigram_idx = self.indexer.add_and_get_index(bigram, add=add_to_indexer)
            if bigram_idx != -1:
                feature_counter[bigram_idx] += 1
        
        # Add trigram features
        for i in range(len(sentence) - 2):
            trigram = sentence[i] + "_" + sentence[i + 1] + "_" + sentence[i + 2]
            trigram_idx = self.indexer.add_and_get_index(trigram, add=add_to_indexer)
            if trigram_idx != -1:
                feature_counter[trigram_idx] += 1
        
        # Add sentence length feature
        length_feature = "LENGTH_" + str(min(len(sentence), 20))  # Cap at 20 to avoid too many features
        length_idx = self.indexer.add_and_get_index(length_feature, add=add_to_indexer)
        if length_idx != -1:
            feature_counter[length_idx] = 1
        
        # Add prefix and suffix features
        for word in sentence:
            if len(word) >= 3:
                prefix = "PREFIX_" + word[:3]
                suffix = "SUFFIX_" + word[-3:]
                prefix_idx = self.indexer.add_and_get_index(prefix, add=add_to_indexer)
                suffix_idx = self.indexer.add_and_get_index(suffix, add=add_to_indexer)
                if prefix_idx != -1:
                    feature_counter[prefix_idx] += 1
                if suffix_idx != -1:
                    feature_counter[suffix_idx] += 1
                
        return feature_counter


class LogisticRegressionClassifier(SentimentClassifier):
    """
    Implement this class -- you should at least have init() and implement the predict method from the SentimentClassifier
    superclass. Hint: you'll probably need this class to wrap both the weight vector and featurizer -- feel free to
    modify the constructor to pass these in.
    """
    def __init__(self, weights: np.ndarray, feat_extractor: FeatureExtractor):
        self.weights = weights
        self.feat_extractor = feat_extractor

    def predict(self, ex_words: List[str]) -> int:
        """
        Make a prediction on the given sentence
        :param ex_words: words to predict on
        :return: 0 or 1 with the predicted label
        """
        # Extract features (don't add to indexer during prediction)
        features = self.feat_extractor.extract_features(ex_words, add_to_indexer=False)
        
        # Compute dot product between weights and features
        score = 0.0
        for feature_idx, count in features.items():
            if feature_idx < len(self.weights):
                score += self.weights[feature_idx] * count
        
        # Apply sigmoid and return binary prediction
        prob = 1.0 / (1.0 + np.exp(-score))
        return 1 if prob >= 0.5 else 0


def train_logistic_regression(args, train_exs: List[SentimentExample], feat_extractor: FeatureExtractor) -> LogisticRegressionClassifier:
    """
    Train a logistic regression model using basic SGD.
    :param train_exs: training set, List of SentimentExample objects
    :param feat_extractor: feature extractor to use
    :return: trained LogisticRegressionClassifier model
    """
    # Extract features from all training examples
    print("Extracting features...")
    feature_vectors = []
    labels = []
    
    for ex in train_exs:
        features = feat_extractor.extract_features(ex.words, add_to_indexer=True)
        feature_vectors.append(features)
        labels.append(ex.label)
    
    # Get the number of features
    num_features = len(feat_extractor.get_indexer())
    print(f"Number of features: {num_features}")
    
    # Initialize weights
    weights = np.zeros(num_features)
    
    # Training hyperparameters
    learning_rate = 0.05
    num_epochs = 20
    
    print("Training logistic regression with SGD...")
    for epoch in range(num_epochs):
        total_loss = 0.0
        
        # Shuffle training examples
        indices = list(range(len(train_exs)))
        random.shuffle(indices)
        
        for idx in indices:
            features = feature_vectors[idx]
            label = labels[idx]
            
            # Compute prediction
            score = 0.0
            for feature_idx, count in features.items():
                score += weights[feature_idx] * count
            
            # Apply sigmoid
            prob = 1.0 / (1.0 + np.exp(-score))
            
            # Compute loss (negative log likelihood)
            loss = -label * np.log(prob + 1e-10) - (1 - label) * np.log(1 - prob + 1e-10)
            total_loss += loss
            
            # Compute gradient and update weights (basic SGD)
            error = prob - label
            for feature_idx, count in features.items():
                weights[feature_idx] -= learning_rate * error * count
        
        if epoch % 5 == 0:
            print(f"Epoch {epoch}, Loss: {total_loss:.4f}")
    
    return LogisticRegressionClassifier(weights, feat_extractor)


def train_logistic_regression_momentum(args, train_exs: List[SentimentExample], feat_extractor: FeatureExtractor) -> LogisticRegressionClassifier:
    """
    Train a logistic regression model using momentum-based SGD.
    Alternative to Adam optimizer - simpler but still much better than vanilla SGD.
    :param train_exs: training set, List of SentimentExample objects
    :param feat_extractor: feature extractor to use
    :return: trained LogisticRegressionClassifier model
    """
    # Extract features from all training examples
    print("Extracting features...")
    feature_vectors = []
    labels = []
    
    for ex in train_exs:
        features = feat_extractor.extract_features(ex.words, add_to_indexer=True)
        feature_vectors.append(features)
        labels.append(ex.label)
    
    # Get the number of features
    num_features = len(feat_extractor.get_indexer())
    print(f"Number of features: {num_features}")
    
    # Initialize weights with small random values
    weights = np.random.normal(0, 0.01, num_features)
    
    # Momentum SGD parameters
    learning_rate = args.lr
    num_epochs = args.num_epochs
    momentum = 0.9  # momentum coefficient
    
    # Momentum state
    velocity = np.zeros(num_features)
    
    print("Training logistic regression with Momentum SGD...")
    for epoch in range(num_epochs):
        total_loss = 0.0
        
        # Shuffle training examples
        indices = list(range(len(train_exs)))
        random.shuffle(indices)
        
        for idx in indices:
            features = feature_vectors[idx]
            label = labels[idx]
            
            # Compute prediction
            score = 0.0
            for feature_idx, count in features.items():
                score += weights[feature_idx] * count
            
            # Apply sigmoid with numerical stability
            if score > 500:
                prob = 1.0
            elif score < -500:
                prob = 0.0
            else:
                prob = 1.0 / (1.0 + np.exp(-score))
            
            # Compute loss (negative log likelihood)
            loss = -label * np.log(prob + 1e-10) - (1 - label) * np.log(1 - prob + 1e-10)
            total_loss += loss
            
            # Compute gradients
            error = prob - label
            gradients = np.zeros(num_features)
            for feature_idx, count in features.items():
                gradients[feature_idx] = error * count
            
            # Momentum update
            velocity = momentum * velocity + learning_rate * gradients
            weights -= velocity
        
        if epoch % 5 == 0:
            print(f"Epoch {epoch}, Loss: {total_loss:.4f}")
    
    return LogisticRegressionClassifier(weights, feat_extractor)


def train_linear_model(args, train_exs: List[SentimentExample], dev_exs: List[SentimentExample]) -> SentimentClassifier:
    """
    Main entry point for your linear model. You may modify this, but do not need to.
    :param args: args bundle from sentiment_classifier.py
    :param train_exs: training set, List of SentimentExample objects
    :param dev_exs: dev set, List of SentimentExample objects. You can use this for validation throughout the training
    process, but you should *not* directly train on this data.
    :return: trained SentimentClassifier model, of whichever type is specified
    """
    # Initialize feature extractor
    if args.model == "TRIVIAL":
        feat_extractor = None
    elif args.feats == "UNIGRAM":
        # Add additional preprocessing code here
        feat_extractor = UnigramFeatureExtractor(Indexer())
    elif args.feats == "BIGRAM":
        # Add additional preprocessing code here
        feat_extractor = BigramFeatureExtractor(Indexer())
    elif args.feats == "BETTER":
        # Add additional preprocessing code here
        feat_extractor = BetterFeatureExtractor(Indexer())
    else:
        raise Exception("Pass in UNIGRAM, BIGRAM, or BETTER to run the appropriate system")

    # Train the model
    if args.model == "TRIVIAL":
        return TrivialSentimentClassifier()
    else:
        model = train_logistic_regression(args, train_exs, feat_extractor)
    return model


class DeepAveragingNetwork(nn.Module):
    """
    Deep averaging network for sentiment classification
    """
    def __init__(self, word_embeddings: WordEmbeddings, hidden_dim: int, num_classes: int = 2):
        super(DeepAveragingNetwork, self).__init__()
        self.word_embeddings = word_embeddings
        self.embedding_dim = word_embeddings.get_embedding_length()
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        
        # Use nn.Embedding layer initialized with pretrained embeddings
        self.embedding = word_embeddings.get_initialized_embedding_layer(frozen=True)
        
        # Define layers
        self.hidden1 = nn.Linear(self.embedding_dim, hidden_dim)
        self.hidden2 = nn.Linear(hidden_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, num_classes)
        self.leaky_relu = nn.LeakyReLU()
        self.log_softmax = nn.LogSoftmax(dim=0)
        
        # Initialize weights
        nn.init.xavier_uniform_(self.hidden1.weight)
        nn.init.xavier_uniform_(self.hidden2.weight)
        nn.init.xavier_uniform_(self.output.weight)

    def forward(self, word_indices):
        """
        Forward pass through the network
        :param word_indices: tensor of word indices for the sentence [seq_len]
        :return: log probabilities over classes
        """
        # Get embeddings using nn.Embedding
        embeddings = self.embedding(word_indices)  # [seq_len, embedding_dim]
        
        # Average the embeddings
        averaged_embedding = torch.mean(embeddings, dim=0)  # [embedding_dim]
        
        # Forward through the network
        h1 = self.leaky_relu(self.hidden1(averaged_embedding))
        h2 = self.leaky_relu(self.hidden2(h1))
        output = self.output(h2)
        return self.log_softmax(output)


class NeuralSentimentClassifier(SentimentClassifier):
    """
    Implement your NeuralSentimentClassifier here. This should wrap an instance of the network with learned weights
    along with everything needed to run it on new data (word embeddings, etc.)
    """
    def __init__(self, network: DeepAveragingNetwork):
        self.network = network

    def predict(self, ex_words: List[str]) -> int:
        """
        Make a prediction on the given sentence
        :param ex_words: words to predict on
        :return: 0 or 1 with the predicted label
        """
        # Convert words to indices
        word_indices = []
        for word in ex_words:
            word_idx = self.network.word_embeddings.word_indexer.index_of(word)
            if word_idx != -1:
                word_indices.append(word_idx)
            else:
                # Use UNK token index (which is 1 based on the WordEmbeddings implementation)
                word_indices.append(1)
        
        if len(word_indices) == 0:
            # Handle empty sentence - use UNK token
            word_indices = [1]
        
        # Convert to tensor
        word_indices_tensor = torch.LongTensor(word_indices)
        
        # Get prediction from network
        self.network.eval()
        with torch.no_grad():
            log_probs = self.network(word_indices_tensor)
            prediction = torch.argmax(log_probs).item()
        
        return prediction


def train_deep_averaging_network(args, train_exs: List[SentimentExample], dev_exs: List[SentimentExample], word_embeddings: WordEmbeddings) -> NeuralSentimentClassifier:
    """
    Main entry point for your deep averaging network model.
    :param args: Command-line args so you can access them here
    :param train_exs: training examples
    :param dev_exs: development set, in case you wish to evaluate your model during training
    :param word_embeddings: set of loaded word embeddings
    :return: A trained NeuralSentimentClassifier model
    """
    # Network hyperparameters
    hidden_dim = args.hidden_size
    num_classes = 2
    learning_rate = args.lr
    num_epochs = args.num_epochs
    
    print(f"Training deep averaging network with embedding dim: {word_embeddings.get_embedding_length()}, hidden dim: {hidden_dim}")
    
    # Create network with word embeddings
    network = DeepAveragingNetwork(word_embeddings, hidden_dim, num_classes)
    optimizer = optim.Adam(network.parameters(), lr=learning_rate)
    
    # Training loop
    for epoch in range(num_epochs):
        network.train()
        total_loss = 0.0
        correct = 0
        
        # Shuffle training examples
        indices = list(range(len(train_exs)))
        random.shuffle(indices)
        
        for idx in indices:
            ex = train_exs[idx]
            
            # Convert words to indices
            word_indices = []
            for word in ex.words:
                word_idx = word_embeddings.word_indexer.index_of(word)
                if word_idx != -1:
                    word_indices.append(word_idx)
                else:
                    # Use UNK token index
                    word_indices.append(1)
            
            if len(word_indices) == 0:
                continue  # Skip empty sentences
            
            # Convert to tensor
            word_indices_tensor = torch.LongTensor(word_indices)
            
            # Create target
            target = torch.LongTensor([ex.label])
            
            # Forward pass
            optimizer.zero_grad()
            log_probs = network(word_indices_tensor)
            
            # Compute loss
            loss = nn.NLLLoss()(log_probs.unsqueeze(0), target)
            total_loss += loss.item()
            
            # Check accuracy
            prediction = torch.argmax(log_probs).item()
            if prediction == ex.label:
                correct += 1
            
            # Backward pass
            loss.backward()
            optimizer.step()
        
        # Evaluate on dev set
        if len(dev_exs) > 0:
            network.eval()
            dev_correct = 0
            with torch.no_grad():
                for ex in dev_exs:
                    # Convert words to indices
                    word_indices = []
                    for word in ex.words:
                        word_idx = word_embeddings.word_indexer.index_of(word)
                        if word_idx != -1:
                            word_indices.append(word_idx)
                        else:
                            word_indices.append(1)  # UNK token
                    
                    if len(word_indices) == 0:
                        continue
                    
                    word_indices_tensor = torch.LongTensor(word_indices)
                    log_probs = network(word_indices_tensor)
                    prediction = torch.argmax(log_probs).item()
                    
                    if prediction == ex.label:
                        dev_correct += 1
            
            dev_accuracy = dev_correct / len(dev_exs) if len(dev_exs) > 0 else 0.0
        else:
            dev_accuracy = 0.0
        
        train_accuracy = correct / len(train_exs)
        print(f"Epoch {epoch + 1}: Loss = {total_loss:.4f}, Train Acc = {train_accuracy:.4f}, Dev Acc = {dev_accuracy:.4f}")
    
    return NeuralSentimentClassifier(network)


class ConvolutionalNetwork(nn.Module):
    """
    Convolutional Neural Network for sentiment classification
    """
    def __init__(self, word_embeddings: WordEmbeddings, num_filters: int = 100, filter_sizes: List[int] = [3, 4, 5], dropout: float = 0.5, num_classes: int = 2):
        super(ConvolutionalNetwork, self).__init__()
        self.word_embeddings = word_embeddings
        self.embedding_dim = word_embeddings.get_embedding_length()
        self.num_filters = num_filters
        self.filter_sizes = filter_sizes
        self.num_classes = num_classes
        
        # Use nn.Embedding layer initialized with pretrained embeddings
        self.embedding = word_embeddings.get_initialized_embedding_layer(frozen=True)
        
        # Convolutional layers with different filter sizes
        self.convs = nn.ModuleList([
            nn.Conv1d(self.embedding_dim, num_filters, kernel_size=filter_size)
            for filter_size in filter_sizes
        ])
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Output layer
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)
        self.log_softmax = nn.LogSoftmax(dim=0)
        
        # Initialize weights
        for conv in self.convs:
            nn.init.xavier_uniform_(conv.weight)
        nn.init.xavier_uniform_(self.fc.weight)

    def forward(self, word_indices):
        """
        Forward pass through the network
        :param word_indices: tensor of word indices for the sentence [seq_len]
        :return: log probabilities over classes
        """
        # Get embeddings using nn.Embedding
        embeddings = self.embedding(word_indices)  # [seq_len, embedding_dim]
        
        # Ensure minimum sequence length for largest filter
        min_seq_len = max(self.filter_sizes)
        if embeddings.size(0) < min_seq_len:
            # Pad with zeros if sequence is too short
            padding_size = min_seq_len - embeddings.size(0)
            padding = torch.zeros(padding_size, embeddings.size(1), device=embeddings.device)
            embeddings = torch.cat([embeddings, padding], dim=0)
        
        # Transpose for conv1d: [embedding_dim, seq_len]
        embeddings = embeddings.transpose(0, 1)
        
        # Apply convolutions with different filter sizes
        conv_outputs = []
        for conv in self.convs:
            # Apply convolution and ReLU
            conv_out = torch.relu(conv(embeddings.unsqueeze(0)))  # [1, num_filters, conv_len]
            
            # Max pooling over time
            pooled = torch.max(conv_out, dim=2)[0]  # [1, num_filters]
            conv_outputs.append(pooled.squeeze(0))  # [num_filters]
        
        # Concatenate all conv outputs
        concat_output = torch.cat(conv_outputs, dim=0)  # [len(filter_sizes) * num_filters]
        
        # Apply dropout
        dropped = self.dropout(concat_output)
        
        # Final classification layer
        output = self.fc(dropped)
        return self.log_softmax(output)


class RecurrentNetwork(nn.Module):
    """
    Recurrent Neural Network (LSTM) for sentiment classification
    """
    def __init__(self, word_embeddings: WordEmbeddings, hidden_dim: int = 100, num_layers: int = 2, dropout: float = 0.5, num_classes: int = 2):
        super(RecurrentNetwork, self).__init__()
        self.word_embeddings = word_embeddings
        self.embedding_dim = word_embeddings.get_embedding_length()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_classes = num_classes
        
        # Use nn.Embedding layer initialized with pretrained embeddings
        self.embedding = word_embeddings.get_initialized_embedding_layer(frozen=True)
        
        # LSTM layer
        self.lstm = nn.LSTM(self.embedding_dim, hidden_dim, num_layers, 
                           dropout=dropout if num_layers > 1 else 0, batch_first=False)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Output layer
        self.fc = nn.Linear(hidden_dim, num_classes)
        self.log_softmax = nn.LogSoftmax(dim=0)
        
        # Initialize weights
        nn.init.xavier_uniform_(self.fc.weight)

    def forward(self, word_indices):
        """
        Forward pass through the network
        :param word_indices: tensor of word indices for the sentence [seq_len]
        :return: log probabilities over classes
        """
        # Get embeddings using nn.Embedding
        embeddings = self.embedding(word_indices)  # [seq_len, embedding_dim]
        
        # Add batch dimension: [seq_len, 1, embedding_dim]
        embeddings = embeddings.unsqueeze(1)
        
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(embeddings)  # lstm_out: [seq_len, 1, hidden_dim]
        
        # Use the last hidden state for classification
        last_hidden = hidden[-1].squeeze(0)  # [hidden_dim]
        
        # Apply dropout
        dropped = self.dropout(last_hidden)
        
        # Final classification layer
        output = self.fc(dropped)
        return self.log_softmax(output)


def train_convolutional_network(args, train_exs: List[SentimentExample], dev_exs: List[SentimentExample], word_embeddings: WordEmbeddings) -> NeuralSentimentClassifier:
    """
    Train a CNN model for sentiment classification.
    :param args: Command-line args
    :param train_exs: training examples
    :param dev_exs: development set
    :param word_embeddings: set of loaded word embeddings
    :return: A trained NeuralSentimentClassifier model
    """
    # Network hyperparameters
    num_filters = getattr(args, 'num_filters', 100)
    filter_sizes = getattr(args, 'filter_sizes', [3, 4, 5])
    dropout = getattr(args, 'dropout', 0.5)
    num_classes = 2
    learning_rate = args.lr
    num_epochs = args.num_epochs
    
    print(f"Training CNN with embedding dim: {word_embeddings.get_embedding_length()}, num_filters: {num_filters}, filter_sizes: {filter_sizes}")
    
    # Create network
    network = ConvolutionalNetwork(word_embeddings, num_filters, filter_sizes, dropout, num_classes)
    optimizer = optim.Adam(network.parameters(), lr=learning_rate)
    
    # Training loop
    for epoch in range(num_epochs):
        network.train()
        total_loss = 0.0
        correct = 0
        
        # Shuffle training examples
        indices = list(range(len(train_exs)))
        random.shuffle(indices)
        
        for idx in indices:
            ex = train_exs[idx]
            
            # Convert words to indices
            word_indices = []
            for word in ex.words:
                word_idx = word_embeddings.word_indexer.index_of(word)
                if word_idx != -1:
                    word_indices.append(word_idx)
                else:
                    word_indices.append(1)  # UNK token
            
            if len(word_indices) == 0:
                continue  # Skip empty sentences
            
            # Convert to tensor
            word_indices_tensor = torch.LongTensor(word_indices)
            
            # Create target
            target = torch.LongTensor([ex.label])
            
            # Forward pass
            optimizer.zero_grad()
            log_probs = network(word_indices_tensor)
            
            # Compute loss
            loss = nn.NLLLoss()(log_probs.unsqueeze(0), target)
            total_loss += loss.item()
            
            # Check accuracy
            prediction = torch.argmax(log_probs).item()
            if prediction == ex.label:
                correct += 1
            
            # Backward pass
            loss.backward()
            optimizer.step()
        
        # Evaluate on dev set
        if len(dev_exs) > 0:
            network.eval()
            dev_correct = 0
            with torch.no_grad():
                for ex in dev_exs:
                    # Convert words to indices
                    word_indices = []
                    for word in ex.words:
                        word_idx = word_embeddings.word_indexer.index_of(word)
                        if word_idx != -1:
                            word_indices.append(word_idx)
                        else:
                            word_indices.append(1)  # UNK token
                    
                    if len(word_indices) == 0:
                        continue
                    
                    word_indices_tensor = torch.LongTensor(word_indices)
                    log_probs = network(word_indices_tensor)
                    prediction = torch.argmax(log_probs).item()
                    
                    if prediction == ex.label:
                        dev_correct += 1
            
            dev_accuracy = dev_correct / len(dev_exs) if len(dev_exs) > 0 else 0.0
        else:
            dev_accuracy = 0.0
        
        train_accuracy = correct / len(train_exs)
        print(f"Epoch {epoch + 1}: Loss = {total_loss:.4f}, Train Acc = {train_accuracy:.4f}, Dev Acc = {dev_accuracy:.4f}")
    
    return NeuralSentimentClassifier(network)


def train_recurrent_network(args, train_exs: List[SentimentExample], dev_exs: List[SentimentExample], word_embeddings: WordEmbeddings) -> NeuralSentimentClassifier:
    """
    Train an RNN (LSTM) model for sentiment classification.
    :param args: Command-line args
    :param train_exs: training examples
    :param dev_exs: development set
    :param word_embeddings: set of loaded word embeddings
    :return: A trained NeuralSentimentClassifier model
    """
    # Network hyperparameters
    hidden_dim = getattr(args, 'hidden_size', 100)
    num_layers = getattr(args, 'num_layers', 2)
    dropout = getattr(args, 'dropout', 0.5)
    num_classes = 2
    learning_rate = args.lr
    num_epochs = args.num_epochs
    
    print(f"Training RNN with embedding dim: {word_embeddings.get_embedding_length()}, hidden dim: {hidden_dim}, num_layers: {num_layers}")
    
    # Create network
    network = RecurrentNetwork(word_embeddings, hidden_dim, num_layers, dropout, num_classes)
    optimizer = optim.Adam(network.parameters(), lr=learning_rate)
    
    # Training loop
    for epoch in range(num_epochs):
        network.train()
        total_loss = 0.0
        correct = 0
        
        # Shuffle training examples
        indices = list(range(len(train_exs)))
        random.shuffle(indices)
        
        for idx in indices:
            ex = train_exs[idx]
            
            # Convert words to indices
            word_indices = []
            for word in ex.words:
                word_idx = word_embeddings.word_indexer.index_of(word)
                if word_idx != -1:
                    word_indices.append(word_idx)
                else:
                    word_indices.append(1)  # UNK token
            
            if len(word_indices) == 0:
                continue  # Skip empty sentences
            
            # Convert to tensor
            word_indices_tensor = torch.LongTensor(word_indices)
            
            # Create target
            target = torch.LongTensor([ex.label])
            
            # Forward pass
            optimizer.zero_grad()
            log_probs = network(word_indices_tensor)
            
            # Compute loss
            loss = nn.NLLLoss()(log_probs.unsqueeze(0), target)
            total_loss += loss.item()
            
            # Check accuracy
            prediction = torch.argmax(log_probs).item()
            if prediction == ex.label:
                correct += 1
            
            # Backward pass
            loss.backward()
            optimizer.step()
        
        # Evaluate on dev set
        if len(dev_exs) > 0:
            network.eval()
            dev_correct = 0
            with torch.no_grad():
                for ex in dev_exs:
                    # Convert words to indices
                    word_indices = []
                    for word in ex.words:
                        word_idx = word_embeddings.word_indexer.index_of(word)
                        if word_idx != -1:
                            word_indices.append(word_idx)
                        else:
                            word_indices.append(1)  # UNK token
                    
                    if len(word_indices) == 0:
                        continue
                    
                    word_indices_tensor = torch.LongTensor(word_indices)
                    log_probs = network(word_indices_tensor)
                    prediction = torch.argmax(log_probs).item()
                    
                    if prediction == ex.label:
                        dev_correct += 1
            
            dev_accuracy = dev_correct / len(dev_exs) if len(dev_exs) > 0 else 0.0
        else:
            dev_accuracy = 0.0
        
        train_accuracy = correct / len(train_exs)
        print(f"Epoch {epoch + 1}: Loss = {total_loss:.4f}, Train Acc = {train_accuracy:.4f}, Dev Acc = {dev_accuracy:.4f}")
    
    return NeuralSentimentClassifier(network)