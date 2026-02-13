import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sentence_transformers import SentenceTransformer


class SemanticClassifier:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.embedder = SentenceTransformer(model_name)
        self.classifier = LogisticRegression(max_iter=1000)

    def encode(self, texts):
        return self.embedder.encode(texts, convert_to_numpy=True)

    def train(self, texts, labels):
        embeddings = self.encode(texts)
        self.classifier.fit(embeddings, labels)

    def evaluate(self, texts, labels):
        embeddings = self.encode(texts)
        predictions = self.classifier.predict(embeddings)
        acc = accuracy_score(labels, predictions)
        return acc, classification_report(labels, predictions)
