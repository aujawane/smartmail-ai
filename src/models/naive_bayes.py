"""Multinomial Naive Bayes email classifier using scikit-learn."""
from pathlib import Path
import joblib
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

class SpamClassifier:
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def predict_spam_probability(self, texts: list[str]) -> list[float]:
        if not texts:
            return []
        spam_index = list(self.pipeline.classes_).index(1)
        return self.pipeline.predict_proba(texts)[:, spam_index].tolist()

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path, compress=3)

    @classmethod
    def load(cls, path):
        return cls(joblib.load(path))


def train_model(texts, labels, vectorizer='count', ngram_max=1, alpha=1.0):
    if vectorizer not in ('count', 'tfidf'):
        raise ValueError('Unknown vectorizer')
    factory = CountVectorizer if vectorizer == 'count' else TfidfVectorizer
    pipeline = Pipeline([
        ('vectorizer', factory(ngram_range=(1, ngram_max), min_df=1)),
        ('classifier', MultinomialNB(alpha=alpha)),
    ])
    pipeline.fit(texts, labels)
    return SpamClassifier(pipeline)


def load_model(path):
    return SpamClassifier.load(path)
