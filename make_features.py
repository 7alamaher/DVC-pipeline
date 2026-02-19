import pandas as pd
from omegaconf import OmegaConf
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import joblib


def make_features(config):
    print("Making features...")

    train_df = pd.read_csv(config.data.train_csv_save_path)
    test_df = pd.read_csv(config.data.test_csv_save_path)

    vectorizer_cls = {
        "count-vectorizer": CountVectorizer,
        "tfidf-vectorizer": TfidfVectorizer,
    }[config.features.vectorizer]

    vectorizer = vectorizer_cls(stop_words="english")

    train_inputs = vectorizer.fit_transform(train_df["review"])
    test_inputs = vectorizer.transform(test_df["review"])

    joblib.dump(train_inputs, config.features.train_features_save_path)
    joblib.dump(test_inputs, config.features.test_features_save_path)


if __name__ == "__main__":
    cfg = OmegaConf.load("./model/params.yaml")
    make_features(cfg)
