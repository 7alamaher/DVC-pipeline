import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from omegaconf import OmegaConf


def train(config):
    print("Training model...")

    X = joblib.load(config.features.train_features_save_path)
    y = pd.read_csv(config.data.train_csv_save_path)["label"].values

    model = LogisticRegression(
        penalty=config.train.penalty,
        C=config.train.C,
        solver=config.train.solver,
    )

    model.fit(X, y)
    joblib.dump(model, config.train.model_save_path)


if __name__ == "__main__":
    cfg = OmegaConf.load("./model/params.yaml")
    train(cfg)
