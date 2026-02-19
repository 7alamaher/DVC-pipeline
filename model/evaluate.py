import joblib
import pandas as pd
from omegaconf import OmegaConf
from sklearn.metrics import accuracy_score, f1_score


def evaluate(config):
    print("Evaluating model...")

    X_test = joblib.load(config.features.test_features_save_path)
    test_df = pd.read_csv(config.data.test_csv_save_path)
    y_true = test_df["label"].values

    model = joblib.load(config.train.model_save_path)

    metric_fn = {
        "accuracy": accuracy_score,
        "f1_score": f1_score,
    }[config.evaluate.metric]

    y_pred = model.predict(X_test)
    result = metric_fn(y_true, y_pred)

    result_dict = {config.evaluate.metric: float(result)}
    OmegaConf.save(result_dict, config.evaluate.results_save_path)


if __name__ == "__main__":
    cfg = OmegaConf.load("./params.yaml")
    evaluate(cfg)
