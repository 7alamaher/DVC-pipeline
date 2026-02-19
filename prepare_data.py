import pandas as pd
from omegaconf import OmegaConf
from sklearn.model_selection import train_test_split


def prepare_data(config):
    print("Preparing data...")

    df = pd.read_csv(config.data.csv_file_path)

    # Convert sentiment strings to numeric labels
    df["label"] = pd.factorize(df["sentiment"])[0]

    train_df, test_df = train_test_split(
        df,
        test_size=config.data.test_set_ratio,
        stratify=df["sentiment"],
        random_state=1234,
    )

    train_df.to_csv(config.data.train_csv_save_path, index=False)
    test_df.to_csv(config.data.test_csv_save_path, index=False)


if __name__ == "__main__":
    cfg = OmegaConf.load("./model/params.yaml")
    prepare_data(cfg)

