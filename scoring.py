"""
Risk Assessment System

Author : Salma Borchani

Date : 15th July 2024
"""

import pandas as pd
import pickle
import json
import logging
from pathlib import Path
from sklearn import metrics

from preprocessing import clean_dataset, split_features_target

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')

# Load config.json and get path variables
with open('config.json', 'r') as f:
    config = json.load(f)

dataset_csv_path = Path(config['output_folder_path'])
test_data_path = Path(config['test_data_path'])
model_path = Path(config['prod_deployment_path'])


def clean_test_dataset(df_list):
    """
    Concatenate DataFrames, remove duplicate rows and encode string columns.

    Uses the same encoding as ingestion (see preprocessing.py), so test data
    and training data get identical category codes.

    Args:
        df_list (list or pd.DataFrame): One DataFrame or a list of them.

    Returns:
        pd.DataFrame: The cleaned, encoded data.
    """
    return clean_dataset(df_list)


def score_model(model_dir=model_path,
                data_file=test_data_path / 'testdata.csv',
                score_dir=model_path):
    """
    Calculate the F1 score of a trained model on a dataset.

    Loads 'bettertrainedmodel.pkl' from model_dir, scores it on data_file and,
    if score_dir is given, writes the F1 score to 'latestscore.txt' there.

    Args:
        model_dir (Path): Folder containing the model to score.
        data_file (Path): CSV file with features and the 'Exited' target.
        score_dir (Path, optional): Where to write 'latestscore.txt'.
            Pass None to only return the score.

    Returns:
        float: The F1 score.
    """
    data = clean_test_dataset(pd.read_csv(data_file))
    X, y = split_features_target(data)
    if y is None:
        raise ValueError(f"Target column 'Exited' not found in {data_file}")

    # Load the trained model
    with open(Path(model_dir) / 'bettertrainedmodel.pkl', 'rb') as file:
        model = pickle.load(file)

    f1_score = metrics.f1_score(y, model.predict(X))
    logging.info(f"Calculated F1 score: {f1_score}")

    if score_dir is not None:
        score_file_path = Path(score_dir) / 'latestscore.txt'
        with open(score_file_path, 'w') as score_file:
            score_file.write(str(f1_score))
        logging.info(f"F1 score written to {score_file_path}")

    return f1_score


if __name__ == '__main__':
    score_model()
