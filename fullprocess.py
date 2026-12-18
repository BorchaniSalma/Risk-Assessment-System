"""
Risk Assessment System

Full monitoring loop, meant to run on a schedule (see cronjob.txt):

1. Look for CSV files in input_folder_path that the deployed model has not
   seen yet. Stop if there are none.
2. Ingest all source data.
3. Score the deployed model on the new data. If the score is not lower than
   the deployed score, there is no drift: stop.
4. Otherwise retrain, score and re-deploy the model, then run diagnostics,
   reporting and the API calls.

Author : Salma Borchani

Date : 18th July 2024
"""
import json
import logging
import subprocess
import sys
from pathlib import Path

from ingestion import merge_multiple_dataframe
from training import train_model
from scoring import score_model
from deployment import store_model_into_pickle
from reporting import confusion

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')

with open('config.json', 'r') as f:
    config = json.load(f)

input_folder_path = Path(config['input_folder_path'])
dataset_csv_path = Path(config['output_folder_path'])
prod_deployment_path = Path(config['prod_deployment_path'])


def find_new_files(input_folder, ingested_files_record):
    """
    List the CSV files in input_folder that are not in the ingested record.

    Args:
        input_folder (Path): Folder where new data files arrive.
        ingested_files_record (Path): 'ingestedfiles.txt' of the deployed
            model, one file name per line.

    Returns:
        list: Sorted names of the new CSV files.
    """
    input_folder = Path(input_folder)
    if not input_folder.is_dir():
        return []
    record = Path(ingested_files_record)
    already_ingested = set(record.read_text().split()) if record.exists() \
        else set()
    return sorted(p.name for p in input_folder.glob('*.csv')
                  if p.name not in already_ingested)


def drift_detected(deployed_score, new_score):
    """Return True if the deployed model scores worse on the new data."""
    return new_score < deployed_score


def main():
    """Run one iteration of the monitoring loop."""
    new_files = find_new_files(input_folder_path,
                               prod_deployment_path / 'ingestedfiles.txt')
    if not new_files:
        logging.info(f"No new data in {input_folder_path}: nothing to do.")
        return
    logging.info(f"New data found: {new_files}")

    merge_multiple_dataframe()

    # Model drift: score the deployed model on the newly ingested data
    deployed_score = float(
        (prod_deployment_path / 'latestscore.txt').read_text())
    new_score = score_model(model_dir=prod_deployment_path,
                            data_file=dataset_csv_path / 'finaldata.csv',
                            score_dir=None)
    logging.info(f"Deployed F1: {deployed_score:.4f}, "
                 f"F1 on new data: {new_score:.4f}")
    if not drift_detected(deployed_score, new_score):
        logging.info("No model drift: keeping the deployed model.")
        return

    logging.info("Model drift detected: retraining and re-deploying.")
    train_model()
    score_model()
    store_model_into_pickle()

    # Diagnostics and reporting for the re-deployed model
    subprocess.run([sys.executable, 'diagnostics.py'], check=False)
    confusion()
    # Requires the API to be running (python app.py)
    subprocess.run([sys.executable, 'apicalls.py'], check=False)


if __name__ == '__main__':
    main()
