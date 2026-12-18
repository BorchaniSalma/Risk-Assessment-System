'''
Risk Assessment System

Author : Salma Borchani

Date : 15th July 2024
'''
from pathlib import Path
import pandas as pd
import json
import logging
from glob import glob

from preprocessing import clean_dataset

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')

# Load config.json and get input and output paths
with open('config.json', 'r') as f:
    config = json.load(f)

INPUT_FOLDER_PATH = Path(config['input_folder_path'])
OUTPUT_FOLDER_PATH = Path(config['output_folder_path'])


def merge_multiple_dataframe(input_folder=INPUT_FOLDER_PATH,
                             output_folder=OUTPUT_FOLDER_PATH):
    """
    Merge multiple CSV files into a single CSV file and record ingested files.

    This function reads CSV files from the input folder, compiles them
    together into a single DataFrame, removes duplicate rows, encodes the
    categorical columns and writes the result to 'finaldata.csv' in the
    output folder. It also records the names of the ingested files in
    'ingestedfiles.txt' in the output folder.

    Args:
        input_folder (Path): Folder containing the source CSV files.
        output_folder (Path): Folder for 'finaldata.csv' and
            'ingestedfiles.txt'.

    Returns:
        list: Names of the ingested files.
    """
    input_folder = Path(input_folder)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    df_list = []  # Create an empty list to store DataFrames
    ingested_files = []   # List to store the names of ingested files

    # Sorted so that the merged file is the same on every platform
    csv_files = sorted(glob(str(input_folder / '*.csv')))

    for each_filename in csv_files:
        try:
            df = pd.read_csv(each_filename)
            if not df.empty:  # Check if the DataFrame is not empty
                df_list.append(df)
                # Record the ingested file
                ingested_files.append(Path(each_filename).name)
            else:
                logging.warning(f"Skipping empty file: {each_filename}")
        except pd.errors.EmptyDataError:
            logging.warning(f"Skipping empty file: {each_filename}")
        except Exception as e:
            logging.error(f"Error reading {each_filename}: {e}")

    output_csv_file = output_folder / 'finaldata.csv'
    if df_list:
        result = clean_dataset(df_list)
        result.to_csv(output_csv_file, index=False)
        logging.info(f"Merged data saved to {output_csv_file}")
    else:
        logging.warning("No valid data found in the input files.")

    # Save the list of ingested files
    ingested_files_log = output_folder / 'ingestedfiles.txt'
    with ingested_files_log.open('w') as file:
        for ingested_file in ingested_files:
            file.write(ingested_file + '\n')
    logging.info(f"Ingested files list saved to {ingested_files_log}")

    return ingested_files


if __name__ == '__main__':
    merge_multiple_dataframe()
