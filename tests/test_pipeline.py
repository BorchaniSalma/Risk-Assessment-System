import pandas as pd
import pytest

from fullprocess import drift_detected, find_new_files
from ingestion import merge_multiple_dataframe
from scoring import score_model
from training import train_model


def test_ingestion_merges_files_and_records_them(tmp_path, sample_csv):
    source = tmp_path / 'source'
    source.mkdir()
    df = pd.read_csv(sample_csv)
    df.head(120).to_csv(source / 'b.csv', index=False)
    df.tail(120).to_csv(source / 'a.csv', index=False)  # overlaps by 40 rows

    output = tmp_path / 'ingested'
    ingested = merge_multiple_dataframe(source, output)

    assert ingested == ['a.csv', 'b.csv']
    assert (output / 'ingestedfiles.txt').read_text().split() == ingested
    merged = pd.read_csv(output / 'finaldata.csv')
    assert len(merged) == 200  # duplicates removed
    assert pd.api.types.is_integer_dtype(merged['Geography'])


def test_train_then_score(tmp_path, sample_csv):
    # Training reads ingested (cleaned) data, as in the real pipeline
    source = tmp_path / 'source'
    source.mkdir()
    sample_csv.rename(source / 'sample.csv')
    merge_multiple_dataframe(source, tmp_path)
    model_file = train_model(model_output_path=tmp_path,
                             data_file=tmp_path / 'finaldata.csv')
    assert model_file.exists()

    # Scoring cleans raw data itself
    f1 = score_model(model_dir=tmp_path, data_file=source / 'sample.csv',
                     score_dir=tmp_path)
    assert 0.0 <= f1 <= 1.0
    assert float((tmp_path / 'latestscore.txt').read_text()) == \
        pytest.approx(f1)


def test_find_new_files(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    for name in ['train1.csv', 'train2.csv', 'new.csv', 'notes.txt']:
        (source / name).write_text('x')
    record = tmp_path / 'ingestedfiles.txt'
    record.write_text('train1.csv\ntrain2.csv\n')

    assert find_new_files(source, record) == ['new.csv']
    assert find_new_files(tmp_path / 'missing', record) == []


def test_drift_detected():
    assert drift_detected(deployed_score=0.6, new_score=0.5)
    assert not drift_detected(deployed_score=0.6, new_score=0.6)
    assert not drift_detected(deployed_score=0.6, new_score=0.7)
