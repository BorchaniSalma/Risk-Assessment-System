import pandas as pd

from preprocessing import (DROPPED_COLUMNS, clean_dataset,
                           encode_categoricals, split_features_target)


def test_encoding_does_not_depend_on_row_order():
    a = pd.DataFrame({'Geography': ['France', 'Germany'],
                      'Gender': ['Male', 'Female']})
    b = a.iloc[::-1].reset_index(drop=True)
    encoded_a = encode_categoricals(a)
    encoded_b = encode_categoricals(b).iloc[::-1].reset_index(drop=True)
    pd.testing.assert_frame_equal(encoded_a, encoded_b)
    assert encoded_a['Geography'].tolist() == [0, 1]
    assert encoded_a['Gender'].tolist() == [1, 0]


def test_unknown_category_is_minus_one():
    df = pd.DataFrame({'Geography': ['Italy']})
    assert encode_categoricals(df)['Geography'].tolist() == [-1]


def test_clean_dataset_concatenates_and_drops_duplicates():
    df = pd.DataFrame({'Gender': ['Male'], 'Age': [30]})
    result = clean_dataset([df, df.copy()])
    assert len(result) == 1


def test_split_features_target(sample_csv):
    data = clean_dataset(pd.read_csv(sample_csv))
    X, y = split_features_target(data)
    assert not set(DROPPED_COLUMNS) & set(X.columns)
    assert y.name == 'Exited'
    assert all(pd.api.types.is_numeric_dtype(X[c]) for c in X.columns)
