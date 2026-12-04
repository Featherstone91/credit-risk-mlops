import pandas as pd
import pytest

from src.data import (
    EXCLUDED_COLUMNS,
    load_data,
    prepare_data,
    split_data,
    validate_data,
)


@pytest.fixture(scope="module")
def dataset():
    return load_data()


def test_dataset_dimensions(dataset):
    assert dataset.shape == (30000, 25)


def test_valid_dataset(dataset):
    validate_data(dataset)


def test_empty_dataset():
    with pytest.raises(ValueError, match="empty"):
        validate_data(pd.DataFrame())


def test_missing_values(dataset):
    invalid = dataset.head(100).copy()
    invalid.loc[invalid.index[0], "LIMIT_BAL"] = None

    with pytest.raises(ValueError, match="missing"):
        validate_data(invalid)


def test_duplicate_ids(dataset):
    invalid = dataset.head(100).copy()

    invalid.loc[invalid.index[1], "ID"] = (
        invalid.iloc[0]["ID"]
    )

    with pytest.raises(ValueError, match="Duplicate"):
        validate_data(invalid)


def test_invalid_target(dataset):
    invalid = dataset.head(100).copy()
    invalid.loc[invalid.index[0], "DEFAULT"] = 5

    with pytest.raises(ValueError, match="Invalid target"):
        validate_data(invalid)


def test_feature_preparation(dataset):
    X, y = prepare_data(dataset)

    assert X.shape == (30000, 19)
    assert len(y) == 30000
    assert "DEFAULT" not in X.columns
    assert set(y.unique()) == {0, 1}

    for column in EXCLUDED_COLUMNS:
        assert column not in X.columns


def test_split_dimensions(dataset):
    X, y = prepare_data(dataset)

    X_train, X_val, X_test, y_train, y_val, y_test = (
        split_data(X, y)
    )

    assert X_train.shape == (18000, 19)
    assert X_val.shape == (6000, 19)
    assert X_test.shape == (6000, 19)

    assert len(y_train) == 18000
    assert len(y_val) == 6000
    assert len(y_test) == 6000


def test_no_data_leakage_between_partitions(dataset):
    X, y = prepare_data(dataset)

    X_train, X_val, X_test, _, _, _ = split_data(X, y)

    train_ids = set(X_train.index)
    val_ids = set(X_val.index)
    test_ids = set(X_test.index)

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    assert len(train_ids | val_ids | test_ids) == len(X)


def test_stratified_split(dataset):
    X, y = prepare_data(dataset)

    _, _, _, y_train, y_val, y_test = split_data(X, y)

    for partition in [y_train, y_val, y_test]:
        assert abs(partition.mean() - y.mean()) < 0.005


def test_reproducible_split(dataset):
    X, y = prepare_data(dataset)

    first = split_data(X, y)
    second = split_data(X, y)

    for a, b in zip(first, second):
        assert a.equals(b)
