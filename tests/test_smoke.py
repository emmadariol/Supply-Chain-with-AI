import pytest

from src.data_loading import EXPECTED_DATASETS, dataset_availability, load_parquet_dataset


def test_expected_datasets_are_defined() -> None:
    assert "daily_demand" in EXPECTED_DATASETS
    assert "warehouse_product_config" in EXPECTED_DATASETS


def test_dataset_availability_has_expected_columns() -> None:
    availability = dataset_availability()
    assert {"dataset_name", "filename", "exists", "path"}.issubset(availability.columns)
    assert len(availability) == len(EXPECTED_DATASETS)


def test_dataset_availability_is_safe_without_local_files() -> None:
    availability = dataset_availability()
    assert availability["exists"].isin([True, False]).all()


def test_missing_dataset_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(EXPECTED_DATASETS, "__missing_dataset__", "__missing_dataset__.parquet")
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_parquet_dataset("__missing_dataset__")
