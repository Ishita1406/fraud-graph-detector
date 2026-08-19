import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph import config


def test_python_version_at_least_310() -> None:
    assert sys.version_info >= (3, 10)


def test_required_packages_importable() -> None:
    import dotenv  # noqa: F401
    import kagglehub  # noqa: F401


def test_project_paths_exist() -> None:
    assert config.PROJECT_ROOT.exists()
    assert config.DATA_DIR.exists()
    assert config.RAW_DATA_DIR.exists()
    assert config.PROCESSED_DATA_DIR.exists()


def test_kagglehub_cache_is_absolute_and_outside_home_cache() -> None:
    cache_path = Path(config.KAGGLEHUB_CACHE)
    assert cache_path.is_absolute()
    assert str(cache_path).startswith(str(config.PROJECT_ROOT))
