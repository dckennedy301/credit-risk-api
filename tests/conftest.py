import pytest

from credit_risk import train as train_module
from credit_risk.data import make_synthetic


@pytest.fixture(scope="session")
def applicants():
    return make_synthetic(n=3000)


@pytest.fixture(scope="session")
def trained(applicants, tmp_path_factory):
    # Log test runs to a throwaway database, not the real experiment history.
    train_module.MLFLOW_TRACKING_URI = f"sqlite:///{tmp_path_factory.mktemp('mlflow')}/test.db"
    return train_module.train(applicants, source="synthetic-test")


@pytest.fixture(scope="session")
def model(trained):
    return trained[0]


@pytest.fixture(scope="session")
def report(trained):
    return trained[1]


@pytest.fixture(scope="session")
def model_dir(trained, tmp_path_factory):
    path = tmp_path_factory.mktemp("model")
    train_module.save_all(*trained, path)
    return path


@pytest.fixture(scope="session")
def challenger_dir(applicants, model_dir):
    """An unconstrained challenger saved where compare.py looks for it."""
    path = model_dir / "challenger"
    train_module.save_all(*train_module.train(applicants, "synthetic-test", monotone=False), path)
    return path
