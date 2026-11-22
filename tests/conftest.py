import os

# Must be set before transformers is imported: tests never touch the network.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from pathlib import Path

import pytest

from tunlearn.conditions import PlainCondition
from tunlearn.data import load_dataset
from tunlearn.models import SPECS, load_model

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", help="run tests that load a real model")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="needs --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def tiny_spec():
    return SPECS["tiny"]


@pytest.fixture(scope="session")
def _tiny_pair(tiny_spec):
    """Random 4-layer Llama (hidden 64) with the real Llama tokenizer from the local cache, on CPU."""
    return load_model(tiny_spec, device="cpu")


@pytest.fixture(scope="session")
def tiny_model(_tiny_pair):
    """Shared, read-only. Tests that attach adapters or train must use fresh_tiny_model."""
    return _tiny_pair[0]


@pytest.fixture(scope="session")
def tiny_tokenizer(_tiny_pair):
    return _tiny_pair[1]


@pytest.fixture
def fresh_tiny_model(tiny_spec):
    """A private copy of the tiny model (same weights as tiny_model) that a test may modify."""
    return load_model(tiny_spec, device="cpu")[0]


@pytest.fixture
def tiny_condition(tiny_model, tiny_tokenizer, tiny_spec):
    return PlainCondition(tiny_model, tiny_tokenizer, tiny_spec, name="tiny")


@pytest.fixture(scope="session")
def dataset():
    return load_dataset(DATA_DIR / "finance_facts.yaml", DATA_DIR / "retain_facts.yaml")
