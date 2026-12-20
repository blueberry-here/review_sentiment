import pytest

from sentiment.toy import build_toy_model


@pytest.fixture(scope="session")
def toy_model_dir(tmp_path_factory):
    """Крошечная модель в формате боевого артефакта — внешняя инфраструктура не нужна."""
    return build_toy_model(tmp_path_factory.mktemp("models"), version="toy-test")
