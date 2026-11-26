import pytest

from epibench import italy


@pytest.fixture(scope="session")
def italy_data():
    """The pinned Italian data; tests using it are skipped until it is downloaded."""
    if not italy.PATH.exists():
        pytest.skip("Italian data not downloaded - run `python -m epibench.italy`")
    italy.download()          # verifies the checksum of the cached file
    return italy.load()
