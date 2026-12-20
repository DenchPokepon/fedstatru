"""Keep temporary diagnostics inside pytest's managed test tree."""

import tempfile

import pytest


@pytest.fixture(autouse=True, scope="session")
def isolate_temporary_files(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tempfile, "tempdir", str(tmp_path_factory.mktemp("diagnostics")))
        yield
