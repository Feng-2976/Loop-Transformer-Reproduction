import loop_transformer


def test_package_version_is_declared() -> None:
    assert loop_transformer.__version__ == "0.1.0"
