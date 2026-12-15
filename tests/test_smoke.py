import dl_wc3_capstone


def test_package_imports() -> None:
    assert callable(dl_wc3_capstone.main)
