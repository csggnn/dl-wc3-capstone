from hydra import compose, initialize_config_module

import dl_wc3_capstone.unit_classifier.training


def test_main_imports() -> None:
    assert callable(dl_wc3_capstone.unit_classifier.training.main)


def test_base_config_loads() -> None:
    with initialize_config_module(config_module="dl_wc3_capstone.conf", version_base=None):
        cfg = compose(config_name="base")
    assert cfg.mlflow.tracking_uri
