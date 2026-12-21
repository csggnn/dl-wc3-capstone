from hydra import compose, initialize_config_module

import dl_wc3_capstone.train_unit_classifier


def test_main_imports() -> None:
    assert callable(dl_wc3_capstone.train_unit_classifier.main)


def test_base_config_loads() -> None:
    with initialize_config_module(config_module="dl_wc3_capstone.conf", version_base=None):
        cfg = compose(config_name="base")
    assert cfg.mlflow.tracking_uri


def test_t1_unit_classifier_config_loads() -> None:
    with initialize_config_module(config_module="dl_wc3_capstone.conf", version_base=None):
        cfg = compose(config_name="t1_unit_classifier")
    assert cfg.model.num_classes == 8
    assert cfg.data.root.startswith(cfg.data.dir)
