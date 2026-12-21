from hydra import compose, initialize_config_module

import dl_wc3_capstone.train_unit_classifier


def test_main_imports() -> None:
    assert callable(dl_wc3_capstone.train_unit_classifier.main)


def test_config_loads() -> None:
    with initialize_config_module(config_module="dl_wc3_capstone.conf", version_base=None):
        cfg = compose(config_name="config")
    assert cfg.model.num_classes == 8
