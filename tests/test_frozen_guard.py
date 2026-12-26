import pytest

from lcr import config


def test_test_data_stays_closed_until_the_method_is_frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    config.require_frozen("B_cal", "validation", "train", "cocodev0", "cocofit2", "A_B_look4", "A_cocodev1_lcr4", "A_validation_look4", "cocodev0-git", "A_cocofit1-n2_lcr4")
    for name in ("test", "coco0", "A_test_lcr4", "A_coco4_lcr4", "test-git", "A_test-git_lcr4", "coco2-git"):
        with pytest.raises(SystemExit):
            config.require_frozen("validation", name)
    (tmp_path / "retell_frozen.json").write_text("{}")
    config.require_frozen("test", "A_coco4_lcr4")
