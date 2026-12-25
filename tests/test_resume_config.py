import tempfile
import unittest
from pathlib import Path

from omegaconf import OmegaConf

from src.utils.resume import validate_resume_config


BASE_CONFIG = {
    "seed": 42,
    "dataset": {
        "name": "brats",
        "root_dir": "/content/Task01_BrainTumour",
        "split_file": "/content/brats_seed42.json",
    },
    "model": {
        "name": "unet3d",
        "in_channels": 4,
        "out_channels": 4,
        "channels": [16, 32, 64, 128],
    },
    "training": {
        "epochs": 5,
        "learning_rate": 0.0001,
        "weight_decay": 0.00001,
        "patch_size": [96, 96, 96],
    },
    "validation": {
        "roi_size": [96, 96, 96],
        "overlap": 0.25,
    },
    "experiment": {
        "output_dir": "results/brats_unet3d_5epoch_pilot",
    },
}


class ResumeConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.saved_path = Path(self.temp_dir.name) / "config.yaml"
        OmegaConf.save(OmegaConf.create(BASE_CONFIG), self.saved_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_identical_configuration_is_accepted(self):
        current = OmegaConf.create(BASE_CONFIG)
        self.assertTrue(validate_resume_config(current, self.saved_path, 2))

    def test_increasing_epoch_limit_is_accepted(self):
        current_data = dict(BASE_CONFIG)
        current_data["training"] = dict(BASE_CONFIG["training"])
        current_data["training"]["epochs"] = 50
        current = OmegaConf.create(current_data)
        self.assertTrue(validate_resume_config(current, self.saved_path, 5))

    def test_learning_rate_change_is_rejected(self):
        current_data = dict(BASE_CONFIG)
        current_data["training"] = dict(BASE_CONFIG["training"])
        current_data["training"]["learning_rate"] = 0.0002
        current = OmegaConf.create(current_data)
        with self.assertRaisesRegex(ValueError, "training"):
            validate_resume_config(current, self.saved_path, 2)

    def test_split_change_is_rejected(self):
        current_data = dict(BASE_CONFIG)
        current_data["dataset"] = dict(BASE_CONFIG["dataset"])
        current_data["dataset"]["split_file"] = "/content/other_split.json"
        current = OmegaConf.create(current_data)
        with self.assertRaisesRegex(ValueError, "dataset"):
            validate_resume_config(current, self.saved_path, 2)

    def test_lower_epoch_limit_is_rejected(self):
        current_data = dict(BASE_CONFIG)
        current_data["training"] = dict(BASE_CONFIG["training"])
        current_data["training"]["epochs"] = 3
        current = OmegaConf.create(current_data)
        with self.assertRaisesRegex(ValueError, "lower epoch limit"):
            validate_resume_config(current, self.saved_path, 2)

    def test_epoch_limit_below_completed_epoch_is_rejected(self):
        current = OmegaConf.create(BASE_CONFIG)
        with self.assertRaisesRegex(ValueError, "completed epoch"):
            validate_resume_config(current, self.saved_path, 6)


if __name__ == "__main__":
    unittest.main()
