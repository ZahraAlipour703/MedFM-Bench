from copy import deepcopy
from pathlib import Path

from omegaconf import OmegaConf


def _to_plain_mapping(config):
    if OmegaConf.is_config(config):
        value = OmegaConf.to_container(config, resolve=True)
    elif isinstance(config, dict):
        value = deepcopy(config)
    else:
        raise TypeError("Configuration must be an OmegaConf config or a mapping.")

    if not isinstance(value, dict):
        raise TypeError("The top-level configuration must be a mapping.")
    return value


def validate_resume_config(current_config, saved_config_path, completed_epoch):
    """Reject unsafe checkpoint resumes while allowing an epoch-limit extension.

    All settings must match the original run. The only permitted change is
    increasing training.epochs, which allows a short pilot to be extended
    without silently changing the data, model, optimizer, or evaluation setup.
    """
    saved_config_path = Path(saved_config_path)
    if not saved_config_path.is_file():
        raise FileNotFoundError(
            f"Original run configuration is missing: {saved_config_path}"
        )

    saved_config = OmegaConf.load(saved_config_path)
    current = _to_plain_mapping(current_config)
    saved = _to_plain_mapping(saved_config)

    current_training = current.get("training")
    saved_training = saved.get("training")
    if not isinstance(current_training, dict) or not isinstance(saved_training, dict):
        raise ValueError("Both configurations must contain a training mapping.")

    if "epochs" not in current_training or "epochs" not in saved_training:
        raise ValueError("Both configurations must define training.epochs.")

    requested_epochs = int(current_training["epochs"])
    original_epochs = int(saved_training["epochs"])
    completed_epoch = int(completed_epoch)

    if requested_epochs < original_epochs:
        raise ValueError(
            "Refusing to resume with a lower epoch limit: "
            f"the original run was configured for {original_epochs} epochs, "
            f"but the current configuration requests {requested_epochs}. "
            "Keep the same limit or increase it."
        )

    if requested_epochs < completed_epoch:
        raise ValueError(
            f"Current training.epochs ({requested_epochs}) is below the "
            f"checkpoint's completed epoch ({completed_epoch})."
        )

    # Ignore the one deliberately extensible field while comparing all
    # remaining settings, including split, model, optimizer, and validation.
    current["training"] = dict(current_training)
    saved["training"] = dict(saved_training)
    current["training"].pop("epochs")
    saved["training"].pop("epochs")

    changed_sections = sorted(
        key
        for key in set(current) | set(saved)
        if current.get(key) != saved.get(key)
    )
    if changed_sections:
        raise ValueError(
            "Refusing to resume because the current configuration differs "
            "from the configuration saved with this checkpoint. Changed "
            f"top-level sections: {', '.join(changed_sections)}. "
            "Only increasing training.epochs is permitted."
        )

    return True
