"""Random seed settings."""

from __future__ import annotations

import numpy as np

from oncoomics.core.config import project_config, tissue_config

DEFAULT_SEED: int = int(project_config()["random_seed"])

# Seed used for StratifiedGroupKFold and all tissue models.
TISSUE_RANDOM_STATE: int = int(tissue_config()["random_state"])


def seed_numpy_and_torch(seed: int) -> None:
    """Seed NumPy's global generator and PyTorch.

    Same calls as the original ``set_seed`` in the multimodal script:
    ``np.random.seed`` then ``torch.manual_seed``.
    """
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
