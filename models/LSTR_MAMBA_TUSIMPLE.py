from config import system_configs

from .py_utils.kp_mamba import kp_mamba
from .py_utils import AELoss


class model(kp_mamba):
    """LSTR with a Mamba encoder.

    This module keeps the same output format as the original LSTR model so the
    repo's training/testing/evaluation code can be reused without changes.
    """

    def __init__(self, flag: bool = False):
        super().__init__(flag=flag)


class loss(AELoss):
    def __init__(self):
        super(loss, self).__init__(
            debug_path=system_configs.result_dir,
            aux_loss=system_configs.aux_loss,
            num_classes=system_configs.lane_categories,
            dec_layers=system_configs.dec_layers,
        )
