import sys

import numpy as np

# from lib.datasets.lane_dataset import LaneDataset

EXPS_DIR = 'experiments'


class Evaluator(object):
    def __init__(self, dataset, exp_dir, poly_degree=3):
        self.dataset = dataset
        # self.predictions = np.zeros((len(dataset.annotations), dataset.max_lanes, 4 + poly_degree))
        self.predictions = None
        self.runtimes = np.zeros(len(dataset))
        self.loss = np.zeros(len(dataset))
        self.exp_dir = exp_dir
        self.new_preds = False

    def add_prediction(self, idx, pred, runtime):
        """Backward-compatible single-sample API.

        Args:
            idx (int): dataset index
            pred (np.ndarray): shape [1, Q, D] (legacy) or [Q, D]
            runtime (float): seconds per image
        """
        # normalize to batched shape
        if pred.ndim == 2:
            pred = pred[None, ...]
        self.add_predictions([idx], pred, runtime)

    def add_predictions(self, idxs, preds, runtimes):
        """Add a batch of predictions.

        Args:
            idxs (Sequence[int]): dataset indices, length B
            preds (np.ndarray): shape [B, Q, D]
            runtimes (float | Sequence[float] | np.ndarray): seconds per image
        """
        if self.predictions is None:
            self.predictions = np.zeros(
                (len(self.dataset._annotations), preds.shape[1], preds.shape[2]),
                dtype=preds.dtype,
            )

        # broadcast runtimes to list
        if isinstance(runtimes, (int, float, np.floating)):
            rt_list = [float(runtimes)] * len(idxs)
        else:
            rt_list = [float(x) for x in np.asarray(runtimes).reshape(-1).tolist()]

        for i, idx in enumerate(idxs):
            ii = int(idx)
            self.predictions[ii, :preds.shape[1], :] = preds[i]
            self.runtimes[ii] = rt_list[i] if i < len(rt_list) else rt_list[-1]
        self.new_preds = True

    def eval(self, **kwargs):
        return self.dataset.eval(self.exp_dir, self.predictions, self.runtimes, **kwargs)


# if __name__ == "__main__":
#     evaluator = Evaluator(LaneDataset(split='test'), exp_dir=sys.argv[1])
#     evaluator.tusimple_eval()
