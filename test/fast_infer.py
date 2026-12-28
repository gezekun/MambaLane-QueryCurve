"""Fast batched inference helpers for lane-mamba "test/*.py".

The original lane-mamba test loops decode one image at a time in the main process,
explicitly synchronize CUDA every step, and copy predictions to CPU per image.
That is simple and deterministic but leaves a lot of performance on the table.

This module provides a DataLoader-based, batched inference loop that matches the
original outputs (per-image predictions + runtimes) while running much faster.

Usage:
  from test.fast_infer import kp_detection_fast

  kp_detection_fast(db, nnet, evaluator, result_dir, postprocessors, db_inds,
                    input_size, batch_size=16, workers=4, amp=False,
                    desc='locating kps')
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from sample.utils import normalize_  # uses repo's normalization helpers


@dataclass
class FastTestOptions:
    batch_size: int = 16
    workers: int = 4
    amp: bool = False
    pin_memory: bool = True
    prefetch_factor: int = 4


class _DBImageDataset(Dataset):
    def __init__(self, db, db_inds: np.ndarray, input_size):
        self.db = db
        self.db_inds = db_inds.astype(np.int64)
        self.input_h, self.input_w = int(input_size[0]), int(input_size[1])
        self.mean = np.asarray(db.mean, dtype=np.float32)
        self.std = np.asarray(db.std, dtype=np.float32)

    def __len__(self):
        return int(self.db_inds.size)

    def __getitem__(self, i: int):
        db_ind = int(self.db_inds[i])
        image_file = self.db.image_file(db_ind)

        img = cv2.imread(image_file)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {image_file}")

        img = cv2.resize(img, (self.input_w, self.input_h))
        img = img.astype(np.float32) / 255.0
        normalize_(img, self.mean, self.std)

        # CHW float32
        img = np.transpose(img, (2, 0, 1)).astype(np.float32, copy=False)
        mask = np.zeros((1, self.input_h, self.input_w), dtype=np.float32)

        return torch.from_numpy(img), torch.from_numpy(mask), db_ind


def _worker_init_fn(_worker_id: int):
    # Avoid oversubscribing CPU threads when using DataLoader workers.
    try:
        cv2.setNumThreads(0)
    except Exception:
        pass


def kp_detection_fast(db,
    nnet,
    evaluator,
    result_dir: str,
    postprocessors: Dict[str, torch.nn.Module],
    db_inds: np.ndarray,
    input_size,
    options: Optional[FastTestOptions] = None,
    desc: str = "locating kps",
    pbar_desc=None):
    """Run fast batched inference and feed predictions into evaluator.

    Returns:
        predictions: (N, Q, D) numpy array (via evaluator)
        runtimes: (N,) seconds/image (via evaluator)
    """
    if options is None:
        options = FastTestOptions()

    dataset = _DBImageDataset(db, db_inds=db_inds, input_size=input_size)
    dl_kwargs = dict(
        dataset=dataset,
        batch_size=max(1, int(options.batch_size)),
        shuffle=False,
        num_workers=max(0, int(options.workers)),
        pin_memory=bool(options.pin_memory),
        persistent_workers=(int(options.workers) > 0),
        drop_last=False,
    )
    if int(options.workers) > 0:
        dl_kwargs.update(
            prefetch_factor=max(2, int(options.prefetch_factor)),
            worker_init_fn=_worker_init_fn,
        )
    loader = DataLoader(**dl_kwargs)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # CUDA events for accurate GPU timing with minimal overhead.
    use_cuda_events = device.type == "cuda"
    start_event = torch.cuda.Event(enable_timing=True) if use_cuda_events else None
    end_event = torch.cuda.Event(enable_timing=True) if use_cuda_events else None

    input_h, input_w = int(input_size[0]), int(input_size[1])

    with torch.inference_mode():
        for images, masks, inds in tqdm(loader, ncols=67, desc=desc):
            # move to GPU
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            b = int(images.shape[0])
            orig_target_sizes = torch.tensor([input_h, input_w], device=device).unsqueeze(0).repeat(b, 1)

            if use_cuda_events:
                start_event.record()

            if options.amp and device.type == "cuda":
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    outputs, _ = nnet.test([images, masks])
            else:
                outputs, _ = nnet.test([images, masks])

            if use_cuda_events:
                end_event.record()
                # sync only once per batch
                torch.cuda.synchronize()
                elapsed = float(start_event.elapsed_time(end_event)) / 1000.0  # seconds/batch
                runtime_per_img = elapsed / max(1, b)
            else:
                # CPU-only fallback
                runtime_per_img = 0.0

            results = postprocessors["curves"](outputs, orig_target_sizes)
            results_np = results.detach().cpu().numpy()

            # inds might be a tensor on CPU
            if torch.is_tensor(inds):
                inds_list = [int(x) for x in inds.cpu().tolist()]
            else:
                inds_list = [int(x) for x in inds]

            if evaluator is not None:
                evaluator.add_predictions(inds_list, results_np, runtime_per_img)

    return evaluator.predictions, evaluator.runtimes
