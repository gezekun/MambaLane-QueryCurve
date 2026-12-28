#!/usr/bin/env python
import os
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import json
import torch
import numpy as np
import queue
import random
from itertools import cycle
import argparse
import importlib
import threading
import traceback

from tqdm import tqdm
from utils import stdout_to_tqdm
from config import system_configs
from nnet.py_factory import NetworkFactory
from torch.multiprocessing import Process, Queue
from db.datasets import datasets
import models.py_utils.misc as utils

try:
    import imgaug.augmenters as iaa
except Exception:
    iaa = None

torch.backends.cudnn.enabled   = True
torch.backends.cudnn.benchmark = True


def set_global_seed(seed: int):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2 ** 32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if iaa is not None:
        try:
            iaa.seed(seed % (2 ** 31 - 1))
        except Exception:
            pass
    print(f"[seed] deterministic global seed set to {seed}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train Lane Detector")
    parser.add_argument("cfg_file", help="config file", type=str)
    parser.add_argument("--iter", dest="start_iter",
                        help="train at iteration i",
                        default=0, type=int)
    parser.add_argument("--threads", dest="threads", default=4, type=int)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--seed", dest="seed", default=None, type=int,
                        help="explicit random seed overriding config 'seed'")

    args = parser.parse_args()
    return args


def make_dirs(directories):
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)


def apply_debug_limit(db, max_samples, name):
    if max_samples is None:
        return
    max_samples = int(max_samples)
    if max_samples <= 0:
        return
    old_size = db.db_inds.size
    db._db_inds = db.db_inds[:min(old_size, max_samples)]
    print("[debug_mode] {} samples: {} -> {}".format(name, old_size, db.db_inds.size))


def prefetch_data(db, queue, sample_data, worker_seed=None):
    ind = 0
    if worker_seed is not None:
        wseed = int(worker_seed) % (2 ** 31 - 1)
        random.seed(wseed)
        np.random.seed(wseed)
        torch.manual_seed(wseed)
        if iaa is not None:
            try:
                iaa.seed(wseed)
            except Exception:
                pass
        # The dataset otherwise seeds its first shuffle from the worker PID.
        db._data_rng = np.random.RandomState(wseed)
        system_configs.data_rng.seed(wseed)
        transform = getattr(db, "transform", None)
        if hasattr(transform, "seed_"):
            transform.seed_(wseed)
        print(f"start prefetching data (worker_seed={wseed})...")
    else:
        print("start prefetching data...")
        np.random.seed(os.getpid())
    while True:
        try:
            data, ind = sample_data(db, ind)
            queue.put(data)
        except Exception as e:
            traceback.print_exc()
            raise e


def pin_memory(data_queues, pinned_data_queue, sema):
    for data_queue in cycle(data_queues):
        data = data_queue.get()

        data["xs"] = [x.pin_memory() for x in data["xs"]]
        data["ys"] = [y.pin_memory() for y in data["ys"]]

        pinned_data_queue.put(data)

        if sema.acquire(blocking=False):
            return


def init_parallel_jobs(dbs, queues, fn, base_seed=None):
    tasks = []
    for idx, db in enumerate(dbs):
        wseed = (int(base_seed) + 1009 * (idx + 1)) if base_seed is not None else None
        worker_queue = queues[idx] if base_seed is not None else queues[0]
        tasks.append(Process(target=prefetch_data, args=(db, worker_queue, fn, wseed)))
    for task in tasks:
        task.daemon = True
        task.start()
    return tasks


def train(training_dbs, validation_db, start_iter=0, freeze=False, seed=None):
    if seed is not None:
        set_global_seed(seed)

    learning_rate    = system_configs.learning_rate
    max_iteration    = system_configs.max_iter
    pretrained_model = system_configs.pretrain
    snapshot         = system_configs.snapshot
    val_iter         = system_configs.val_iter
    display          = system_configs.display
    decay_rate       = system_configs.decay_rate
    stepsize         = system_configs.stepsize
    batch_size       = system_configs.batch_size

    training_size   = len(training_dbs[0].db_inds)

    if seed is None:
        training_queues = [Queue(system_configs.prefetch_size)]
    else:
        per_worker = max(1, (system_configs.prefetch_size + len(training_dbs) - 1) // len(training_dbs))
        training_queues = [Queue(per_worker) for _ in training_dbs]
    validation_queues = [Queue(5)]

    pinned_training_queue   = queue.Queue(system_configs.prefetch_size)
    pinned_validation_queue = queue.Queue(5)

    data_file   = "sample.{}".format(training_dbs[0].data)
    sample_data = importlib.import_module(data_file).sample_data

    training_tasks   = init_parallel_jobs(training_dbs, training_queues, sample_data, base_seed=seed)
    validation_tasks = []
    if val_iter:
        val_seed = (int(seed) + 99991) if seed is not None else None
        validation_tasks = init_parallel_jobs([validation_db], validation_queues, sample_data, base_seed=val_seed)

    training_pin_semaphore   = threading.Semaphore()
    validation_pin_semaphore = threading.Semaphore()
    training_pin_semaphore.acquire()
    validation_pin_semaphore.acquire()

    training_pin_args   = (training_queues, pinned_training_queue, training_pin_semaphore)
    training_pin_thread = threading.Thread(target=pin_memory, args=training_pin_args)
    training_pin_thread.daemon = True
    training_pin_thread.start()

    validation_pin_args   = (validation_queues, pinned_validation_queue, validation_pin_semaphore)
    validation_pin_thread = threading.Thread(target=pin_memory, args=validation_pin_args)
    validation_pin_thread.daemon = True
    validation_pin_thread.start()

    if freeze:
        system_configs.full["train_scene_head_only"] = True
    if seed is not None:
        # Re-assert model-init seed right before NetworkFactory builds weights
        set_global_seed(seed)
    print("building model...")
    nnet = NetworkFactory(flag=True)

    if pretrained_model is not None:
        if not os.path.exists(pretrained_model):
            raise ValueError("pretrained model does not exist")
        print("loading from pretrained model")
        nnet.load_pretrained_params(pretrained_model)

    if start_iter:
        learning_rate /= (decay_rate ** (start_iter // stepsize))
        nnet.load_params(start_iter)
        nnet.set_lr(learning_rate)
        print("training starts from iteration {} with learning_rate {}".format(start_iter + 1, learning_rate))
    else:
        nnet.set_lr(learning_rate)

    print("training start...")
    nnet.cuda()
    nnet.train_mode()
    header = None
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))

    with stdout_to_tqdm() as save_stdout:
        for iteration in metric_logger.log_every(tqdm(range(start_iter + 1, max_iteration + 1),
                                                      file=save_stdout, ncols=67),
                                                 print_freq=10, header=header):

            training = pinned_training_queue.get(block=True)
            viz_split = 'train'
            save = True if (display and iteration % display == 0) else False
            (set_loss, loss_dict) \
                = nnet.train(iteration, save, viz_split, **training)
            (loss_dict_reduced, loss_dict_reduced_unscaled, loss_dict_reduced_scaled, loss_value) = loss_dict
            metric_logger.update(loss=loss_value, **loss_dict_reduced_scaled, **loss_dict_reduced_unscaled)
            metric_logger.update(class_error=loss_dict_reduced['class_error'])
            metric_logger.update(lr=learning_rate)

            del set_loss

            if val_iter and validation_db.db_inds.size and iteration % val_iter == 0:
                nnet.eval_mode()
                viz_split = 'val'
                save = True
                validation = pinned_validation_queue.get(block=True)
                (val_set_loss, val_loss_dict) \
                    = nnet.validate(iteration, save, viz_split, **validation)
                (loss_dict_reduced, loss_dict_reduced_unscaled, loss_dict_reduced_scaled, loss_value) = val_loss_dict
                print('[VAL LOG]\t[Saving training and evaluating images...]')
                metric_logger.update(loss=loss_value, **loss_dict_reduced_scaled, **loss_dict_reduced_unscaled)
                metric_logger.update(class_error=loss_dict_reduced['class_error'])
                metric_logger.update(lr=learning_rate)
                nnet.train_mode()

            if iteration % snapshot == 0:
                nnet.save_params(iteration)

            if iteration % stepsize == 0:
                learning_rate /= decay_rate
                nnet.set_lr(learning_rate)

            epoch_interval = max(1, training_size // max(1, batch_size))
            if iteration % epoch_interval == 0:
                metric_logger.synchronize_between_processes()
                print("Averaged stats:", metric_logger)

    training_pin_semaphore.release()
    validation_pin_semaphore.release()

    for training_task in training_tasks:
        training_task.terminate()
    for validation_task in validation_tasks:
        validation_task.terminate()


if __name__ == "__main__":
    args = parse_args()

    cfg_file = os.path.join(system_configs.config_dir, args.cfg_file + ".json")
    with open(cfg_file, "r") as f:
        configs = json.load(f)

    configs["system"]["snapshot_name"] = args.cfg_file
    if args.seed is not None:
        configs["system"]["seed"] = int(args.seed)
    seed = configs["system"].get("seed", None)
    if seed is not None:
        seed = int(seed)
        set_global_seed(seed)

    system_configs.update_config(configs["system"])
    system_configs.print_experiment_config(configs.get("db"))

    train_split = system_configs.train_split
    val_split   = system_configs.val_split

    dataset = system_configs.dataset
    print("loading all datasets {}...".format(dataset))

    threads = args.threads
    if threads <= 0:
        print("[smoke] --threads 0 requested; using one loader worker for existing prefetch pipeline")
        threads = 1
    print("using {} threads".format(threads))
    training_dbs  = [datasets[dataset](configs["db"], train_split) for _ in range(threads)]
    validation_db = datasets[dataset](configs["db"], val_split)

    if bool(system_configs.full.get("debug_mode", False)):
        train_limit = system_configs.full.get("debug_max_train_samples")
        eval_limit = system_configs.full.get("debug_max_eval_samples")
        for i, db in enumerate(training_dbs):
            apply_debug_limit(db, train_limit, "train[{}]".format(i))
        apply_debug_limit(validation_db, eval_limit, "val")

    print("len of training db: {}".format(len(training_dbs[0].db_inds)))
    print("len of testing db: {}".format(len(validation_db.db_inds)))

    print("freeze the pretrained network: {}".format(args.freeze))
    train(training_dbs, validation_db, args.start_iter, args.freeze, seed=seed)
