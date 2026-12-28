#!/usr/bin/env python
import os
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import json
import torch
import argparse
import importlib
import inspect

import matplotlib
matplotlib.use("Agg")

from config import system_configs
from nnet.py_factory import NetworkFactory
from db.datasets import datasets
from db.utils.evaluator import Evaluator

torch.backends.cudnn.benchmark = True


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Lane Detector")
    parser.add_argument("cfg_file", help="config file name (without .json)", type=str)
    parser.add_argument("--testiter", dest="testiter",
                        help="checkpoint iteration under cache/nnet/<cfg_file>/",
                        default=None, type=int)
    parser.add_argument("--weights", dest="weights",
                        help="direct path to a .pkl state_dict checkpoint (overrides --testiter)",
                        default=None, type=str)
    parser.add_argument("--data-dir", dest="data_dir",
                        help="override system.data_dir from config",
                        default=None, type=str)
    parser.add_argument("--cache-dir", dest="cache_dir",
                        help="override system.cache_dir from config",
                        default=None, type=str)
    parser.add_argument("--result-dir", dest="result_dir",
                        help="override system.result_dir from config",
                        default=None, type=str)
    parser.add_argument("--conf-threshold", dest="conf_threshold",
                        help="override system.culane_conf_threshold from config",
                        default=None, type=float)
    parser.add_argument("--split", dest="split",
                        help="dataset split: training | validation | testing",
                        default="testing", type=str)
    parser.add_argument("--suffix", dest="suffix", default=None, type=str)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--debug-num", default=None, type=int,
                        help="limit evaluation to the first N images")
    parser.add_argument("--modality", dest="modality",
                        default="eval", type=str)
    parser.add_argument("--batch", dest="batch",
                        help="batch size (when --fast is set)",
                        default=1, type=int)
    parser.add_argument("--fast", action="store_true",
                        help="use DataLoader + batched inference")
    parser.add_argument("--workers", default=4, type=int,
                        help="DataLoader workers in --fast mode")
    parser.add_argument("--amp", action="store_true",
                        help="use torch.cuda.amp autocast in --fast mode")
    parser.add_argument("--debugEnc", action="store_true")
    parser.add_argument("--debugDec", action="store_true")
    return parser.parse_args()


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
    print("[debug_num] {} samples: {} -> {}".format(name, old_size, db.db_inds.size))


def test(db, split, testiter, weights=None,
         debug=False, suffix=None, modality="eval", batch=1,
         debugEnc=False, debugDec=False, fast=False, workers=4, amp=False):
    tag = os.path.splitext(os.path.basename(weights))[0] if weights else str(testiter)
    result_dir = os.path.join(system_configs.result_dir, tag, split)
    if suffix is not None:
        result_dir = os.path.join(result_dir, suffix)
    make_dirs([result_dir])

    print("building neural network...")
    nnet = NetworkFactory()

    if weights is not None:
        nnet.load_weights(weights, strict=True)
    else:
        test_iter = system_configs.max_iter if testiter is None else testiter
        print("loading parameters at iteration: {}".format(test_iter))
        nnet.load_params(test_iter)

    nnet.cuda()
    nnet.eval_mode()

    evaluator = Evaluator(db, result_dir)
    repeat_factor = int(batch)

    if modality == "eval":
        print("evaluating...")
        test_file = f"test.{db.data}"
        testing = importlib.import_module(test_file).testing
        call_kwargs = {
            "debug": debug,
            "evaluator": evaluator,
            "repeat": repeat_factor,
            "debugEnc": debugEnc,
            "debugDec": debugDec,
            "fast": fast,
            "workers": workers,
            "amp": amp,
        }
        sig = inspect.signature(testing)
        call_kwargs = {k: v for k, v in call_kwargs.items() if k in sig.parameters}
        testing(db, nnet, result_dir, **call_kwargs)
    else:
        raise ValueError("--modality must be 'eval', got: {}".format(modality))


if __name__ == "__main__":
    args = parse_args()

    if args.suffix is None:
        cfg_file = os.path.join(system_configs.config_dir, args.cfg_file + ".json")
    else:
        cfg_file = os.path.join(system_configs.config_dir, args.cfg_file + "-{}.json".format(args.suffix))
    print("cfg_file: {}".format(cfg_file))

    with open(cfg_file, "r") as f:
        configs = json.load(f)

    configs["system"]["snapshot_name"] = args.cfg_file
    if args.data_dir is not None:
        configs["system"]["data_dir"] = args.data_dir
    if args.cache_dir is not None:
        configs["system"]["cache_dir"] = args.cache_dir
    if args.result_dir is not None:
        configs["system"]["result_dir"] = args.result_dir
    if args.conf_threshold is not None:
        configs["system"]["culane_conf_threshold"] = args.conf_threshold
    system_configs.update_config(configs["system"])
    system_configs.print_experiment_config(configs.get("db"))

    split = {
        "training": system_configs.train_split,
        "validation": system_configs.val_split,
        "testing": system_configs.test_split,
    }[args.split]

    dataset = system_configs.dataset
    print("loading dataset {} (split: {})...".format(dataset, split))
    testing_db = datasets[dataset](configs["db"], split)

    if args.debug_num is not None:
        apply_debug_limit(testing_db, args.debug_num, args.split)

    test(
        testing_db,
        args.split,
        args.testiter,
        weights=args.weights,
        debug=args.debug,
        suffix=args.suffix,
        modality=args.modality,
        batch=args.batch,
        debugEnc=args.debugEnc,
        debugDec=args.debugDec,
        fast=args.fast,
        workers=args.workers,
        amp=args.amp,
    )
