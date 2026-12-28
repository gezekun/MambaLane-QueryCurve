import os
import tempfile
import torch
import importlib
import torch.nn as nn
from collections import OrderedDict

try:
    from thop import profile, clever_format
except Exception:  # pragma: no cover
    profile, clever_format = None, None
from config import system_configs
from models.py_utils.data_parallel import DataParallel


class Network(nn.Module):
    def __init__(self, model, loss):
        super(Network, self).__init__()
        self.model = model
        self.loss  = loss

    def forward(self, iteration, save, viz_split, xs, ys, **kwargs):
        preds, weights = self.model(*xs, **kwargs)
        loss = self.loss(iteration, save, viz_split, preds, ys, **kwargs)
        return loss


class DummyModule(nn.Module):
    def __init__(self, model):
        super(DummyModule, self).__init__()
        self.module = model

    def forward(self, *xs, **kwargs):
        return self.module(*xs, **kwargs)


class NetworkFactory(object):
    @staticmethod
    def _cleanup_thop_hooks(model: nn.Module):
        for m in model.modules():
            for hook_dict_name in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks"):
                hook_dict = getattr(m, hook_dict_name, None)
                if isinstance(hook_dict, (dict, OrderedDict)) and len(hook_dict) > 0:
                    remove_ids = [
                        hid for hid, fn in list(hook_dict.items())
                        if getattr(fn, "__module__", "").startswith("thop")
                    ]
                    for hid in remove_ids:
                        hook_dict.pop(hid, None)
            for attr in ("total_ops", "total_params"):
                if hasattr(m, attr):
                    try:
                        delattr(m, attr)
                    except Exception:
                        pass
                if hasattr(m, "_buffers") and attr in getattr(m, "_buffers", {}):
                    try:
                        m._buffers.pop(attr, None)
                    except Exception:
                        pass

    def __init__(self, flag=False):
        super(NetworkFactory, self).__init__()

        cfg_seed = system_configs.full.get("seed", None)
        if cfg_seed is not None:
            seed_val = int(cfg_seed)
            torch.manual_seed(seed_val)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_val)
        else:
            torch.manual_seed(317)

        module_name = system_configs.model_name if system_configs.model_name is not None else system_configs.snapshot_name
        module_file = "models.{}".format(module_name)
        nnet_module = importlib.import_module(module_file)

        self.model   = DummyModule(nnet_module.model(flag=flag))
        if bool(system_configs.full.get("train_scene_head_only", False)):
            trainable = []
            for name, parameter in self.model.named_parameters():
                parameter.requires_grad = "scene_exist_head" in name
                if parameter.requires_grad:
                    trainable.append(name)
            if not trainable:
                raise RuntimeError(
                    "train_scene_head_only=True, but no scene_exist_head parameters were found"
                )
            print("[freeze] training scene head only:")
            for name in trainable:
                print("  - {}".format(name))
        self.loss    = nnet_module.loss()
        self.network = Network(self.model, self.loss)
        self.network = DataParallel(self.network, chunk_sizes=system_configs.chunk_sizes)
        self.flag    = flag

        total_params = sum(p.numel() for p in self.model.parameters())
        print("Total parameters: {}".format(total_params))

        if profile is not None and os.environ.get("LSTR_COUNT_MACS", "0") == "1":
            try:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                input_test = torch.randn(1, 3, 360, 640, device=device)
                input_mask = torch.randn(1, 3, 360, 640, device=device)
                macs, params = profile(self.model, inputs=(input_test, input_mask), verbose=False)
                macs, _ = clever_format([macs, params], "%.3f")
                print('MACs: {}'.format(macs))
            except Exception as e:
                print(f"[WARN] Skip THOP MACs profiling due to: {e}")
            finally:
                self._cleanup_thop_hooks(self.model)

        if system_configs.opt_algo == "adam":
            self.optimizer = torch.optim.Adam(
                filter(lambda p: p.requires_grad, self.model.parameters())
            )
        elif system_configs.opt_algo == "sgd":
            self.optimizer = torch.optim.SGD(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=system_configs.learning_rate,
                momentum=0.9, weight_decay=0.0001
            )
        elif system_configs.opt_algo == 'adamW':
            self.optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=system_configs.learning_rate,
                weight_decay=1e-4
            )
        else:
            raise ValueError("unknown optimizer")

    def cuda(self):
        self.model.cuda()

    def train_mode(self):
        if bool(system_configs.full.get("train_scene_head_only", False)):
            self.network.eval()
            scene_head = getattr(self.model.module, "scene_exist_head", None)
            if scene_head is not None:
                scene_head.train()
            self.loss.train()
        else:
            self.network.train()

    def eval_mode(self):
        self.network.eval()

    def train(self, iteration, save, viz_split, xs, ys, **kwargs):
        xs = [x.cuda(non_blocking=True) for x in xs]
        ys = [y.cuda(non_blocking=True) for y in ys]

        self.optimizer.zero_grad()
        loss_kp = self.network(iteration, save, viz_split, xs, ys)

        loss      = loss_kp[0]
        loss_dict = loss_kp[1:]
        loss      = loss.mean()

        loss.backward()
        self.optimizer.step()

        return loss, loss_dict

    def validate(self, iteration, save, viz_split, xs, ys, **kwargs):
        with torch.no_grad():
            xs = [x.cuda(non_blocking=True) for x in xs]
            ys = [y.cuda(non_blocking=True) for y in ys]
            loss_kp = self.network(iteration, save, viz_split, xs, ys)
            loss      = loss_kp[0]
            loss_dict = loss_kp[1:]
            loss      = loss.mean()
            return loss, loss_dict

    def test(self, xs, **kwargs):
        with torch.no_grad():
            return self.model(*xs, **kwargs)

    def set_lr(self, lr):
        print("setting learning rate to: {}".format(lr))
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    @staticmethod
    def _compatible_state_dict(model, params):
        model_dict = model.state_dict()
        compatible = {}
        skipped = []
        for key, value in params.items():
            if key in model_dict and tuple(model_dict[key].shape) == tuple(value.shape):
                compatible[key] = value
            else:
                skipped.append(key)
        return compatible, skipped

    def load_pretrained_params(self, pretrained_model):
        print("loading from {}".format(pretrained_model))
        params = torch.load(pretrained_model, map_location="cpu")
        compatible, skipped = self._compatible_state_dict(self.model, params)
        missing, unexpected = self.model.load_state_dict(compatible, strict=False)
        print(
            "[checkpoint] loaded={} missing={} skipped={} unexpected={}".format(
                len(compatible), len(missing), len(skipped), len(unexpected)
            )
        )
        if skipped:
            print("[checkpoint] first skipped keys: {}".format(skipped[:10]))
        allowed_missing = [k for k in missing if "scene_exist_head" in k]
        other_missing = [k for k in missing if k not in allowed_missing]
        if other_missing:
            print("[checkpoint][WARN] non-scene missing keys: {}".format(other_missing[:20]))

    def load_weights(self, weights_path, strict=True):
        print("loading weights from {}".format(weights_path))
        params = torch.load(weights_path, map_location="cpu")
        self.model.load_state_dict(params, strict=strict)

    def load_params(self, iteration, is_bbox_only=False):
        cache_file = system_configs.snapshot_file.format(iteration)
        params = torch.load(cache_file, map_location="cpu")
        compatible, skipped = self._compatible_state_dict(self.model, params)
        missing, unexpected = self.model.load_state_dict(compatible, strict=False)
        print(
            "[checkpoint] {} loaded={} missing={} skipped={} unexpected={}".format(
                cache_file, len(compatible), len(missing), len(skipped), len(unexpected)
            )
        )
        if skipped:
            print("[checkpoint] first skipped keys: {}".format(skipped[:10]))

    def save_params(self, iteration):
        cache_file = system_configs.snapshot_file.format(iteration)
        cache_dir = os.path.dirname(cache_file)
        os.makedirs(cache_dir, exist_ok=True)
        print("saving model to {}".format(cache_file))
        snapshot = tempfile.NamedTemporaryFile(dir=cache_dir, prefix=".snapshot_", delete=False)
        temp_path = snapshot.name
        try:
            with snapshot:
                torch.save(self.model.state_dict(), snapshot)
            os.replace(temp_path, cache_file)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
