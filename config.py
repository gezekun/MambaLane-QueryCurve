import os
import numpy as np

class Config:
    def __init__(self):
        self._configs = {}
        self._configs["dataset"] = None
        self._configs["sampling_function"] = "kp_detection"

        # Training Config
        self._configs["display"]           = 5
        self._configs["snapshot"]          = 50000
        self._configs["stepsize"]          = 450000
        self._configs["learning_rate"]     = 0.00025
        self._configs["decay_rate"]        = 10
        self._configs["max_iter"]          = 500000
        self._configs["val_iter"]          = 100
        self._configs["batch_size"]        = 1
        self._configs["snapshot_name"]     = None
        self._configs["prefetch_size"]     = 100
        self._configs["weight_decay"]      = False
        self._configs["weight_decay_rate"] = 1e-5
        self._configs["weight_decay_type"] = "l2"
        self._configs["pretrain"]          = None
        self._configs["opt_algo"]          = "adam"
        self._configs["chunk_sizes"]       = None
        self._configs["use_crop"]          = False

        # Directories
        self._configs["data_dir"]   = "./data"
        self._configs["cache_dir"] = "./cache"

        self._configs["config_dir"] = "./config"
        self._configs["result_dir"] = "./results"

        # Split
        self._configs["train_split"] = "trainval"
        self._configs["val_split"]   = "minival"
        self._configs["test_split"]  = "testdev"


        # Rng
        self._configs["data_rng"] = np.random.RandomState(123)
        self._configs["nnet_rng"] = np.random.RandomState(317)

        # MSDETR Model Setting
        self._configs["res_layers"] = [2, 2, 2, 2]
        self._configs["res_dims"] = [64, 128, 256, 512]
        self._configs["res_strides"] = [1, 2, 2, 2]
        self._configs["attn_dim"] = 64
        self._configs["dim_feedforward"] = 4 * 64

        self._configs["drop_out"] = 0.1
        self._configs["num_heads"] = 8
        self._configs["enc_layers"] = 6
        self._configs["dec_layers"] = 6
        self._configs["lsp_dim"] = 8
        self._configs["mlp_layers"] = 3

        self._configs["aux_loss"] = True
        self._configs["pos_type"] = 'sine'
        self._configs["pre_norm"] = False
        self._configs["return_intermediate"] = True

        self._configs["block"] = "BasicBlock"
        self._configs["lane_categories"] = 2

        self._configs["num_queries"] = 100

        # LaneDetection Setting
        self._configs["max_lanes"] = None

        # ==========================
        # Optional: Mamba integration
        # ==========================
        # These keys are only used by the additional `models/LSTR_MAMBA.py`.
        # They are kept here so that `system_configs.update_config()` can load
        # them from json files without changing the training / testing scripts.
        # Backbone for LSTR_MAMBA (final feature map is used and projected to attn_dim)
        # Supported (see models/py_utils/backbone.py):
        #   resnet18/34/50/101, resnext50_32x4d/resnext101_32x8d, wide_resnet50_2/wide_resnet101_2,
        #   seresnet18/34/50/101 (SE-ResNet, random init by default),
        #   densenet121/169/201/161,
        #   inception_v3,
        #   mobilenet_v2, mobilenet_v3_small/large,
        #   convnext_tiny/small (requires torchvision>=0.13)
        #   optional: efficientnet_b0/b1/b2/b3, regnet_y_400mf/y_800mf/y_1_6gf/y_3_2gf (requires torchvision>=0.13)
        self._configs["backbone"] = "resnet18"
        self._configs["pretrained_backbone"] = True
        self._configs["mamba_layers"] = 2
        self._configs["mamba_d_state"] = 16
        self._configs["mamba_d_conv"] = 4
        self._configs["mamba_expand"] = 2
        self._configs["mamba_dropout"] = 0.1


        # Optional: experiment / ablation controls
        self._configs["model_name"] = None
        self._configs["encoder_variant"] = "mamba"            # mamba | attention | nonselective_ssm | identity
        self._configs["encoder_token_mode"] = "flat"          # flat | strip
        self._configs["encoder_strip_size"] = 1
        self._configs["encoder_bidir"] = False
        self._configs["tokenization"] = "grid"                # legacy alias: grid | row_strip
        self._configs["strip_pool"] = "mean"                 # mean | max
        self._configs["strip_bidir"] = False                 # legacy alias for encoder_bidir
        self._configs["use_channel_recalibration"] = False
        self._configs["channel_recalibration"] = "none"      # legacy alias: none | se
        self._configs["channel_reduction"] = 16
        self._configs["shared_curve_mode"] = "per_query"     # mean | direct | per_query
        self._configs["curve_head_mode"] = "shared_mean"     # legacy alias: shared_mean | independent | direct
        self._configs["dec_mamba"] = "none"                  # none | self | ffn | self_ffn
        self._configs["dec_mamba_d_state"] = 16
        self._configs["dec_mamba_d_conv"] = 4
        self._configs["dec_mamba_expand"] = 2
        self._configs["dec_mamba_self_tokenwise"] = False
        self._configs["dec_mamba_ffn_tokenwise"] = True
        self._configs["visibility_aware_curve_loss"] = False
        self._configs["visibility_mask_source"] = "target_bounds"
        self._configs["profile_warmup"] = 100
        self._configs["profile_iters"] = 1000

        # CULane revision experiments: confidence calibration and no-lane scenes
        self._configs["culane_conf_threshold"] = 0.95
        self._configs["culane_max_lanes"] = 4
        self._configs["include_no_lane_train"] = False
        self._configs["enable_scene_exist_head"] = False
        self._configs["scene_loss_weight"] = 0.0
        self._configs["scene_negative_weight"] = 1.0
        self._configs["scene_calibration_mode"] = "none"  # none | soft
        self._configs["scene_calibration_alpha"] = 1.0
        self._configs["train_scene_head_only"] = False

    @property
    def max_lanes(self):
        return self._configs["max_lanes"]

    @property
    def num_queries(self):
        return self._configs["num_queries"]

    @property
    def lane_categories(self):
        return self._configs["lane_categories"]

    @property
    def block(self):
        return self._configs["block"]

    @property
    def return_intermediate(self):
        return self._configs["return_intermediate"]

    @property
    def pre_norm(self):
        return self._configs["pre_norm"]

    @property
    def pos_type(self):
        return self._configs["pos_type"]

    @property
    def aux_loss(self):
        return self._configs["aux_loss"]

    @property
    def mlp_layers(self):
        return self._configs["mlp_layers"]

    @property
    def lsp_dim(self):
        return self._configs["lsp_dim"]

    @property
    def dec_layers(self):
        return self._configs["dec_layers"]

    @property
    def enc_layers(self):
        return self._configs["enc_layers"]

    @property
    def num_heads(self):
        return self._configs["num_heads"]

    @property
    def drop_out(self):
        return self._configs["drop_out"]

    @property
    def dim_feedforward(self):
        return self._configs["dim_feedforward"]

    @property
    def attn_dim(self):
        return self._configs["attn_dim"]

    @property
    def res_strides(self):
        return self._configs["res_strides"]

    @property
    def res_dims(self):
        return self._configs["res_dims"]

    @property
    def res_layers(self):
        return self._configs["res_layers"]

    @property
    def chunk_sizes(self):
        return self._configs["chunk_sizes"]

    @property
    def use_crop(self):
        return self._configs["use_crop"]

    @property
    def train_split(self):
        return self._configs["train_split"]

    @property
    def val_split(self):
        return self._configs["val_split"]

    @property
    def test_split(self):
        return self._configs["test_split"]

    @property
    def full(self):
        return self._configs

    @property
    def sampling_function(self):
        return self._configs["sampling_function"]

    @property
    def data_rng(self):
        return self._configs["data_rng"]

    @property
    def nnet_rng(self):
        return self._configs["nnet_rng"]

    @property
    def opt_algo(self):
        return self._configs["opt_algo"]

    @property
    def weight_decay_type(self):
        return self._configs["weight_decay_type"]

    @property
    def prefetch_size(self):
        return self._configs["prefetch_size"]

    @property
    def pretrain(self):
        return self._configs["pretrain"]

    @property
    def weight_decay_rate(self):
        return self._configs["weight_decay_rate"]

    @property
    def weight_decay(self):
        return self._configs["weight_decay"]

    @property
    def result_dir(self):
        result_dir = os.path.join(self._configs["result_dir"], self.snapshot_name)
        if not os.path.exists(result_dir):
            os.makedirs(result_dir)
        return result_dir

    @property
    def dataset(self):
        return self._configs["dataset"]

    @property
    def snapshot_name(self):
        return self._configs["snapshot_name"]

    @property
    def snapshot_dir(self):
        snapshot_dir = os.path.join(self.cache_dir, "nnet", self.snapshot_name)

        if not os.path.exists(snapshot_dir):
            os.makedirs(snapshot_dir)

        return snapshot_dir

    @property
    def snapshot_file(self):
        snapshot_file = os.path.join(self.snapshot_dir, self.snapshot_name + "_{}.pkl")
        return snapshot_file

    @property
    def model_name(self):
        return self._configs["model_name"]

    @property
    def box_snapshot_dir(self):
        box_snaptshot_dir = os.path.join(self.box_cache_dir, 'nnet', self.snapshot_name)
        return box_snaptshot_dir

    @property
    def box_snapshot_file(self):
        box_snapshot_file = os.path.join(self.box_snapshot_dir, self.snapshot_name + "_{}.pkl")
        return box_snapshot_file

    @property
    def config_dir(self):
        return self._configs["config_dir"]

    @property
    def batch_size(self):
        return self._configs["batch_size"]

    @property
    def max_iter(self):
        return self._configs["max_iter"]

    @property
    def learning_rate(self):
        return self._configs["learning_rate"]

    @property
    def decay_rate(self):
        return self._configs["decay_rate"]

    @property
    def stepsize(self):
        return self._configs["stepsize"]

    @property
    def snapshot(self):
        return self._configs["snapshot"]

    @property
    def display(self):
        return self._configs["display"]

    @property
    def val_iter(self):
        return self._configs["val_iter"]

    @property
    def data_dir(self):
        return self._configs["data_dir"]

    @property
    def cache_dir(self):
        if not os.path.exists(self._configs["cache_dir"]):
            os.makedirs(self._configs["cache_dir"])
        return self._configs["cache_dir"]

    @property
    def box_cache_dir(self):
        return self._configs['box_cache_dir']

    def update_config(self, new):
        for key, value in new.items():
            self._configs[key] = value

    def print_experiment_config(self, db_config=None):
        keys = [
            "model_name",
            "dataset",
            "backbone",
            "attn_dim",
            "num_queries",
            "encoder_variant",
            "encoder_token_mode",
            "encoder_strip_size",
            "encoder_bidir",
            "dec_mamba",
            "shared_curve_mode",
            "visibility_aware_curve_loss",
            "include_no_lane_train",
            "enable_scene_exist_head",
            "scene_loss_weight",
            "scene_calibration_mode",
            "scene_calibration_alpha",
            "culane_conf_threshold",
        ]
        print("[experiment config]")
        if db_config is not None and "input_size" in db_config:
            print("  input_size: {}".format(db_config["input_size"]))
        for key in keys:
            print("  {}: {}".format(key, self._configs.get(key)))

system_configs = Config()
