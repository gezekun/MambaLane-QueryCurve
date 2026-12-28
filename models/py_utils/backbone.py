import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F


def _tv_get_weights(models, name: str):
    """Torchvision >=0.13 uses the `weights=` API.

    This helper keeps the repo compatible with both old and new torchvision.
    """
    weights_name = None
    if name == "resnet18":
        weights_name = "ResNet18_Weights"
    elif name == "resnet34":
        weights_name = "ResNet34_Weights"
    elif name == "resnet50":
        weights_name = "ResNet50_Weights"
    elif name == "resnet101":
        weights_name = "ResNet101_Weights"
    elif name == "resnext50_32x4d":
        weights_name = "ResNeXt50_32X4D_Weights"
    elif name == "resnext101_32x8d":
        weights_name = "ResNeXt101_32X8D_Weights"
    elif name == "wide_resnet50_2":
        weights_name = "Wide_ResNet50_2_Weights"
    elif name == "wide_resnet101_2":
        weights_name = "Wide_ResNet101_2_Weights"
    elif name == "convnext_tiny":
        weights_name = "ConvNeXt_Tiny_Weights"
    elif name == "convnext_small":
        weights_name = "ConvNeXt_Small_Weights"

    # DenseNet
    elif name == "densenet121":
        weights_name = "DenseNet121_Weights"
    elif name == "densenet169":
        weights_name = "DenseNet169_Weights"
    elif name == "densenet201":
        weights_name = "DenseNet201_Weights"
    elif name == "densenet161":
        weights_name = "DenseNet161_Weights"

    # Inception
    elif name in {"inception_v3", "inception3"}:
        weights_name = "Inception_V3_Weights"

    # MobileNet
    elif name == "mobilenet_v2":
        weights_name = "MobileNet_V2_Weights"
    elif name == "mobilenet_v3_large":
        weights_name = "MobileNet_V3_Large_Weights"
    elif name == "mobilenet_v3_small":
        weights_name = "MobileNet_V3_Small_Weights"

    # EfficientNet
    elif name == "efficientnet_b0":
        weights_name = "EfficientNet_B0_Weights"
    elif name == "efficientnet_b1":
        weights_name = "EfficientNet_B1_Weights"
    elif name == "efficientnet_b2":
        weights_name = "EfficientNet_B2_Weights"
    elif name == "efficientnet_b3":
        weights_name = "EfficientNet_B3_Weights"

    # RegNet
    elif name == "regnet_y_400mf":
        weights_name = "RegNet_Y_400MF_Weights"
    elif name == "regnet_y_800mf":
        weights_name = "RegNet_Y_800MF_Weights"
    elif name == "regnet_y_1_6gf":
        weights_name = "RegNet_Y_1_6GF_Weights"
    elif name == "regnet_y_3_2gf":
        weights_name = "RegNet_Y_3_2GF_Weights"

    if weights_name is None or not hasattr(models, weights_name):
        return None
    weights_cls = getattr(models, weights_name)
    return getattr(weights_cls, "DEFAULT", None)


class ResNetBackbone(nn.Module):
    """Torchvision ResNet wrapper that returns the final feature map (≈1/32 scale)."""

    def __init__(self, name: str = "resnet18", pretrained: bool = True):
        super().__init__()
        import torchvision.models as models

        name = name.lower()
        weights = _tv_get_weights(models, name) if pretrained else None
        kwargs = {}
        if weights is not None:
            kwargs["weights"] = weights
        else:
            # old torchvision
            kwargs["pretrained"] = pretrained

        if name == "resnet18":
            base = models.resnet18(**kwargs)
            channels = 512
        elif name == "resnet34":
            base = models.resnet34(**kwargs)
            channels = 512
        elif name == "resnet50":
            base = models.resnet50(**kwargs)
            channels = 2048
        elif name == "resnet101":
            base = models.resnet101(**kwargs)
            channels = 2048
        elif name == "resnext50_32x4d":
            if not hasattr(models, "resnext50_32x4d"):
                raise RuntimeError("resnext50_32x4d is unavailable in current torchvision")
            base = models.resnext50_32x4d(**kwargs)
            channels = 2048
        elif name == "resnext101_32x8d":
            if not hasattr(models, "resnext101_32x8d"):
                raise RuntimeError("resnext101_32x8d is unavailable in current torchvision")
            base = models.resnext101_32x8d(**kwargs)
            channels = 2048
        elif name == "wide_resnet50_2":
            if not hasattr(models, "wide_resnet50_2"):
                raise RuntimeError("wide_resnet50_2 is unavailable in current torchvision")
            base = models.wide_resnet50_2(**kwargs)
            channels = 2048
        elif name == "wide_resnet101_2":
            if not hasattr(models, "wide_resnet101_2"):
                raise RuntimeError("wide_resnet101_2 is unavailable in current torchvision")
            base = models.wide_resnet101_2(**kwargs)
            channels = 2048
        else:
            raise ValueError(
                f"Unsupported ResNet backbone: {name}. "
                "Supported: resnet18/34/50/101, resnext50_32x4d, resnext101_32x8d, wide_resnet50_2, wide_resnet101_2"
            )

        self.stem = nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool,
        )
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        self.out_channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


class ConvNeXtBackbone(nn.Module):
    """Torchvision ConvNeXt backbone (final stage feature map)."""

    def __init__(self, name: str = "convnext_tiny", pretrained: bool = True):
        super().__init__()
        import torchvision.models as models

        name = name.lower()
        if not hasattr(models, "convnext_tiny"):
            raise RuntimeError(
                "Current torchvision does not include ConvNeXt. "
                "Please upgrade torchvision (>=0.13), or use a ResNet backbone."
            )

        weights = _tv_get_weights(models, name) if pretrained else None
        kwargs = {}
        if weights is not None:
            kwargs["weights"] = weights
        else:
            kwargs["pretrained"] = pretrained

        if name == "convnext_tiny":
            base = models.convnext_tiny(**kwargs)
            out_channels = 768
        elif name == "convnext_small":
            if not hasattr(models, "convnext_small"):
                raise RuntimeError("convnext_small is unavailable in current torchvision")
            base = models.convnext_small(**kwargs)
            out_channels = 768
        else:
            raise ValueError(f"Unsupported ConvNeXt backbone: {name}")

        self.features = base.features
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class DenseNetBackbone(nn.Module):
    """Torchvision DenseNet wrapper (returns the final convolutional feature map)."""

    def __init__(self, name: str = "densenet121", pretrained: bool = True):
        super().__init__()
        import torchvision.models as models

        name = name.lower()
        if not hasattr(models, name):
            raise RuntimeError(f"Current torchvision does not include {name}.")

        weights = _tv_get_weights(models, name) if pretrained else None
        kwargs = {}
        if weights is not None:
            kwargs["weights"] = weights
        else:
            # old torchvision
            kwargs["pretrained"] = pretrained

        base = getattr(models, name)(**kwargs)
        self.features = base.features
        # classifier.in_features is the channel count before global pooling
        self.out_channels = int(getattr(base.classifier, "in_features", 0) or 0)
        if self.out_channels <= 0:
            # fallback for older/modified implementations
            self.out_channels = 1024

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        # torchvision applies relu here before pooling
        x = F.relu(x, inplace=True)
        return x


class InceptionV3Backbone(nn.Module):
    """Torchvision Inception-v3 wrapper that returns the final mixed feature map (Mixed_7c).

    Notes:
      - Inception-v3 was originally trained on 299x299 images. It will still run with other
        resolutions, but you may need to tune augmentation / input_size for best performance.
    """

    def __init__(self, name: str = "inception_v3", pretrained: bool = True):
        super().__init__()
        import torchvision.models as models

        # torchvision uses `inception_v3` as the public API
        if not hasattr(models, "inception_v3"):
            raise RuntimeError("Current torchvision does not include inception_v3.")

        # For older torchvision, pretrained inception expects aux_logits=True internally.
        # We keep it enabled so weight loading is stable, but we do not use the aux head.
        weights = _tv_get_weights(models, "inception_v3") if pretrained else None
        kwargs = {"aux_logits": True, "transform_input": False}
        if weights is not None:
            kwargs["weights"] = weights
        else:
            kwargs["pretrained"] = pretrained

        base = models.inception_v3(**kwargs)

        # Expose the needed submodules explicitly (mirrors torchvision forward).
        self.Conv2d_1a_3x3 = base.Conv2d_1a_3x3
        self.Conv2d_2a_3x3 = base.Conv2d_2a_3x3
        self.Conv2d_2b_3x3 = base.Conv2d_2b_3x3
        self.Conv2d_3b_1x1 = base.Conv2d_3b_1x1
        self.Conv2d_4a_3x3 = base.Conv2d_4a_3x3

        self.Mixed_5b = base.Mixed_5b
        self.Mixed_5c = base.Mixed_5c
        self.Mixed_5d = base.Mixed_5d
        self.Mixed_6a = base.Mixed_6a
        self.Mixed_6b = base.Mixed_6b
        self.Mixed_6c = base.Mixed_6c
        self.Mixed_6d = base.Mixed_6d
        self.Mixed_6e = base.Mixed_6e
        self.Mixed_7a = base.Mixed_7a
        self.Mixed_7b = base.Mixed_7b
        self.Mixed_7c = base.Mixed_7c

        self.out_channels = 2048

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # N x 3 x H x W
        x = self.Conv2d_1a_3x3(x)
        x = self.Conv2d_2a_3x3(x)
        x = self.Conv2d_2b_3x3(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2)
        x = self.Conv2d_3b_1x1(x)
        x = self.Conv2d_4a_3x3(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2)

        x = self.Mixed_5b(x)
        x = self.Mixed_5c(x)
        x = self.Mixed_5d(x)
        x = self.Mixed_6a(x)
        x = self.Mixed_6b(x)
        x = self.Mixed_6c(x)
        x = self.Mixed_6d(x)
        x = self.Mixed_6e(x)
        x = self.Mixed_7a(x)
        x = self.Mixed_7b(x)
        x = self.Mixed_7c(x)
        return x


class SELayer(nn.Module):
    """Squeeze-and-Excitation block (channel attention)."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        reduced = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


def _conv3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1):
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=False,
        dilation=dilation,
    )


def _conv1x1(in_planes: int, out_planes: int, stride: int = 1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class SEBasicBlock(nn.Module):
    expansion = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer=None,
        reduction: int = 16,
    ):
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError("SEBasicBlock only supports groups=1 and base_width=64")
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in SEBasicBlock")

        self.conv1 = _conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = _conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.se = SELayer(planes, reduction=reduction)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.se(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


class SEBottleneck(nn.Module):
    expansion = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer=None,
        reduction: int = 16,
    ):
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.0)) * groups

        self.conv1 = _conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = _conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = _conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.se = SELayer(planes * self.expansion, reduction=reduction)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)
        out = self.se(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


class SEResNetBackbone(nn.Module):
    """SE-ResNet backbone (ResNet with Squeeze-and-Excitation blocks).

    Supports: seresnet18/34/50/101
    """

    def __init__(self, name: str = "seresnet18", pretrained: bool = False, reduction: int = 16):
        super().__init__()
        name = name.lower()
        if pretrained:
            # torchvision does not provide official SE-ResNet weights.
            # We keep the flag for config compatibility, but warn and initialize randomly.
            warnings.warn(
                f"Backbone '{name}' does not have torchvision pretrained weights. "
                "Continuing with random initialization. "
                "If you want pretrained SE-ResNet, consider installing 'timm' and using a timm model.",
                RuntimeWarning,
            )

        if name in {"seresnet18", "se-resnet18", "se_resnet18"}:
            layers = [2, 2, 2, 2]
            block = SEBasicBlock
            out_channels = 512
        elif name in {"seresnet34", "se-resnet34", "se_resnet34"}:
            layers = [3, 4, 6, 3]
            block = SEBasicBlock
            out_channels = 512
        elif name in {"seresnet50", "se-resnet50", "se_resnet50"}:
            layers = [3, 4, 6, 3]
            block = SEBottleneck
            out_channels = 2048
        elif name in {"seresnet101", "se-resnet101", "se_resnet101"}:
            layers = [3, 4, 23, 3]
            block = SEBottleneck
            out_channels = 2048
        else:
            raise ValueError(f"Unsupported SE-ResNet backbone: {name}")

        self.inplanes = 64
        self.dilation = 1
        self.groups = 1
        self.base_width = 64
        self.norm_layer = nn.BatchNorm2d
        self.reduction = int(reduction)

        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = self.norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.out_channels = out_channels

        # Basic init similar to torchvision
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes: int, blocks: int, stride: int = 1):
        norm_layer = self.norm_layer
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                _conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers = []
        layers.append(
            block(
                self.inplanes,
                planes,
                stride,
                downsample,
                self.groups,
                self.base_width,
                self.dilation,
                norm_layer,
                reduction=self.reduction,
            )
        )
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(
                block(
                    self.inplanes,
                    planes,
                    groups=self.groups,
                    base_width=self.base_width,
                    dilation=self.dilation,
                    norm_layer=norm_layer,
                    reduction=self.reduction,
                )
            )

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


class MobileNetBackbone(nn.Module):
    """Torchvision MobileNet (v2 / v3) wrapper returning the last feature map."""

    def __init__(self, name: str = "mobilenet_v2", pretrained: bool = True):
        super().__init__()
        import torchvision.models as models

        name = name.lower()
        if not hasattr(models, name):
            raise RuntimeError(f"Current torchvision does not include {name}.")

        weights = _tv_get_weights(models, name) if pretrained else None
        kwargs = {}
        if weights is not None:
            kwargs["weights"] = weights
        else:
            kwargs["pretrained"] = pretrained

        base = getattr(models, name)(**kwargs)
        self.features = base.features

        # Extract channels from the classifier (stable across torchvision versions)
        out_ch = None
        if hasattr(base, "classifier") and isinstance(base.classifier, nn.Sequential):
            for m in reversed(base.classifier):
                if isinstance(m, nn.Linear):
                    out_ch = m.in_features
                    break
        self.out_channels = int(out_ch or 1280)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class EfficientNetBackbone(nn.Module):
    """Torchvision EfficientNet wrapper returning the last feature map."""

    def __init__(self, name: str = "efficientnet_b0", pretrained: bool = True):
        super().__init__()
        import torchvision.models as models

        name = name.lower()
        if not hasattr(models, name):
            raise RuntimeError(
                f"Current torchvision does not include {name}. "
                "Please upgrade torchvision (>=0.13) or use another backbone."
            )

        weights = _tv_get_weights(models, name) if pretrained else None
        kwargs = {}
        if weights is not None:
            kwargs["weights"] = weights
        else:
            kwargs["pretrained"] = pretrained

        base = getattr(models, name)(**kwargs)
        self.features = base.features
        out_ch = None
        if hasattr(base, "classifier") and isinstance(base.classifier, nn.Sequential):
            for m in base.classifier:
                if isinstance(m, nn.Linear):
                    out_ch = m.in_features
        self.out_channels = int(out_ch or getattr(base, "num_features", 1280))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class RegNetBackbone(nn.Module):
    """Torchvision RegNet wrapper (returns the final feature map)."""

    def __init__(self, name: str = "regnet_y_400mf", pretrained: bool = True):
        super().__init__()
        import torchvision.models as models

        name = name.lower()
        if not hasattr(models, name):
            raise RuntimeError(
                f"Current torchvision does not include {name}. "
                "Please upgrade torchvision (>=0.13) or use another backbone."
            )

        weights = _tv_get_weights(models, name) if pretrained else None
        kwargs = {}
        if weights is not None:
            kwargs["weights"] = weights
        else:
            kwargs["pretrained"] = pretrained

        base = getattr(models, name)(**kwargs)

        # RegNet has a `stem` + `trunk_output` in newer torchvision.
        if hasattr(base, "stem") and hasattr(base, "trunk_output"):
            self.stem = base.stem
            self.trunk_output = base.trunk_output
        else:
            # fallback: treat as a generic `features` model
            self.stem = getattr(base, "features", None)
            self.trunk_output = None

        out_ch = getattr(base, "fc", None)
        out_ch = getattr(out_ch, "in_features", None)
        self.out_channels = int(out_ch or 1024)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.trunk_output is None:
            if self.stem is None:
                raise RuntimeError("RegNet structure is unsupported in this torchvision version")
            return self.stem(x)
        x = self.stem(x)
        x = self.trunk_output(x)
        return x


def build_backbone(name: str, pretrained: bool = True) -> nn.Module:
    name = name.lower()
    if name.startswith("resnet") or name.startswith("resnext") or name.startswith("wide_resnet"):
        return ResNetBackbone(name=name, pretrained=pretrained)
    if name.startswith("seresnet") or name.startswith("se-resnet") or name.startswith("se_resnet"):
        return SEResNetBackbone(name=name, pretrained=pretrained)
    if name.startswith("convnext"):
        return ConvNeXtBackbone(name=name, pretrained=pretrained)
    if name.startswith("densenet"):
        return DenseNetBackbone(name=name, pretrained=pretrained)
    if name in {"inception_v3", "inception3", "inception"}:
        return InceptionV3Backbone(name="inception_v3", pretrained=pretrained)
    if name.startswith("mobilenet"):
        return MobileNetBackbone(name=name, pretrained=pretrained)
    if name.startswith("efficientnet"):
        return EfficientNetBackbone(name=name, pretrained=pretrained)
    if name.startswith("regnet"):
        return RegNetBackbone(name=name, pretrained=pretrained)
    raise ValueError(
        f"Unknown backbone '{name}'. Supported examples: "
        "resnet18/34/50/101, resnext50_32x4d/resnext101_32x8d, wide_resnet50_2/wide_resnet101_2, "
        "seresnet18/34/50/101, densenet121/169/201/161, inception_v3, "
        "mobilenet_v2, mobilenet_v3_small/large, convnext_tiny/small, "
        "(optional) efficientnet_b0/b1/b2/b3, regnet_y_400mf/y_800mf/y_1_6gf/y_3_2gf"
    )
