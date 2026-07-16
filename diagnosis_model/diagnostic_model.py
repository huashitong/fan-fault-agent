import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv1dBlock(nn.Module):
    def __init__(
        self,
        in_chan: int,
        out_chan: int,
        kernel_size: int,
        stride: int,
        activation: str = "lrelu",
        norm: str = "BN",
        pad_type: str = "reflect",
        padding: int = 0,
    ):
        super().__init__()

        if pad_type == "reflect":
            self.pad = nn.ReflectionPad1d(padding)
        elif pad_type == "replicate":
            self.pad = nn.ReplicationPad1d(padding)
        elif pad_type == "zero":
            self.pad = nn.ConstantPad1d(padding, 0.0)
        else:
            raise ValueError(f"Unsupported padding type: {pad_type}")

        if norm in ("bn", "BN"):
            self.norm = nn.BatchNorm1d(out_chan)
        elif norm in ("none", None):
            self.norm = None
        else:
            raise ValueError(f"Standalone diagnostic model only supports BN/none, got: {norm}")

        if activation == "lrelu":
            self.activation = nn.LeakyReLU(0.2, inplace=True)
        elif activation == "relu":
            self.activation = nn.ReLU(inplace=True)
        elif activation in ("none", None):
            self.activation = None
        else:
            raise ValueError(f"Unsupported activation: {activation}")

        self.conv = nn.Conv1d(in_chan, out_chan, kernel_size, stride, bias=True, padding="valid")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad = getattr(self.pad, "padding", 0)
        if isinstance(pad, int):
            pad_left, pad_right = pad, pad
        elif isinstance(pad, (tuple, list)) and len(pad) == 2:
            pad_left, pad_right = int(pad[0]), int(pad[1])
        else:
            pad_left = pad_right = 0

        if isinstance(self.pad, nn.ReflectionPad1d):
            min_len = max(pad_left, pad_right) + 1
            if x.size(-1) < min_len:
                x = F.pad(x, (pad_left, pad_right), mode="constant", value=0.0)
            else:
                x = self.pad(x)
        else:
            x = self.pad(x)

        kernel_size = int(self.conv.kernel_size[0])
        if x.size(-1) < kernel_size:
            total = kernel_size - x.size(-1)
            left = total // 2
            right = total - left
            x = F.pad(x, (left, right), mode="constant", value=0.0)

        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        if self.activation is not None:
            x = self.activation(x)
        return x


class EncoderCddgBearing(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = Conv1dBlock(1, 32, 128, 1, activation="lrelu", norm="BN", pad_type="reflect", padding=0)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = Conv1dBlock(32, 32, 64, 1, activation="lrelu", norm="BN", pad_type="reflect", padding=0)
        self.pool2 = nn.MaxPool1d(2)
        self.conv3 = Conv1dBlock(32, 32, 32, 1, activation="lrelu", norm="BN", pad_type="reflect", padding=0)
        self.pool3 = nn.MaxPool1d(2)
        self.conv4 = Conv1dBlock(32, 32, 16, 1, activation="lrelu", norm="BN", pad_type="reflect", padding=0)
        self.pool4 = nn.MaxPool1d(2)
        self.conv5 = Conv1dBlock(32, 32, 5, 1, activation="lrelu", norm="BN", pad_type="reflect", padding=0)
        self.pool5 = nn.MaxPool1d(2)
        self.flatten = nn.Flatten()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.pool1(self.conv1(x))
        x = self.pool2(self.conv2(x))
        x = self.pool3(self.conv3(x))
        x = self.pool4(self.conv4(x))
        feature_map = self.pool5(self.conv5(x))
        feature_vec = self.flatten(feature_map)
        return feature_map, feature_vec


class EncoderCddgFan(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = Conv1dBlock(1, 32, 128, 1, activation="lrelu", norm="BN", pad_type="reflect", padding=0)
        self.pool1 = nn.MaxPool1d(4)
        self.conv2 = Conv1dBlock(32, 32, 128, 1, activation="lrelu", norm="BN", pad_type="reflect", padding=0)
        self.pool2 = nn.MaxPool1d(4)
        self.conv3 = Conv1dBlock(32, 32, 128, 1, activation="lrelu", norm="BN", pad_type="reflect", padding=0)
        self.pool3 = nn.MaxPool1d(4)
        self.conv4 = Conv1dBlock(32, 32, 64, 1, activation="lrelu", norm="BN", pad_type="reflect", padding=0)
        self.pool4 = nn.MaxPool1d(2)
        self.conv5 = Conv1dBlock(32, 32, 64, 1, activation="lrelu", norm="BN", pad_type="reflect", padding=0)
        self.pool5 = nn.MaxPool1d(2)
        self.flatten = nn.Flatten()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.pool1(self.conv1(x))
        x = self.pool2(self.conv2(x))
        x = self.pool3(self.conv3(x))
        x = self.pool4(self.conv4(x))
        feature_map = self.pool5(self.conv5(x))
        feature_vec = self.flatten(feature_map)
        return feature_map, feature_vec


class ClassifierCddg(nn.Module):
    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.linear1 = nn.Linear(in_features=in_features, out_features=300)
        self.linear2 = nn.Linear(in_features=300, out_features=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.linear1(x))

    def forward1(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear1(x)


class DiagnosticModel(nn.Module):
    def __init__(self, num_classes: int, dataset_type: str = "bearing"):
        super().__init__()
        if dataset_type == "bearing":
            self.encoder_h = EncoderCddgBearing()
            self.classifer = ClassifierCddg(in_features=1984, num_classes=num_classes)
        elif dataset_type == "fan":
            self.encoder_h = EncoderCddgFan()
            self.classifer = ClassifierCddg(in_features=640, num_classes=num_classes)
        else:
            raise ValueError(f"Unsupported dataset_type: {dataset_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, feature_vec = self.encoder_h(x)
        return self.classifer(feature_vec)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x).argmax(dim=1)
