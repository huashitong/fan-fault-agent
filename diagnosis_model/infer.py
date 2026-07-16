import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat

try:
    from diagnostic_model import DiagnosticModel
except ModuleNotFoundError:
    from standalone_diagnosis.diagnostic_model import DiagnosticModel


def load_diagnostic_model(checkpoint_path, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    num_classes = int(checkpoint.get("num_classes", 4))
    dataset_type = checkpoint.get("dataset_type", "bearing")
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    model = DiagnosticModel(num_classes=num_classes, dataset_type=dataset_type)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def _load_mat_signal(path, mat_key=None):
    public_items = list_mat_variables(path)
    if not public_items:
        raise ValueError(f"No numeric array found in MAT file: {path}")

    if mat_key:
        if mat_key not in public_items:
            available = ", ".join(public_items.keys())
            raise ValueError(f"MAT key '{mat_key}' not found. Available numeric keys: {available}")
        return public_items[mat_key]

    preferred = []
    for key in public_items:
        upper_key = key.upper()
        if "DE_TIME" in upper_key:
            preferred.append((0, key))
        elif "FE_TIME" in upper_key:
            preferred.append((1, key))
        elif "BA_TIME" in upper_key:
            preferred.append((2, key))
        elif "TIME" in upper_key:
            preferred.append((3, key))

    if preferred:
        preferred.sort()
        return public_items[preferred[0][1]]

    return max(public_items.values(), key=lambda arr: arr.size)


def list_mat_variables(path):
    data = loadmat(path)
    return {
        key: value for key, value in data.items()
        if not key.startswith("__") and isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number)
    }


def describe_mat_variables(path):
    variables = list_mat_variables(path)
    details = []
    preferred_key = None
    for key, value in variables.items():
        upper_key = key.upper()
        priority = 99
        if "DE_TIME" in upper_key:
            priority = 0
        elif "FE_TIME" in upper_key:
            priority = 1
        elif "BA_TIME" in upper_key:
            priority = 2
        elif "TIME" in upper_key:
            priority = 3
        details.append({
            "key": key,
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "size": int(value.size),
            "preferred": False,
            "_priority": priority,
        })
    details.sort(key=lambda item: (item["_priority"], -item["size"], item["key"]))
    if details:
        details[0]["preferred"] = True
        preferred_key = details[0]["key"]
    for item in details:
        item.pop("_priority", None)
    return {"preferred_key": preferred_key, "variables": details}


def _adjust_signal_length(arr, signal_length=2560, segment_index=0, all_segments=False):
    if signal_length <= 0:
        return arr

    length = arr.shape[-1]
    if all_segments:
        if length <= signal_length:
            return _adjust_signal_length(arr, signal_length=signal_length, segment_index=0)
        segments = []
        for start in range(0, length, signal_length):
            chunk = arr[..., start:start + signal_length]
            if chunk.shape[-1] < signal_length:
                pad_width = [(0, 0)] * chunk.ndim
                pad_width[-1] = (0, signal_length - chunk.shape[-1])
                chunk = np.pad(chunk, pad_width, mode="constant")
            segments.append(np.asarray(chunk).reshape(-1, signal_length))
        return np.concatenate(segments, axis=0)

    start = max(0, int(segment_index)) * signal_length
    if start >= length:
        max_index = max((length - 1) // signal_length, 0)
        raise ValueError(
            f"segment_index {segment_index} is out of range for length {length} "
            f"and signal_length {signal_length}. Valid range: 0..{max_index}."
        )
    end = start + signal_length

    if length >= signal_length:
        return arr[..., start:end]

    pad_width = [(0, 0)] * arr.ndim
    pad_width[-1] = (0, signal_length - length)
    return np.pad(arr, pad_width, mode="constant")


def load_signal(path, mat_key=None, signal_length=2560, segment_index=0, all_segments=False):
    path = Path(path)
    if path.suffix == ".npy":
        arr = np.load(path)
    elif path.suffix in (".csv", ".txt"):
        arr = np.loadtxt(path, delimiter="," if path.suffix == ".csv" else None)
    elif path.suffix == ".mat":
        arr = _load_mat_signal(path, mat_key=mat_key)
    else:
        raise ValueError("Only .npy, .csv, .txt, and .mat inputs are supported.")

    arr = np.asarray(arr, dtype=np.float32).squeeze()
    arr = _adjust_signal_length(
        arr,
        signal_length=signal_length,
        segment_index=segment_index,
        all_segments=all_segments,
    )
    if arr.ndim == 1:
        arr = arr[None, None, :]
    elif arr.ndim == 2:
        arr = arr[:, None, :]
    elif arr.ndim != 3:
        raise ValueError(f"Expected input shape (L,), (B,L), or (B,1,L), got {arr.shape}")
    return torch.from_numpy(arr)


def main():
    parser = argparse.ArgumentParser(description="Run standalone fault diagnosis inference.")
    parser.add_argument("--checkpoint", required=True, help="Standalone diagnostic checkpoint from export_diagnostic_model.py.")
    parser.add_argument("--input", required=True, help="Signal file: .npy, .csv, .txt, or .mat.")
    parser.add_argument("--mat-key", default=None, help="Optional variable name to read from a .mat file.")
    parser.add_argument("--signal-length", type=int, default=2560, help="Window length expected by the model. Use 0 to disable slicing/padding.")
    parser.add_argument("--segment-index", type=int, default=0, help="Window index for long one-dimensional signals.")
    parser.add_argument("--all-segments", action="store_true", help="Run inference on all non-overlapping windows.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    model = load_diagnostic_model(args.checkpoint, device=args.device)
    x = load_signal(
        args.input,
        mat_key=args.mat_key,
        signal_length=args.signal_length,
        segment_index=args.segment_index,
        all_segments=args.all_segments,
    ).to(args.device)

    with torch.no_grad():
        logits = model(x)
        prob = torch.softmax(logits, dim=1)
        pred = prob.argmax(dim=1)

    print("pred:", pred.cpu().numpy().tolist())
    print("prob:", prob.cpu().numpy().tolist())


if __name__ == "__main__":
    main()
