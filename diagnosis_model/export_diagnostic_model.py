import argparse
from pathlib import Path

import torch

try:
    from diagnostic_model import DiagnosticModel
except ModuleNotFoundError:
    from standalone_diagnosis.diagnostic_model import DiagnosticModel


def _unwrap_checkpoint(obj):
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
    return obj


def _strip_module_prefix(state_dict):
    return {
        (key[len("module.") :] if key.startswith("module.") else key): value
        for key, value in state_dict.items()
    }


def _extract_diagnostic_state(full_state):
    diagnostic_state = {}
    for key, value in full_state.items():
        if key.startswith("encoder_h.") or key.startswith("classifer."):
            diagnostic_state[key] = value
    if diagnostic_state:
        return diagnostic_state

    # Already exported diagnostic checkpoints can be normalized here.
    for key, value in full_state.items():
        if key.startswith("encoder.") or key.startswith("classifier."):
            normalized = key.replace("encoder.", "encoder_h.", 1).replace("classifier.", "classifer.", 1)
            diagnostic_state[normalized] = value
    return diagnostic_state


def export_diagnostic_model(source, output, num_classes, dataset_type, device):
    source = Path(source)
    output = Path(output)

    raw = torch.load(source, map_location=device)
    full_state = _strip_module_prefix(_unwrap_checkpoint(raw))
    diagnostic_state = _extract_diagnostic_state(full_state)
    if not diagnostic_state:
        raise RuntimeError(
            "No encoder_h/classifer weights found. This checkpoint may not be a PMCC/CDDG full state_dict."
        )

    model = DiagnosticModel(num_classes=num_classes, dataset_type=dataset_type)
    missing, unexpected = model.load_state_dict(diagnostic_state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Weight mismatch. missing={missing}, unexpected={unexpected}")

    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_classes": num_classes,
            "dataset_type": dataset_type,
            "source_checkpoint": str(source),
        },
        output,
    )
    return output


def main():
    parser = argparse.ArgumentParser(description="Export encoder_h + classifer as a standalone diagnostic model.")
    parser.add_argument("--source", required=True, help="Full PMCC/CDDG .pth checkpoint.")
    parser.add_argument("--output", required=True, help="Output standalone diagnostic .pth file.")
    parser.add_argument("--num-classes", type=int, required=True, help="Number of fault classes.")
    parser.add_argument("--dataset-type", choices=["bearing", "fan"], default="bearing")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    out = export_diagnostic_model(
        source=args.source,
        output=args.output,
        num_classes=args.num_classes,
        dataset_type=args.dataset_type,
        device=args.device,
    )
    print(f"exported: {out}")


if __name__ == "__main__":
    main()
