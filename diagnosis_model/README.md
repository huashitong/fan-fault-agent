# Standalone Diagnosis Model

This folder keeps only the fault diagnosis path:

```text
signal -> encoder_h -> classifer -> fault logits
```

The training-time domain generalization modules are not needed for inference.

## Export From A Full PMCC/CDDG Checkpoint

Example:

```powershell
python standalone_diagnosis/export_diagnostic_model.py `
  --source PMCC2xiaorong/Output/PMCC/log_files/CWRU_WC0/best_model_20260326_110921.pth `
  --output standalone_diagnosis/weights/cwru_wc0_diagnostic.pth `
  --num-classes 4 `
  --dataset-type bearing
```

The source checkpoint must contain `encoder_h.*` and `classifer.*` keys.

## Inference

Input can be `.npy`, `.csv`, `.txt`, or `.mat` with shape `(L,)`, `(B,L)`, or `(B,1,L)`.
For CWRU `.mat` files, the loader automatically prefers variables containing `DE_time`, then `FE_time`, then `BA_time`.
You can also pass `--mat-key` to select a specific variable.
Long signals are sliced to the model window length, which defaults to `2560`; use `--segment-index` to choose another window.

```powershell
python standalone_diagnosis/infer.py `
  --checkpoint standalone_diagnosis/weights/cwru_wc0_diagnostic.pth `
  --input your_signal.npy
```

```powershell
python standalone_diagnosis/infer.py `
  --checkpoint standalone_diagnosis/weights/cwru_wc0_diagnostic.pth `
  --input 105.mat `
  --mat-key X105_DE_time `
  --signal-length 2560 `
  --segment-index 0
```

For the current CWRU configuration, class ids are:

```text
0: Normal
1: Inner Race
2: Outer Race
3: Ball
```
