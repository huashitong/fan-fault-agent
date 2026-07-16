# Fault Diagnosis API

## Start

```powershell
cd E:\项目\台州风机\0707\故障agent\0714
.\start_api_py39env.ps1
```

Open:

```text
http://localhost:8002/docs
```

## Minimal Frontend

Open this file in your browser:

```text
E:\项目\台州风机\0707\故障agent\0714\frontend\index.html
```

The page calls:

```text
http://127.0.0.1:8002/api/health
http://127.0.0.1:8002/api/fault/mat-keys
http://127.0.0.1:8002/api/fault/diagnose-file
http://127.0.0.1:8002/api/fault/batch-diagnose
http://127.0.0.1:8002/api/fault/runs
http://127.0.0.1:8002/api/fault/runs/{run_id}
http://127.0.0.1:8002/api/db/files
http://127.0.0.1:8002/api/db/runs
```

Frontend features:

- Shows selected file name, size, and format.
- Supports multi-file upload.
- Accepts `.mat`, `.npy`, `.csv`, `.txt`, and `.cls` files.
- Reads `.mat` numeric variables and recommends `DE_time` when available.
- Supports single-window diagnosis through `segment_index`.
- Supports full-signal batch window diagnosis with `all_segments=true`.
- Saves `.cls` files into the local database for indexing. The current CNN diagnosis model does not directly infer `.cls`.
- Displays Agent steps, class probabilities, risk level, and report.
- Supports report copy and Markdown download.
- Shows DeepSeek configuration and fallback status.

## Local Database

The API uses a local SQLite database:

```text
E:\项目\台州风机\0707\故障agent\0714\fault_diagnosis\fault_diagnosis.db
```

Current tables:

- `files`: uploaded files, including original name, saved path, suffix, size, and source.
- `diagnosis_runs`: diagnosis run summary, including run id, file id, fault type, confidence, risk level, report path, and LLM status.

Database query APIs:

```text
GET http://127.0.0.1:8002/api/db/files
GET http://127.0.0.1:8002/api/db/runs
```

This is enough for local experiments. If the project later needs multi-user access, permission control, or long-term production storage, replace SQLite with MySQL/PostgreSQL and keep the same API shape.

## DeepSeek Report

The diagnosis model runs locally. DeepSeek is only used to rewrite the report when `use_llm_report=true`.
Do not write real API keys into source files or committed docs.

```powershell
$env:DEEPSEEK_BASE_URL="https://api.deepseek.com"
$env:DEEPSEEK_MODEL="deepseek-v4-flash"
$env:DEEPSEEK_API_KEY="<your_deepseek_api_key>"
```

After setting environment variables, restart the API service.

## Local Secret File

For local development, you may create `.env.local` manually. This file is ignored by `.gitignore`.

```text
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash
DEEPSEEK_API_KEY=<your_deepseek_api_key>
```

Current code reads environment variables. If you use `.env.local`, load it into PowerShell before starting:

```powershell
Get-Content .env.local | ForEach-Object {
  if ($_ -match "^\s*([^#][^=]+)=(.*)$") {
    [Environment]::SetEnvironmentVariable($matches[1].Trim(), $matches[2].Trim(), "Process")
  }
}
.\start_api_py39env.ps1
```

## How Large Companies Handle API Keys

Production systems usually do not store keys in code, README files, or front-end bundles.
Common practice:

- Local development: `.env.local`, excluded from Git.
- CI/CD: GitHub Actions Secrets, GitLab CI Variables, Jenkins Credentials, etc.
- Production: secret managers such as Vault, AWS Secrets Manager, Azure Key Vault, GCP Secret Manager, or Kubernetes Secrets.
- Rotation: keys are rotated regularly and immediately revoked when exposed.
- Access control: every service gets only the keys it needs.
- Audit: key usage is logged and monitored.

Recommended project convention:

```text
.env.example   committed template, no real secrets
.env.local     local real secrets, ignored by Git
README_API.md  documents variable names and usage only
```

## Test Existing MAT File

```powershell
curl.exe -X POST "http://localhost:8002/api/fault/diagnose-path" `
  -F "input_path=E:\项目\台州风机\0707\故障agent\0714\fault_diagnosis\uploads\12k Drive End Bearing Fault Data\105.mat" `
  -F "segment_index=0" `
  -F "signal_length=2560" `
  -F "device=cpu" `
  -F "use_llm_report=true"
```

## Test MAT Keys

```powershell
curl.exe -X POST "http://localhost:8002/api/fault/mat-keys" `
  -F "file=@E:\项目\台州风机\0707\故障agent\0714\fault_diagnosis\uploads\12k Drive End Bearing Fault Data\105.mat"
```

## Test All Windows

```powershell
curl.exe -X POST "http://localhost:8002/api/fault/diagnose-path" `
  -F "input_path=E:\项目\台州风机\0707\故障agent\0714\fault_diagnosis\uploads\12k Drive End Bearing Fault Data\105.mat" `
  -F "all_segments=true" `
  -F "signal_length=2560" `
  -F "device=cpu"
```

## Test Upload

```powershell
curl.exe -X POST "http://localhost:8002/api/fault/diagnose-file" `
  -F "file=@E:\项目\台州风机\0707\故障agent\0714\fault_diagnosis\uploads\12k Drive End Bearing Fault Data\105.mat" `
  -F "segment_index=0" `
  -F "signal_length=2560" `
  -F "device=cpu"
```

## Test Batch Upload

```powershell
curl.exe -X POST "http://localhost:8002/api/fault/batch-diagnose" `
  -F "files=@E:\项目\台州风机\0707\故障agent\0714\fault_diagnosis\uploads\12k Drive End Bearing Fault Data\105.mat" `
  -F "files=@E:\项目\台州风机\0707\故障agent\0714\fault_diagnosis\uploads\api\batch\20260714_165633_908823\temp_label.cls" `
  -F "all_segments=true" `
  -F "signal_length=2560" `
  -F "device=cpu"
```

## Test Database APIs

```powershell
curl.exe "http://localhost:8002/api/db/files"
curl.exe "http://localhost:8002/api/db/runs"
```
