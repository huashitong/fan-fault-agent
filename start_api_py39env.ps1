$ErrorActionPreference = "Stop"

Set-Location -LiteralPath $PSScriptRoot

if (Test-Path -LiteralPath ".env.local") {
  Get-Content -LiteralPath ".env.local" | ForEach-Object {
    if ($_ -match "^\s*([^#][^=]+)=(.*)$") {
      [Environment]::SetEnvironmentVariable($matches[1].Trim(), $matches[2].Trim(), "Process")
    }
  }
}

if (-not $env:DEEPSEEK_API_KEY) {
  Write-Host "DEEPSEEK_API_KEY is not set. DeepSeek report generation will be disabled." -ForegroundColor Yellow
  Write-Host "Set it first, for example:" -ForegroundColor Yellow
  Write-Host '$env:DEEPSEEK_API_KEY="your_new_api_key"' -ForegroundColor Yellow
}

if (-not $env:DEEPSEEK_BASE_URL) {
  $env:DEEPSEEK_BASE_URL = "https://api.deepseek.com"
}

if (-not $env:DEEPSEEK_MODEL) {
  $env:DEEPSEEK_MODEL = "deepseek-v4-flash"
}

conda run -n py39env python -m uvicorn api_server:app --host 127.0.0.1 --port 8002
