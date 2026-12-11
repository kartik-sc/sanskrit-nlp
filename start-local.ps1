<#
.SYNOPSIS
    Run Vakya entirely on this machine: the API with all three models, the
    dictionary and the web app. No internet is needed once it is set up.

.DESCRIPTION
    One-time setup (needs internet):
        pip install -r requirements-phase2.txt    # install PyTorch for your CUDA first
        dvc pull                                  # models and dictionary
        cd web; npm ci

    Then, offline:
        .\start-local.ps1                         # Ctrl+C stops everything

    The models run on the GPU when CUDA is available, otherwise on the CPU.
    The web app is built once for the local API and rebuilt when the API
    address changes or with -Rebuild.

.PARAMETER Python
    Python interpreter with torch and fastapi. Defaults to PADACCHEDA_PYTHON,
    then .venv or venv in the repository, then python on PATH.
#>
param(
    [string]$Python = $env:PADACCHEDA_PYTHON,
    [int]$ApiPort = 8000,
    [int]$WebPort = 3000,
    [switch]$Rebuild,
    [switch]$NoBrowser
)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Web = Join-Path $Root "web"
$ApiUrl = "http://127.0.0.1:$ApiPort"
$WebUrl = "http://127.0.0.1:$WebPort"

function Find-Python {
    $ErrorActionPreference = "Continue"   # a failed import writes to stderr; that is an answer, not an error
    $candidates = @($Python, (Join-Path $Root ".venv\Scripts\python.exe"), (Join-Path $Root "venv\Scripts\python.exe"), "python")
    foreach ($candidate in ($candidates | Where-Object { $_ })) {
        if (-not (Get-Command $candidate -ErrorAction SilentlyContinue)) { continue }
        & $candidate -c "import torch, transformers, fastapi, uvicorn" 2>$null
        if ($LASTEXITCODE -eq 0) { return (Get-Command $candidate).Source }
    }
    throw "No Python with torch, transformers and fastapi found. Pass -Python <path to python.exe>."
}

function Wait-Url([string]$Url, [System.Diagnostics.Process]$Process, [int]$Seconds) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        if ($Process.HasExited) { throw "$Url did not start (process exited with code $($Process.ExitCode))." }
        try { return Invoke-RestMethod $Url -TimeoutSec 2 } catch { Start-Sleep -Milliseconds 500 }
    }
    throw "$Url did not answer within $Seconds s."
}

# ---------------------------------------------------------------- checks
$required = @(
    "models\padaccheda\byt5\model.safetensors",
    "models\padaccheda\lstm_phase1_50k.pt",
    "models\padaccheda\lstm_random_50k.pt",
    "data\padaccheda\vocab.json",
    "data\padaccheda\lexicon.sqlite"
)
$missing = $required | Where-Object { -not (Test-Path (Join-Path $Root $_)) }
if ($missing) { throw "Missing (run 'dvc pull' once, online):`n  $($missing -join "`n  ")" }
if (-not (Test-Path (Join-Path $Web "node_modules\next"))) { throw "Run 'npm ci' in web\ once, online." }

$Python = Find-Python
$node = (Get-Command node -ErrorAction Stop).Source
& $Python -c "import torch; print('Models run on ' + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'the CPU (no CUDA GPU found)'))"

# ---------------------------------------------------------------- offline settings
$env:HF_HUB_OFFLINE = "1"             # transformers must not look for updates
$env:TRANSFORMERS_OFFLINE = "1"
$env:NEXT_TELEMETRY_DISABLED = "1"
$env:PADACCHEDA_RUNTIME = "torch"
$env:PADACCHEDA_ENABLED = "byt5,lstm-phase1,lstm-random"
$env:PADACCHEDA_ORIGINS = "http://localhost:$WebPort,$WebUrl"

# ---------------------------------------------------------------- build the web app for the local API
$buildId = Join-Path $Web ".next\BUILD_ID"
$stamp = Join-Path $Web ".next\local-api-url.txt"
$built = (Test-Path $buildId) -and (Test-Path $stamp) -and
         ((Get-Content $stamp -Raw).Trim() -eq "$ApiUrl $((Get-Content $buildId -Raw).Trim())")
if ($Rebuild -or -not $built) {
    Write-Host "Building the web app for $ApiUrl ..."
    $env:NEXT_PUBLIC_API_URL = $ApiUrl
    $env:NEXT_PUBLIC_BYT5_API_URL = ""     # ByT5 comes from the local API
    Push-Location $Web
    try { & $node "node_modules\next\dist\bin\next" build; if ($LASTEXITCODE) { throw "next build failed." } }
    finally { Pop-Location }
    Set-Content $stamp "$ApiUrl $((Get-Content $buildId -Raw).Trim())"
}

# ---------------------------------------------------------------- run
$api = $null; $site = $null
try {
    Write-Host "Starting the API on $ApiUrl (loading three models) ..."
    $api = Start-Process $Python -WorkingDirectory $Root -NoNewWindow -PassThru -ArgumentList `
        "-m", "uvicorn", "src.padaccheda.api:app", "--host", "127.0.0.1", "--port", $ApiPort
    $health = Wait-Url "$ApiUrl/health" $api 300
    Write-Host "API ready: $($health.models -join ', '); dictionary: $($health.lexicon)"

    $site = Start-Process $node -WorkingDirectory $Web -NoNewWindow -PassThru -ArgumentList `
        "node_modules\next\dist\bin\next", "start", "--port", $WebPort, "--hostname", "127.0.0.1"
    Wait-Url $WebUrl $site 60 | Out-Null
    Write-Host "Vakya is running at $WebUrl  (Ctrl+C to stop)"
    if (-not $NoBrowser) { Start-Process $WebUrl }

    while (-not $api.HasExited -and -not $site.HasExited) { Start-Sleep -Seconds 1 }
    Write-Warning "A server stopped; shutting down."
}
finally {
    foreach ($process in $api, $site) {
        if ($process -and -not $process.HasExited) { Stop-Process -Id $process.Id -Force }
    }
}
