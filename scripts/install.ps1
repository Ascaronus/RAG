#Requires -Version 5.1
<#
.SYNOPSIS
    Installs and starts the RAG stack on Windows (PowerShell + Docker Desktop).
.DESCRIPTION
    Checks Docker and the compose plugin, creates .env from .env.example with
    generated secrets (QDRANT_API_KEY, RAG_API_KEYS, RAG_WEB_SESSION_SECRET),
    builds and starts the stack with docker compose.
    Panel accounts are NOT created here - see the final instructions.
.EXAMPLE
    .\install.ps1
    .\install.ps1 -Dir C:\src\RAG -NoBuild
#>
[CmdletBinding()]
param(
    # Directory containing docker-compose.yml (default: current directory).
    [string]$Dir = (Get-Location).Path,
    # Env file to create/use (default: <Dir>\.env).
    [string]$EnvFile = "",
    # Skip image build, run "docker compose up -d" only.
    [switch]$NoBuild
)

$ErrorActionPreference = "Stop"

function Write-Err([string]$Message) {
    Write-Host "error: $Message" -ForegroundColor Red
}

# Hex string of 2*$Bytes characters from a cryptographically secure RNG.
function New-HexString([int]$Bytes) {
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try {
        $buffer = New-Object byte[] $Bytes
        $rng.GetBytes($buffer)
    }
    finally {
        $rng.Dispose()
    }
    return -join ($buffer | ForEach-Object { $_.ToString("x2") })
}

# Run a native command without letting stderr lines trip $ErrorActionPreference.
function Invoke-Native {
    param([string]$Exe, [string[]]$Arguments)
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $output = & $Exe @Arguments 2>&1
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    return [pscustomobject]@{ ExitCode = $code; Output = $output }
}

# --- environment checks -------------------------------------------------------

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Err "docker not found. Install Docker Desktop: https://www.docker.com/products/docker-desktop/"
    exit 1
}

$ver = Invoke-Native -Exe docker -Arguments @("--version")
if ($ver.ExitCode -ne 0) {
    Write-Err "docker --version failed (exit $($ver.ExitCode))."
    exit 1
}
Write-Host ($ver.Output | Select-Object -First 1)

$info = Invoke-Native -Exe docker -Arguments @("info")
if ($info.ExitCode -ne 0) {
    Write-Err "docker daemon is not answering (docker info failed). Start Docker Desktop and wait for it to be running."
    exit 1
}

$compose = Invoke-Native -Exe docker -Arguments @("compose", "version")
if ($compose.ExitCode -ne 0) {
    Write-Err "docker compose plugin not found. Update Docker Desktop or install the compose plugin: https://docs.docker.com/compose/install/"
    exit 1
}

if (-not (Test-Path (Join-Path $Dir "docker-compose.yml"))) {
    Write-Err "docker-compose.yml not found in '$Dir'. Run from the repository root or pass -Dir <path to repository root>."
    exit 1
}
if (-not (Test-Path (Join-Path $Dir ".env.example"))) {
    Write-Err ".env.example not found in '$Dir' - this does not look like the RAG repository root."
    exit 1
}

# --- .env with generated secrets ----------------------------------------------

if (-not $EnvFile) {
    $EnvFile = Join-Path $Dir ".env"
}

if (Test-Path $EnvFile) {
    Write-Host "note: '$EnvFile' already exists - keeping it as is (not overwriting)."
}
else {
    Copy-Item (Join-Path $Dir ".env.example") $EnvFile

    # Generate secrets; replace only empty values and "please-change-me" placeholders.
    $secrets = [ordered]@{
        QDRANT_API_KEY         = New-HexString 24   # 48 hex chars
        RAG_API_KEYS           = New-HexString 24   # 48 hex chars
        RAG_WEB_SESSION_SECRET = New-HexString 32   # 64 hex chars
    }
    $updated = foreach ($line in (Get-Content $EnvFile)) {
        foreach ($key in $secrets.Keys) {
            if ($line -match "^$key=(please-change-me.*)?$") {
                $line = "$key=$($secrets[$key])"
                break
            }
        }
        $line
    }
    Set-Content -Path $EnvFile -Value $updated -Encoding ASCII
    Write-Host "created '$EnvFile' from .env.example"
    Write-Host "generated QDRANT_API_KEY, RAG_API_KEYS, RAG_WEB_SESSION_SECRET"
}

if ($EnvFile -ne (Join-Path $Dir ".env")) {
    Write-Warning "the stack reads variables from '$(Join-Path $Dir '.env') (env_file in docker-compose.yml)."
    Write-Warning "your -EnvFile is '$EnvFile'; copy or link it to '$(Join-Path $Dir '.env')' before starting, or re-run without -EnvFile."
}

# --- build and start -----------------------------------------------------------

Push-Location $Dir
try {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    if ($NoBuild) {
        Write-Host "starting the stack (no build)..."
        docker compose up -d
    }
    else {
        Write-Host "building and starting the stack..."
        docker compose up -d --build
    }
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    if ($code -ne 0) {
        Write-Err "docker compose up failed (exit $code)."
        exit $code
    }
}
finally {
    Pop-Location
}

# Best-effort wait for the API to become healthy.
Write-Host "waiting for the API to become healthy..."
$healthy = $false
for ($i = 1; $i -le 30; $i++) {
    try {
        Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:8080/health" -TimeoutSec 3 -ErrorAction Stop | Out-Null
        $healthy = $true
        break
    }
    catch {
        Start-Sleep -Seconds 2
    }
}
if ($healthy) {
    Write-Host "API is healthy: http://127.0.0.1:8080/health"
}
else {
    Write-Host "warning: API did not answer within 60s; check: docker compose logs api" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Installation finished."
Write-Host ""
Write-Host "  .env file:    $EnvFile"
Write-Host "  Web panel:    http://127.0.0.1:8082"
Write-Host "  API health:   http://127.0.0.1:8080/health"
Write-Host ""
Write-Host "Next steps:"
Write-Host "  1. Fill in RAG_REPOS (owner/repo:branch, comma-separated) and optional"
Write-Host "     connectors (GITHUB_TOKEN, YOUTRACK_*, KIWI_*, RAG_WEB_*) in the .env,"
Write-Host "     then apply: docker compose up -d"
Write-Host "  2. Create a panel account (the installer does NOT create one):"
Write-Host "       docker compose exec web python -m rag.web.tools <password>"
Write-Host "     Paste the printed pbkdf2_sha256 hash into RAG_WEB_USERS in .env, e.g.:"
Write-Host '       RAG_WEB_USERS=''{"admin": {"password_hash": "...", "role": "manage", "sensitive": true}}'''
Write-Host "     Keep the JSON in single quotes (compose interpolates dollar signs in"
Write-Host "     env files), then restart the panel: docker compose up -d web"
Write-Host "  3. To expose the panel/MCP beyond loopback, set RAG_BIND_IP in .env."
