# OROCHI v0.2.3 — 1-Line Windows x86_64 Installer (Open Source C++17 + Vulkan 1.2 · 0% CUDA · 0% Python)
$ErrorActionPreference = "Stop"

$Ver = "v0.2.3"
$BinDir = if ($env:OROCHI_BIN_DIR) { $env:OROCHI_BIN_DIR } else { Join-Path $env:USERPROFILE ".local\bin" }
$Url = "https://github.com/1picassoai/orochi/releases/download/$Ver/orochi-$Ver-windows-x86_64.zip"

Write-Host "[OROCHI] Installing OROCHI $Ver (Windows x86_64 · Pure Vulkan 1.2 · 0% CUDA · 0% Python) to $BinDir\orochi.exe ..."
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("orochi-install-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

try {
    $ZipPath = Join-Path $TmpDir "orochi.zip"
    Invoke-WebRequest -Uri $Url -OutFile $ZipPath -UseBasicParsing
    Expand-Archive -Path $ZipPath -DestinationPath $TmpDir -Force
    Copy-Item -Path (Join-Path $TmpDir "orochi.exe") -Destination (Join-Path $BinDir "orochi.exe") -Force
} finally {
    Remove-Item -Path $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
}

# Add BinDir to User PATH if not already present
$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not $UserPath) { $UserPath = "" }
if (($UserPath -split ";") -notcontains $BinDir) {
    $NewPath = if ($UserPath) { "$UserPath;$BinDir" } else { $BinDir }
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
    $env:Path = "$env:Path;$BinDir"
}

Write-Host ""
Write-Host "=================================================================="
Write-Host " OROCHI $Ver Installed Successfully (Windows x86_64)!"
Write-Host "=================================================================="
Write-Host " 1) Probe your GPU VRAM & real memory bandwidth (0.2s, 0% CUDA):"
Write-Host "    orochi probe"
Write-Host ""
Write-Host " 2) Run your existing local .gguf (or any Hugging Face safetensors repo):"
Write-Host "    orochi run .\Qwen3.5-35B-A3B-Q4_K_M.gguf --ctx 262144 --port 8080"
Write-Host "    orochi run Qwen/Qwen3.5-35B-A3B --ctx 262144 --port 8080"
Write-Host "    (Web UI + OpenAI API live on http://127.0.0.1:8080)"
Write-Host ""
Write-Host " Need help? Open an issue at https://github.com/1picassoai/orochi/issues"
Write-Host "=================================================================="
