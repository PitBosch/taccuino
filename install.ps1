<#
Taccuino installer for Windows: per-user, no administrator rights, no git, no compiler.

  powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/PitBosch/taccuino/master/install.ps1 | iex"

Options. Through the one-liner use environment variables; to pass parameters instead:
  & ([scriptblock]::Create((irm https://raw.githubusercontent.com/PitBosch/taccuino/master/install.ps1))) -Ref v0.2.0 -NoService

  -Ref REF        TACCUINO_REF=REF        branch, tag or commit to install (default: master)
  -NoService      TACCUINO_NO_SERVICE=1   do not register the scheduled task that starts Taccuino at login
  -NoDownload     TACCUINO_NO_DOWNLOAD=1  do not download the Parakeet library and model now
  -Whisper        TACCUINO_WHISPER=1      also install OpenVINO (Whisper on Intel GPU/NPU, several hundred MB)
  -Uninstall                              remove the task, the program and the ffmpeg copy (data and notes are kept)
  -Source URL     TACCUINO_SOURCE=URL     install from this archive instead of GitHub (testing)
  -Repo owner/name TACCUINO_REPO=...      install from a fork (default: PitBosch/taccuino)
Running it again upgrades.
#>
param(
    [string]$Ref = $(if ($env:TACCUINO_REF) { $env:TACCUINO_REF } else { 'master' }),
    [switch]$NoService = [bool]$env:TACCUINO_NO_SERVICE,
    [switch]$NoDownload = [bool]$env:TACCUINO_NO_DOWNLOAD,
    [switch]$Whisper = [bool]$env:TACCUINO_WHISPER,
    [switch]$Uninstall,
    [string]$Source = $env:TACCUINO_SOURCE,
    [string]$Repo = $(if ($env:TACCUINO_REPO) { $env:TACCUINO_REPO } else { 'PitBosch/taccuino' })
)

function Install-Taccuino {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'   # the progress bar makes Invoke-WebRequest very slow on PowerShell 5.1
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    try {  # corporate proxies: use the Windows proxy settings and the user's own credentials
        [Net.WebRequest]::DefaultWebProxy.Credentials = [Net.CredentialCache]::DefaultNetworkCredentials
    } catch { }
    if (-not $env:UV_NATIVE_TLS) { $env:UV_NATIVE_TLS = '1' }   # uv trusts the Windows certificate store (TLS-inspecting proxies)

    function Say($m) { Write-Host "==> $m" -ForegroundColor Cyan }
    function Run-Native([string]$exe, [string[]]$arguments) {
        & $exe @arguments
        if ($LASTEXITCODE -ne 0) { throw "$exe $($arguments -join ' ') failed (exit code $LASTEXITCODE)" }
    }
    function Add-ToSessionPath($dir) {
        if (($env:Path -split ';') -notcontains $dir) { $env:Path = "$dir;$env:Path" }
    }

    $local = if ($env:LOCALAPPDATA) { $env:LOCALAPPDATA } else { Join-Path $HOME 'AppData\Local' }
    $ffDir = Join-Path $local 'taccuino\ffmpeg'
    $uvBin = Join-Path $HOME '.local\bin'
    Add-ToSessionPath $uvBin

    # --- uv (per-user, from the official installer) ------------------------------------------------------------
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        if ($Uninstall) { Say 'uv is not installed: nothing to remove'; return }
        Say 'Installing uv (per-user)'
        Run-Native 'powershell' @('-NoProfile', '-ExecutionPolicy', 'ByPass', '-Command', 'irm https://astral.sh/uv/install.ps1 | iex')
        if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
            throw 'uv was installed but is not in PATH: open a new PowerShell and run this again'
        }
    }

    if ($Uninstall) {
        $bin = (& uv tool dir --bin).Trim()
        $exe = Join-Path $bin 'taccuino.exe'
        if (Test-Path $exe) {
            Say 'Stopping and removing the scheduled task'
            try { & $exe uninstall-service } catch { }
            Run-Native 'uv' @('tool', 'uninstall', 'taccuino')
        } else { Say 'Taccuino is not installed as a uv tool: nothing to remove' }
        if (Test-Path $ffDir) { Say "Removing $ffDir"; Remove-Item -Recurse -Force $ffDir }
        Say "Your data (models, meetings, config) is still in $local\taccuino and your notes in Documents\Taccuino;"
        Say 'delete them by hand if you want. uv and the PYTHONUTF8 user variable were left in place.'
        return
    }

    # --- ffmpeg: a portable copy from BtbN/FFmpeg-Builds (LGPL build), only if the system has none ----------------------
    $haveFf = (Get-Command ffmpeg -ErrorAction SilentlyContinue) -and (Get-Command ffprobe -ErrorAction SilentlyContinue)
    $haveBundled = (Test-Path (Join-Path $ffDir 'ffmpeg.exe')) -and (Test-Path (Join-Path $ffDir 'ffprobe.exe'))
    if ($haveFf) {
        Say 'ffmpeg found in PATH'
    } elseif ($haveBundled) {
        Say "ffmpeg already installed in $ffDir"
    } else {
        $base = 'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest'
        Say 'Downloading ffmpeg (portable, from github.com/BtbN/FFmpeg-Builds)'
        $raw = (Invoke-WebRequest -UseBasicParsing "$base/checksums.sha256").Content
        if ($raw -is [byte[]]) { $raw = [Text.Encoding]::UTF8.GetString($raw) }   # served as octet-stream
        $sums = $raw -split "`r?`n" | Where-Object { $_ }
        $rows = $sums | ForEach-Object { $p = $_ -split '\s+', 2; [pscustomobject]@{ Hash = $p[0]; Name = $p[1].TrimStart('*').Trim() } }
        # newest release-branch build (ffmpeg-nX.Y-latest-win64-lgpl-X.Y.zip), else the master build
        $pick = $rows | Where-Object { $_.Name -match '^ffmpeg-n(\d+)\.(\d+)-latest-win64-lgpl-\d+\.\d+\.zip$' } |
            Sort-Object { $v = [regex]::Match($_.Name, '^ffmpeg-n(\d+)\.(\d+)-'); [int]$v.Groups[1].Value * 1000 + [int]$v.Groups[2].Value } -Descending |
            Select-Object -First 1
        if (-not $pick) { $pick = $rows | Where-Object { $_.Name -eq 'ffmpeg-master-latest-win64-lgpl.zip' } | Select-Object -First 1 }
        if (-not $pick) { throw 'no ffmpeg build found in the BtbN checksum list' }
        $tmp = Join-Path ([IO.Path]::GetTempPath()) ("taccuino-ffmpeg-" + [guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $tmp | Out-Null
        try {
            $zip = Join-Path $tmp $pick.Name
            Invoke-WebRequest -UseBasicParsing "$base/$($pick.Name)" -OutFile $zip
            $got = (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower()
            if ($got -ne $pick.Hash.ToLower()) { throw "ffmpeg checksum mismatch (expected $($pick.Hash), got $got): not installed" }
            Say "ffmpeg checksum verified ($($pick.Name))"
            Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $tmp 'x') -Force
            $bin = Get-ChildItem -Path (Join-Path $tmp 'x') -Recurse -Filter ffmpeg.exe | Select-Object -First 1
            if (-not $bin) { throw 'ffmpeg.exe not found in the downloaded archive' }
            New-Item -ItemType Directory -Path $ffDir -Force | Out-Null
            foreach ($f in 'ffmpeg.exe', 'ffprobe.exe') { Copy-Item (Join-Path $bin.DirectoryName $f) $ffDir -Force }
            $lic = Get-ChildItem -Path (Join-Path $tmp 'x') -Recurse -Filter 'LICENSE*' | Select-Object -First 1
            if ($lic) { Copy-Item $lic.FullName (Join-Path $ffDir 'LICENSE.txt') -Force }
        } finally { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue }
        Say "ffmpeg installed in $ffDir (Taccuino looks there; your PATH is not changed)"
    }

    # --- UTF-8 for Python, for this user ------------------------------------------------------------------------
    [Environment]::SetEnvironmentVariable('PYTHONUTF8', '1', 'User')
    $env:PYTHONUTF8 = '1'

    # --- Taccuino, from a GitHub source archive (no git needed) --------------------------------------------------
    $spec = if ($Whisper) { 'taccuino[whisper]' } else { 'taccuino' }
    $url = if ($Source) { $Source } else { "https://github.com/$Repo/archive/$Ref.zip" }
    Say "Installing Taccuino ($Ref) with its own Python 3.12"
    Run-Native 'uv' @('tool', 'install', '--force', '--refresh', '--python', '3.12', "$spec @ $url")
    $exe = Join-Path (& uv tool dir --bin).Trim() 'taccuino.exe'
    if (-not (Test-Path $exe)) { throw "taccuino was not installed where expected ($exe)" }
    # make `taccuino` available in new terminals (adds uv's tool folder to the user PATH if missing)
    try { & uv tool update-shell 2>$null | Out-Null } catch { }

    $setupArgs = @('setup', '--yes')
    if (-not $NoDownload) { $setupArgs += '--download' }
    if (-not $NoService) { $setupArgs += '--service' }
    Say "Running: taccuino $($setupArgs -join ' ')"
    Run-Native $exe $setupArgs

    Write-Host @"

Taccuino is installed.

Next steps:
  1. Claude Code must be installed and logged in (notes are written through it): claude -p "hello"
  2. Open a NEW PowerShell, then check everything:  taccuino doctor
  3. Try it:  taccuino start "test"   (speak a minute)   taccuino stop
  4. Upgrade later: run the same install command again
  5. Remove:  & ([scriptblock]::Create((irm https://raw.githubusercontent.com/$Repo/$Ref/install.ps1))) -Uninstall
"@
}

try {
    Install-Taccuino
} catch {
    Write-Host "error: $($_.Exception.Message)" -ForegroundColor Red
    throw
}
