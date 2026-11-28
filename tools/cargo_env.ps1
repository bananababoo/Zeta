# Configures Cargo environment variables so the main checkout and every git worktree share 1 warm
# build cache instead of creating multi-gigabyte per-worktree target/ folders.
# Dot-source from PowerShell scripts or shells:  . (Join-Path $PSScriptRoot 'cargo_env.ps1')
#
# Resolution order for CARGO_TARGET_DIR:
#   1. Preserve any caller-provided $env:CARGO_TARGET_DIR when already set.
#   2. Resolve <common_root>/target dynamically via `git rev-parse --path-format=absolute --git-common-dir`
#      (falling back to reading the worktree .git pointer when git cannot read an out-of-sandbox common dir)
#      and use it when writable.
#   3. Fall back to $env:TEMP\zeta-cargo-target when a sandboxed git worktree denies writes to
#      <common_root>/target, so all sandboxed worktrees on the machine still share 1 cache folder.
# Also defaults CARGO_BUILD_JOBS to 4 when unset and locates cargo when ~/.cargo/bin is not on PATH.

$cargoEnvRepo = Split-Path $PSScriptRoot -Parent

function Resolve-ZetaCommonTargetDir {
    param([string]$RepoPath)
    $commonGitDir = $null
    $gitExe = (Get-Command git -ErrorAction SilentlyContinue).Source
    if ($gitExe) {
        $revParse = & $gitExe -C $RepoPath rev-parse --path-format=absolute --git-common-dir 2>$null
        if ($LASTEXITCODE -eq 0 -and $revParse) {
            $commonGitDir = ("$revParse" -split "`r?`n")[0].Trim()
        }
    }
    if (-not $commonGitDir) {
        $dotGitPath = Join-Path $RepoPath '.git'
        if (Test-Path -LiteralPath $dotGitPath -PathType Container) {
            $commonGitDir = $dotGitPath
        } elseif (Test-Path -LiteralPath $dotGitPath -PathType Leaf) {
            $rawDotGit = Get-Content -LiteralPath $dotGitPath -Raw -ErrorAction SilentlyContinue
            if ($rawDotGit -match '(?m)^gitdir:\s*(.+?)\s*$') {
                $worktreeGitDir = $Matches[1].Trim()
                if (-not [IO.Path]::IsPathRooted($worktreeGitDir)) {
                    $worktreeGitDir = Join-Path $RepoPath $worktreeGitDir
                }
                $worktreeGitDir = [IO.Path]::GetFullPath($worktreeGitDir)
                if ($worktreeGitDir -match '^(.+?)[\\/]\.git[\\/]worktrees[\\/][^\\/]+[\\/]?$') {
                    $commonGitDir = Join-Path $Matches[1] '.git'
                }
            }
        }
    }
    if ($commonGitDir) {
        $commonRoot = Split-Path $commonGitDir -Parent
        if ($commonRoot) {
            return [IO.Path]::GetFullPath((Join-Path $commonRoot 'target'))
        }
    }
    return [IO.Path]::GetFullPath((Join-Path $RepoPath 'target'))
}

function Test-ZetaCargoTargetWritable {
    param([string]$TargetPath)
    if (-not $TargetPath) { return $false }
    $probeFile = Join-Path $TargetPath (".cargo-target-probe-$PID-" + [guid]::NewGuid().ToString('N'))
    try {
        [IO.Directory]::CreateDirectory($TargetPath) | Out-Null
        [IO.File]::WriteAllText($probeFile, '')
        [IO.File]::Delete($probeFile)
        return $true
    } catch {
        try { [IO.File]::Delete($probeFile) } catch {}
        return $false
    }
}

if (-not $env:CARGO_BUILD_JOBS) {
    $env:CARGO_BUILD_JOBS = '4'
}

if (-not ($env:CARGO_TARGET_DIR -and $env:CARGO_TARGET_DIR.Trim().Length -gt 0)) {
    $commonTargetDir = Resolve-ZetaCommonTargetDir -RepoPath $cargoEnvRepo
    if (Test-ZetaCargoTargetWritable -TargetPath $commonTargetDir) {
        $env:CARGO_TARGET_DIR = $commonTargetDir
    } else {
        $tempBase = if ($env:TEMP) { $env:TEMP } elseif ($env:TMPDIR) { $env:TMPDIR } else { [IO.Path]::GetTempPath() }
        $fallbackTargetDir = [IO.Path]::GetFullPath((Join-Path $tempBase 'zeta-cargo-target'))
        New-Item -ItemType Directory -Force -Path $fallbackTargetDir -ErrorAction Stop | Out-Null
        $env:CARGO_TARGET_DIR = $fallbackTargetDir
    }
}

Write-Host "Using shared CARGO_TARGET_DIR: $env:CARGO_TARGET_DIR (CARGO_BUILD_JOBS=$env:CARGO_BUILD_JOBS)"

# rustup installs cargo outside PATH on some machines, so fall back to the default install folder.
if (-not $cargo) {
    $cargo = (Get-Command cargo -ErrorAction SilentlyContinue).Source
    if (-not $cargo) {
        $homeDir = if ($env:USERPROFILE) { $env:USERPROFILE } else { $HOME }
        $cargoExe = if ($env:OS -eq 'Windows_NT') { 'cargo.exe' } else { 'cargo' }
        if ($homeDir) {
            $cargo = Join-Path $homeDir (Join-Path '.cargo' (Join-Path 'bin' $cargoExe))
        }
    }
}
