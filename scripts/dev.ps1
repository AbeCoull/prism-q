# PowerShell 5.1 launcher for PRISM-Q local developer scripts.
#
# Locates Git Bash once and dispatches the Bash and PowerShell entry points in
# scripts/ without porting the Bash runners. No param() block is declared so
# flags forwarded to subcommands (such as -c, -f, -r, -h, or -Timed) never
# collide with PowerShell parameter binding.
#
# Usage:
#   .\scripts\dev.ps1 <command> [args...]
#
# Commands:
#   pre-pr        Run scripts/pre_pr.sh
#   bench-ab      Run scripts/bench_ab.sh
#   bench-ix      Run scripts/bench_interleave.sh
#   bench-smoke   Run scripts/bench_smoke.sh
#   test-gpu      Run scripts/test-gpu.ps1
#   test-mpi      Run scripts/test-mpi.ps1

$ErrorActionPreference = 'Stop'

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectDir = Split-Path -Parent $scriptDir

function Show-Usage {
    Write-Output "Usage: .\scripts\dev.ps1 <command> [args...]"
    Write-Output ""
    Write-Output "Commands:"
    Write-Output "  pre-pr        Run scripts/pre_pr.sh via Git Bash"
    Write-Output "  bench-ab      Run scripts/bench_ab.sh via Git Bash"
    Write-Output "  bench-ix      Run scripts/bench_interleave.sh via Git Bash"
    Write-Output "  bench-smoke   Run scripts/bench_smoke.sh via Git Bash"
    Write-Output "  test-gpu      Run scripts/test-gpu.ps1"
    Write-Output "  test-mpi      Run scripts/test-mpi.ps1"
}

function Resolve-GitBash {
    $candidates = @()
    if ($env:ProgramFiles) {
        $candidates += (Join-Path $env:ProgramFiles 'Git\bin\bash.exe')
        $candidates += (Join-Path $env:ProgramFiles 'Git\usr\bin\bash.exe')
    }
    $pf86 = ${env:ProgramFiles(x86)}
    if ($pf86) {
        $candidates += (Join-Path $pf86 'Git\bin\bash.exe')
        $candidates += (Join-Path $pf86 'Git\usr\bin\bash.exe')
    }
    if ($env:LOCALAPPDATA) {
        $candidates += (Join-Path $env:LOCALAPPDATA 'Programs\Git\bin\bash.exe')
        $candidates += (Join-Path $env:LOCALAPPDATA 'Programs\Git\usr\bin\bash.exe')
    }

    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf)) {
            return $candidate
        }
    }

    $gitCmd = Get-Command git.exe -ErrorAction SilentlyContinue
    if ($gitCmd -and $gitCmd.Source) {
        $gitRoot = Split-Path -Parent (Split-Path -Parent $gitCmd.Source)
        foreach ($rel in @('bin\bash.exe', 'usr\bin\bash.exe')) {
            $candidate = Join-Path $gitRoot $rel
            if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                return $candidate
            }
        }
    }

    $bashCmds = @(Get-Command bash.exe -All -ErrorAction SilentlyContinue)
    foreach ($cmd in $bashCmds) {
        $src = $cmd.Source
        if (-not $src) { continue }
        # Skip the WSL launcher stubs under System32, SysWOW64, and WindowsApps.
        if ($src -match '\\(System32|SysWOW64|WindowsApps)\\bash\.exe$') { continue }
        if (Test-Path -LiteralPath $src -PathType Leaf) {
            return $src
        }
    }

    throw "Git Bash (bash.exe) not found in standard Git for Windows locations or PATH."
}

function Invoke-BashScript {
    param(
        [string]$ScriptName,
        [object[]]$ForwardArgs
    )
    $bashExe = Resolve-GitBash
    $target = (Join-Path $scriptDir $ScriptName).Replace('\', '/')
    if ($ForwardArgs.Count -gt 0) {
        & $bashExe $target @ForwardArgs
    } else {
        & $bashExe $target
    }
    exit $LASTEXITCODE
}

function Invoke-PowerShellTarget {
    param(
        [string]$ScriptName,
        [object[]]$ForwardArgs
    )
    $target = Join-Path $scriptDir $ScriptName
    $cmdInfo = Get-Command $target
    $named = @{}
    $positional = @()

    for ($i = 0; $i -lt $ForwardArgs.Count; $i++) {
        $tok = $ForwardArgs[$i]
        if ($tok -is [string] -and $tok -match '^-([A-Za-z][A-Za-z0-9_]*)(?::(.*))?$') {
            $name = $Matches[1]
            $explicitVal = $Matches[2]
            $paramMeta = $null
            if ($cmdInfo.Parameters.ContainsKey($name)) {
                $paramMeta = $cmdInfo.Parameters[$name]
            } else {
                $matched = @($cmdInfo.Parameters.Keys | Where-Object { $_ -like "$name*" })
                if ($matched.Count -eq 1) {
                    $paramMeta = $cmdInfo.Parameters[$matched[0]]
                }
            }
            $isSwitch = ($null -ne $paramMeta) -and $paramMeta.SwitchParameter
            if ($null -ne $explicitVal -and $explicitVal -ne '') {
                if ($isSwitch) {
                    $named[$name] = ($explicitVal -notin @('false', '$false', '0'))
                } elseif ($null -ne $paramMeta -and $paramMeta.ParameterType.IsArray -and $explicitVal.Contains(',')) {
                    $named[$name] = $explicitVal -split ','
                } else {
                    $named[$name] = $explicitVal
                }
            } elseif ($isSwitch) {
                $named[$name] = $true
            } elseif ($i + 1 -lt $ForwardArgs.Count) {
                $val = $ForwardArgs[++$i]
                if ($null -ne $paramMeta -and $paramMeta.ParameterType.IsArray -and $val -is [string] -and $val.Contains(',')) {
                    $val = $val -split ','
                }
                $named[$name] = $val
            } else {
                $named[$name] = $true
            }
        } else {
            $positional += ,$tok
        }
    }

    Push-Location $projectDir
    try {
        & $target @named @positional
        if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    } finally {
        Pop-Location
    }
}

if ($args.Count -eq 0) {
    Show-Usage
    exit 0
}

$command = [string]$args[0]
$rest = if ($args.Count -gt 1) { @($args[1..($args.Count - 1)]) } else { @() }

switch ($command) {
    '-h'          { Show-Usage; exit 0 }
    '--help'      { Show-Usage; exit 0 }
    'help'        { Show-Usage; exit 0 }
    'pre-pr'      { Invoke-BashScript 'pre_pr.sh' $rest }
    'bench-ab'    { Invoke-BashScript 'bench_ab.sh' $rest }
    'bench-ix'    { Invoke-BashScript 'bench_interleave.sh' $rest }
    'bench-smoke' { Invoke-BashScript 'bench_smoke.sh' $rest }
    'test-gpu'    { Invoke-PowerShellTarget 'test-gpu.ps1' $rest }
    'test-mpi'    { Invoke-PowerShellTarget 'test-mpi.ps1' $rest }
    default {
        [Console]::Error.WriteLine("Error: unknown command '$command'.")
        Show-Usage
        exit 1
    }
}
