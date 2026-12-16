<#
.SYNOPSIS
    Capture, replay and check the same 40-step noise on each backend, sequentially.
.EXAMPLE
    .\tools\golden\compare-suite.ps1 -Reference ..\Irodori-TTS-v5-Small-API -Backend cuda -Cases fp32,tag
.EXAMPLE
    .\tools\golden\compare-suite.ps1 -Reference ..\Irodori-TTS-v5-Small-API -Backend vulkan -ReuseOnly
.NOTES
    The default reuses validated captures and generates missing cases. -Refresh
    forces recapture. -ReuseOnly never invokes PyTorch. -Plan only prints
    the commands. -Replay also checks the untraced graph and tiled decoder.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Reference,
    [ValidateSet('cuda','vulkan','both')][string]$Backend = 'both',
    [ValidateSet('fp32','bf16','ref','tag','caption','continuation','sway','alternating','rescale','kv')]
    [string[]]$Cases = @('fp32','bf16','ref','tag','caption','continuation','sway','alternating','rescale','kv'),
    [string]$Exe = (Join-Path $PSScriptRoot '..\..\target\release\irodori.exe'),
    [string]$Out = (Join-Path $PSScriptRoot '..\..\golden\suite'),
    [string]$Python,
    [switch]$Refresh,
    [switch]$ReuseOnly,
    [switch]$Replay,
    [switch]$Plan
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if (-not $Python) { $Python = Join-Path $Reference 'build_venv\python.exe' }
$CommandArgs = @('-B','-X','utf8',(Join-Path $PSScriptRoot 'suite.py'),
                 '--reference',$Reference,'--exe',$Exe,'--out',$Out,
                 '--backend',$Backend,'--cases') + $Cases
if ($Refresh) { $CommandArgs += '--refresh' }
if ($ReuseOnly) { $CommandArgs += '--reuse-only' }
if ($Replay) { $CommandArgs += '--replay' }
if ($Plan) { $CommandArgs += '--plan' }
& $Python @CommandArgs
if ($LASTEXITCODE -ne 0) { throw "Golden suite failed with exit code $LASTEXITCODE" }
