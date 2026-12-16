<#
.SYNOPSIS
    Read and verify original Irodori/DACVAE files against a trusted models-lock.json.
.EXAMPLE
    .\tools\verify-models.ps1 -Models ..\reference\models -LockFile ..\reference\models-lock.json
.NOTES
    Reads ~5 GiB once, without rewriting model files. The default checks the
    four runtime files. Add -IncludeReadmes to verify both model cards.
    For schema maintenance, run tools/golden/schema.py --models <path> --verbose
    on the verified pair. Audit any changed dimensions against inference code
    before replacing MAIN_SCHEMA or CODEC_SCHEMA in crates/weights/src/lib.rs.
#>
[CmdletBinding()]
param(
    [string]$Models = $(if ($env:IRODORI_MODELS) { $env:IRODORI_MODELS } else { Join-Path $PSScriptRoot '..\models' }),
    [string]$LockFile,
    [switch]$IncludeReadmes
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$Root = (Get-Item -LiteralPath $Models).FullName
if (-not $LockFile) {
    $LockFile = Join-Path (Split-Path $Root -Parent) 'models-lock.json'
}
$Entries = Get-Content -LiteralPath $LockFile -Raw -Encoding UTF8 | ConvertFrom-Json
$Targets = [ordered]@{
    'Aratako/Irodori-TTS-v5-Small' = @('model.safetensors','tokenizer/tokenizer.json','tokenizer/tokenizer_config.json')
    'Aratako/Semantic-DACVAE-Japanese-32dim' = @('weights.pth')
}
foreach ($Repo in $Targets.Keys) {
    $Folder = Join-Path $Root ($Repo.Split('/')[1])
    $Paths = $Targets[$Repo]
    if ($IncludeReadmes) { $Paths = $Paths + 'README.md' }
    foreach ($Relative in $Paths) {
        # Never interpret a user-supplied lock entry as a filesystem path.
        $Records = @($Entries | Where-Object { $_.repo -ceq $Repo -and $_.path -ceq $Relative })
        if ($Records.Count -ne 1) { throw "Expected one lock entry for $Repo/$Relative" }
        $Record = $Records[0]
        $File = Get-Item -LiteralPath (Join-Path $Folder $Relative)
        if ($File.Length -ne [long]$Record.size) { throw "Incorrect size for $Repo/$Relative" }
        $Digest = (Get-FileHash -LiteralPath $File.FullName -Algorithm SHA256).Hash
        if ($Digest -ine $Record.sha256) { throw "SHA256 mismatch for $Repo/$Relative" }
        Write-Output "OK $Digest  $Repo/$Relative"
    }
}
