<#
    Compare two fixed release binaries on the same GPU. The verified runs
    are diagnostic only. Use stress.ps1 for performance measurements.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Baseline,
    [Parameter(Mandatory)][string]$Exe,
    [Parameter(Mandatory)][string]$Voice,
    [Parameter(Mandatory)][string]$Out
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Out) { throw 'Choose a fresh output directory' }
New-Item -ItemType Directory -Path $Out | Out-Null
$long = (Get-Content "$PSScriptRoot/long.txt" -Encoding utf8 -Raw).Trim()
$builds = [ordered]@{ baseline=$Baseline; candidate=$Exe }
$hashes = @{}
foreach ($key in $builds.Keys) {
    $hashes[$key] = (Get-FileHash -LiteralPath $builds[$key]).Hash
}
$hashes.voice = (Get-FileHash -LiteralPath $Voice).Hash
$hashes | ConvertTo-Json | Set-Content "$Out/inputs.json" -Encoding utf8
$report = foreach ($scene in 'standard','long','reference-long') {
    $durations = @(1,2,3,4,5,6,10,20,30,45,60,1)
    $extra = @()
    if ($scene -ne 'standard') {
        $durations = @(60)
        $extra = @('--text',$long)
        if ($scene -eq 'reference-long') { $extra += @('--reference-audio',$Voice) }
    }
    $logs = @{}
    foreach ($key in $builds.Keys) {
        $file = "$Out/$scene-$key.jsonl"
        $program = $builds[$key]
        if ((Get-FileHash -LiteralPath $program).Hash -ne $hashes[$key]) { throw "Changed binary $key" }
        & $program benchmark --backend vulkan --decoder-math fp32 --seed 42 --mixed --seconds ($durations -join ',') --warmup 0 --runs $durations.Count --budget-mib 6144 --verify-hashes @extra > $file
        if ($LASTEXITCODE) { throw "Replay failed for $file" }
        $logs[$key] = @(Get-Content -LiteralPath $file | ConvertFrom-Json | Where-Object last)
        if ($logs[$key].Count -ne $durations.Count) { throw "Incomplete replay $file" }
    }
    for ($i=0; $i -lt $durations.Count; $i++) {
        $a = $logs.baseline[$i]
        $b = $logs.candidate[$i]
        foreach ($row in $a,$b) {
            if ($row.backend -ne 'vulkan' -or $row.dtype -ne 'bf16' -or $row.codec_math -ne 'fp32' -or
                $row.decoder_tf32_scope -ne 'off' -or $row.last.steps -ne 40 -or $row.last.seed -ne 42+$i -or
                $row.sample_rate -ne 48000 -or $row.last.samples -ne 48000*$durations[$i] -or
                $row.fp32_sha256 -notmatch '^[a-f0-9]{64}$' -or $row.wav_sha256 -notmatch '^[a-f0-9]{64}$') {
                throw "Unexpected metadata $scene/$i"
            }
        }
        if ($a.fp32_sha256 -ne $b.fp32_sha256 -or $a.wav_sha256 -ne $b.wav_sha256) {
            throw "Waveform changed at $scene/$i"
        }
        [pscustomobject]@{scene=$scene; seconds=$durations[$i]; seed=$a.last.seed; samples=$a.last.samples
            fp32_sha256=$a.fp32_sha256; wav_sha256=$a.wav_sha256}
    }
}
$report | Export-Csv "$Out/matches.csv"
Write-Output "Matched $($report.Count) Vulkan waveforms and PCM files"
