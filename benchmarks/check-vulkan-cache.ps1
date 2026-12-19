<#
  Diagnostic for the RTX 5080 Laptop reference schedule. Compare production
  digests across layout changes, and check the candidate's graph separately.
  Use the same 2 s reference as the RF11 mixed case. Do not time these runs.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Base,
    [Parameter(Mandatory)][string]$Exe,
    [Parameter(Mandatory)][string]$Voice,
    [Parameter(Mandatory)][string]$Out,
    [string]$Models=$env:IRODORI_MODELS
)
$ErrorActionPreference='Stop'
if (!$Models) { $Models='models' }
if (Test-Path -LiteralPath $Out) { throw 'Choose a new output directory' }
if (Get-ChildItem Env:IRO_*) { throw 'Use a clean process without IRO_* overrides' }
$programs=[ordered]@{base=(Resolve-Path -LiteralPath $Base).Path;candidate=(Resolve-Path -LiteralPath $Exe).Path}
$orders=[ordered]@{forward=@(1,2,3,4,5);reverse=@(5,4,3,2,1)}
$hashes=@{voice=(Get-FileHash -LiteralPath $Voice).Hash}
foreach ($id in $programs.Keys) { $hashes[$id]=(Get-FileHash -LiteralPath $programs[$id]).Hash }
New-Item -Path $Out -ItemType Directory | Out-Null
$hashes | ConvertTo-Json | Set-Content "$Out/inputs.json"
function Confirm-Graph([string]$Path) {
    $log=Get-Content -LiteralPath $Path -Raw
    if ($log -match '(?m)^vk_node weight_repack') { throw "Captured weight repack in $Path" }
    if ($log -notmatch '(?m)^vk_op weight_repack_204800 count=60 ' -or
        $log -notmatch '(?m)^vk_op weight_repack_588800 count=36 ') { throw "Unexpected repack counts in $Path" }
    if ($log -notmatch '(?m)^vk_profile .* captures=10 .* replays=185 .* failed=false') {
        throw "Unexpected capture or replay count in $Path"
    }
}
$rows=foreach ($order in $orders.Keys) {
    $seconds=$orders[$order]
    $original=$null
    foreach ($id in $programs.Keys) {
        $dest="$Out/$order-$id"
        $binary=$programs[$id]
        if ($id -eq 'candidate') {
            $env:IRO_VULKAN_TIMESTAMPS='nodes'
            $env:IRO_VULKAN_GRAPH_STATS='1'
        }
        try {
            $options=@('--models',$Models,'--backend','vulkan','--dtype','bf16','--decoder-math','auto',
                       '--seconds',($seconds -join ','),'--mixed','--seed','42','--reference-audio',$Voice,
                       '--warmup','0','--runs','5','--budget-mib','6144','--verify-hashes')
            & $binary benchmark @options > "$dest.jsonl" 2> "$dest.log"
            if ($LASTEXITCODE) { throw "Benchmark failed for $dest" }
        } finally {
            $env:IRO_VULKAN_TIMESTAMPS=$null
            $env:IRO_VULKAN_GRAPH_STATS=$null
        }
        if ((Get-FileHash -LiteralPath $binary).Hash -ne $hashes[$id] -or
            (Get-FileHash -LiteralPath $Voice).Hash -ne $hashes.voice) { throw "Inputs changed for $dest" }
        $records=@(Get-Content "$dest.jsonl" | ConvertFrom-Json | Where-Object last)
        if ($records.Count -ne $seconds.Count) { throw "Missing request in $dest" }
        for ($i=0;$i -lt $seconds.Count;$i++) {
            $r=$records[$i]
            if ($r.status -ne 'ok' -or $r.backend -ne 'vulkan' -or $r.codec -ne 'fp32' -or
                $r.codec_math -ne 'fp16_acc32' -or $r.decoder_tf32_scope -ne 'off' -or $r.dtype -ne 'bf16' -or
                $r.sample_rate -ne 48000 -or $r.last.samples -ne 48000*$seconds[$i] -or $r.last.steps -ne 40 -or
                $r.seconds -ne $seconds[$i] -or $r.last.seed -ne 42+$i) { throw "Unexpected request $dest/$i" }
            foreach ($field in 'fp32_sha256','wav_sha256') {
                if ($r.$field -notmatch '^[a-f0-9]{64}$' -or ($original -and $r.$field -ne $original[$i].$field)) {
                    throw "Invalid or mismatched $field for $dest/$i"
                }
            }
            if ($id -eq 'candidate' -and $i -gt 0 -and $r.last.h2d -ne 160) { throw "Extra upload for $dest/$i" }
            [pscustomobject]@{
                order=$order; build=$id; seconds=$seconds[$i]; seed=$r.last.seed; h2d_bytes=$r.last.h2d
                active=$r.memory.active; reserved=$r.memory.reserved; fp32_sha256=$r.fp32_sha256; wav_sha256=$r.wav_sha256
            }
        }
        if ($id -eq 'base') { $original=$records } else { Confirm-Graph "$dest.log" }
    }
}
$rows | Export-Csv "$Out/results.csv" -NoTypeInformation
'Verified 10 digest pairs, one-time repacks outside replay and 160-byte uploads after the first request.'
