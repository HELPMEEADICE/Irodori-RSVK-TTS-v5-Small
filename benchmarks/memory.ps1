<#
  Summarize application counters in completed Rust stress logs. Peak counters
  belong to the process, including warmup and any earlier standard lengths.
  Driver samples are from the end of each request, not a high-water mark.
#>
param([Parameter(Mandatory=$true)][string]$Out)
$ErrorActionPreference='Stop'
function ConvertTo-MiB([double]$Bytes) { [math]::Round($Bytes / 1MB, 3) }
foreach($file in Get-ChildItem -LiteralPath $Out -Filter '*.jsonl' | Sort-Object Name) {
    if ($file.BaseName -notmatch '^(cuda|vulkan)-(long|standard|reference|mixed|variable)$') {continue}
    $engine=$Matches[1]
    $scenario=$Matches[2]
    $records=@(Get-Content -LiteralPath $file.FullName | ConvertFrom-Json)
    if(!$records.Count -or !$records[-1].runs) {throw "Incomplete $($file.Name)"}
    $rows=@($records|Where-Object {$null -ne $_.warmup})
    $runs=@($rows|Where-Object {!$_.warmup})
    if(!$runs.Count -or $runs.Count -ne ($records | Measure-Object -Property runs -Sum).Sum) {
        throw "Run count mismatch in $($file.Name)"
    }
    foreach($record in $rows) {
        if($record.backend -ne $engine -or $record.last.diagnostic -or
            $record.last.samples -ne ($record.seconds * 48000) -or
            $record.last.d2h -lt 4 * $record.last.samples) {
            throw "Unexpected production readback in $($file.Name)"
        }
    }
    $first=$rows[0]
    $last=$rows[-1]
    $miss=@($rows|Where-Object {!$_.last.reference_hit})
    $hits=@($rows|Where-Object {$_.last.reference_hit})
    if ($scenario -eq 'reference' -and ($miss.Count -ne 1 -or $first.last.reference_hit)) {
        throw "Expected one initial cache miss in $($file.Name)"
    }
    [pscustomobject][ordered]@{
        engine=$engine; scenario=$scenario; warmup_and_runs=$rows.Count; measured=$runs.Count
        setup_ms=[math]::Round($first.setup_ms,3)
        first_ms=[math]::Round($first.last.total_ms,3)
        first_h2d_bytes=$first.last.h2d
        first_allocations=$first.last.allocations
        measured_samples=($runs.last.samples | Measure-Object -Sum).Sum
        measured_h2d_bytes=($runs.last.h2d|Measure-Object -Sum).Sum
        measured_d2h_bytes=($runs.last.d2h|Measure-Object -Sum).Sum
        measured_allocations=($runs.last.allocations|Measure-Object -Sum).Sum
        last_active_mib=ConvertTo-MiB $last.memory.active
        peak_active_mib=ConvertTo-MiB $last.memory.peak
        peak_reserved_mib=ConvertTo-MiB $last.memory.reserved_peak
        peak_decode_extra_mib=ConvertTo-MiB $last.memory.decode_scratch_peak
        retries=$last.memory.retries
        cache_hits=if($scenario -eq 'reference'){$hits.Count}
        cache_misses=if($scenario -eq 'reference'){$miss.Count}
        warm_cache_prepare_mean_ms=if($hits.Count){[math]::Round(($hits.last.prepare_ms|Measure-Object -Average).Average,3)}
    }
}
