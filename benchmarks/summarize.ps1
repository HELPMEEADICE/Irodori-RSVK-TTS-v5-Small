param([string]$Out='artifacts', [ValidateSet('auto','fp32','tf32','fp16_acc32')][string]$DecoderMath='auto')
$ErrorActionPreference='Stop'
function Get-Quantile($Values,$P) {
    if (!$Values.Count) { return $null }
    $sorted=@($Values|Sort-Object)
    if($P -eq .5){
        $hi=[int][math]::Floor($sorted.Count/2)
        $lo=[int][math]::Floor(($sorted.Count-1)/2)
        return [math]::Round(($sorted[$lo]+$sorted[$hi])/2,3)
    }
    $idx=[math]::Ceiling($P*$Values.Count)-1
    return [math]::Round($sorted[$idx],3)
}
function Get-PeakMiB($Values) {
    if(!$Values.Count){ return $null }
    return [math]::Round(($Values | Measure-Object -Maximum).Maximum / 1MB,2)
}
foreach($backend in 'python','cuda','vulkan','flash'){
  $expectedBackend=if($backend -eq 'flash'){'cuda'}else{$backend}
  foreach($case in 'standard','reference','long','short','mixed','variable'){
    $file=Join-Path $Out "$backend-$case.jsonl"
    if($case -eq 'standard' -and !(Test-Path $file)){
        $file=Join-Path $Out $(if($backend -eq 'python'){'python.jsonl'}else{"$backend-main.jsonl"})
    }
    if(!(Test-Path $file)){continue}
    $rows=@(Get-Content $file |ForEach-Object {$_|ConvertFrom-Json} |Where-Object {$null -ne $_.warmup})
    $expectedMath='fp32'
    if($backend -in 'cuda','vulkan'){
        $expectedMath=if($backend -eq 'vulkan' -and $DecoderMath -eq 'tf32'){'auto'}else{$DecoderMath.ToLowerInvariant()}
        if($expectedMath -eq 'auto'){
            $expectedMath=if($rows.Count -and $rows[0].PSObject.Properties['codec_math']){$rows[0].codec_math}else{'fp32'}
            if($expectedMath -notin 'fp32','tf32','fp16_acc32' -or ($backend -eq 'vulkan' -and $expectedMath -eq 'tf32')){throw "Invalid codec_math in $file"}
        }
    }
    foreach($group in ($rows|Group-Object {if($case -in 'mixed','variable'){$case} else{$_.seconds}})){
        $warm=($group.Group|Where-Object warmup|Select-Object -First 1)
        $data=@($group.Group|Where-Object {!$_.warmup})
        if(!$data.Count){continue}
        $py=$backend -eq 'python'
        $times=if($py){$data.wall_ms}else{$data.last.total_ms}
        $sample=if($py){$data.sample_rf_s|ForEach-Object {$_*1000}}else{$data.last.sample_ms}
        $decode=if($py){$data.decode_latent_s|ForEach-Object {$_*1000}}else{$data.last.decode_ms}
        foreach($m in $group.Group) {
            $n=if($py){$m.samples}else{$m.last.samples}
            if($n -ne [int]($m.seconds*48000)){throw "Unexpected length $n in $file"}
            if($py){
                if($m.steps -ne 40 -or $m.gpu_steps -ne 40){throw "Unexpected Python step count in $file"}
            } elseif($m.backend -ne $expectedBackend){
                throw "Unexpected backend in $file, expected $expectedBackend"
            } elseif(($m.PSObject.Properties['codec_math'] -or $expectedMath -ne 'fp32') -and
                     $m.codec_math -ne $expectedMath){
                throw "Unexpected decoder math in $file, expected $expectedMath"
            } elseif($expectedMath -eq 'fp16_acc32' -and ($m.decoder_tf32_scope -ne 'off' -or $m.last.codec_math -ne $expectedMath)){
                throw "Inconsistent mixed decoder metadata in $file"
            } elseif($m.last.steps -ne 40 -or $m.sample_rate -ne 48000 -or
                     $m.dtype -ne 'bf16' -or $m.codec -ne 'fp32' -or $m.last.diagnostic){
                throw "Expected a production BF16/FP32 run at 48 kHz and 40 steps in $file"
            }
        }
        $summary=$times | Measure-Object -Minimum -Maximum -Average
        $squares=0.0
        foreach($value in $times) { $squares+=([double]$value-$summary.Average)*([double]$value-$summary.Average) }
        [pscustomobject]@{
            engine=$backend;scenario=$case;sec=$group.Name;n=$data.Count
            decoder_math=if($py){'python'}else{$expectedMath}
            warmups=$group.Count-$data.Count
            mean_ms=[math]::Round($summary.Average,3)
            min_ms=$summary.Minimum;max_ms=$summary.Maximum
            std_ms=[math]::Round([math]::Sqrt($squares/$data.Count),3)
            first_ms=if($py){$warm.wall_ms}else{$warm.last.total_ms}
            p50_ms=Get-Quantile $times .5;p95_ms=Get-Quantile $times .95;p99_ms=Get-Quantile $times .99
            rf_ms=Get-Quantile $sample .5; decode_ms=Get-Quantile $decode .5
            rtf=if($py){Get-Quantile $data.rtf .5}else{Get-Quantile $data.last.rtf .5}
            active_mib=if($py){($data.peak_mib|Measure-Object -Maximum).Maximum}else{Get-PeakMiB $data.memory.peak}
            reserved_mib=if($py){Get-PeakMiB $data.pool_peak}else{Get-PeakMiB $data.memory.reserved_peak}
            driver_mib=if($py){Get-PeakMiB $data.driver_used}else{Get-PeakMiB @($data|Where-Object usage_budget|ForEach-Object {$_.usage_budget[0]})}
            cuda_reserved_mib=if($backend -in 'cuda','flash'){Get-PeakMiB $data.cuda.pool_reserved_peak}
            rss_mib=if($py){($data.rss_mib|Measure-Object -Maximum).Maximum}else{Get-PeakMiB $data.host.rss}
            peak_working_set_mib=if(!$py){Get-PeakMiB $data.host.peak_rss}
            retries=if($py){($data.retries|Measure-Object -Maximum).Maximum}else{($data.memory.retries|Measure-Object -Maximum).Maximum}
        }
    }
  }
}
