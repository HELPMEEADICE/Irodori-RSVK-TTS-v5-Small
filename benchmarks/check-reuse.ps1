<#
  Serial production replay with and without aging. Hashing runs outside
  inference. Keep these files separate from the performance matrix.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Out,
    [string]$Exe='target/release/irodori.exe',
    [ValidateSet('cuda','vulkan')][string[]]$Backend=@('cuda','vulkan'),
    [ValidateSet('fp32','tf32','fp16_acc32')][string]$DecoderMath,
    # Packed CUDA projections keep the original nine requests below 2304 MiB.
    # Retain that prefix for historical hashes, then grow the pool again.
    [int[]]$Seconds=@(31,32,33,34,35,36,40,60,31,41,42,43,44,45,46,47,48,49,50,60,31)
)
$ErrorActionPreference='Stop'
if(Test-Path -LiteralPath $Out){throw 'Choose a new directory'}
if(!$Seconds.Count){throw 'No requests'}
New-Item -ItemType Directory -Path $Out | Out-Null
$mathArgs=@()
if($DecoderMath){$mathArgs=@('--decoder-math',$DecoderMath.ToLowerInvariant())}
$previous=$env:IRO_POOL_TRIM
try {
    foreach($engine in $Backend){
        $logs=@{}
        foreach($trim in 0,1){
            $env:IRO_POOL_TRIM="$trim"
            $path=Join-Path $Out "$engine-$trim.jsonl"
            & $Exe benchmark --backend $engine --mixed --seconds ($Seconds -join ',') --seed 42 --warmup 0 --runs $Seconds.Count --budget-mib 6144 --verify-hashes @mathArgs > $path
            if($LASTEXITCODE){throw "Replay failed for $engine with trim=$trim"}
            $logs[$trim]=@(Get-Content -LiteralPath $path | ConvertFrom-Json | Where-Object last)
            if($logs[$trim].Count -ne $Seconds.Count){throw "Incomplete $path"}
        }
        if(!$logs[1][-1].memory.evictions){throw "No idle buffers evicted for $engine"}
        $report=foreach($i in 0..($Seconds.Count-1)){
            $a=$logs[0][$i]
            $b=$logs[1][$i]
            foreach($sample in $a,$b){
                if($DecoderMath -and $sample.codec_math -ne $DecoderMath){throw 'Unexpected decoder mode'}
                if($sample.last.steps -ne 40 -or $sample.last.samples -ne $Seconds[$i]*48000 -or
                    $sample.last.seed -ne 42+$i -or $sample.dtype -ne 'bf16' -or $sample.codec -ne 'fp32' -or
                    $sample.fp32_sha256 -notmatch '^[0-9a-f]{64}$' -or $sample.wav_sha256 -notmatch '^[0-9a-f]{64}$'){
                    throw "Unexpected request or digest at $engine/$i"
                }
            }
            if($a.fp32_sha256 -ne $b.fp32_sha256 -or $a.wav_sha256 -ne $b.wav_sha256){
                throw "Waveform mismatch at $engine/$i"
            }
            [pscustomobject]@{engine=$engine; index=$i; seconds=$Seconds[$i]; seed=$a.last.seed
                samples=$a.last.samples; evictions=$b.memory.evictions
                fp32_sha256=$a.fp32_sha256; wav_sha256=$a.wav_sha256}
        }
        $report | Export-Csv -LiteralPath "$Out/$engine.csv"
        Write-Output "$engine passed $($Seconds.Count) requests. Evictions $($logs[1][-1].memory.evictions)"
    }
} finally {
    $env:IRO_POOL_TRIM=$previous
}
