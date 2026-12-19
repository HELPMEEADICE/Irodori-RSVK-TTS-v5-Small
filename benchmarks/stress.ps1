param(
    [ValidateSet('cuda','vulkan','python')] [string]$Backend,
    [string]$Reference,
    [ValidateSet('long','short','mixed','standard','reference','variable')] [string]$Case='mixed',
    [string]$Exe='target/release/irodori.exe',
    [string]$Out='artifacts',
    [string]$Voice,
    [string]$Noise,
    [ValidateRange(0,1000)] [int]$Warmup=3,
    [ValidateRange(1,10000)] [int]$Runs=10,
    [switch]$Telemetry,
    [ValidateSet('auto','fp32','tf32','fp16_acc32')][string]$DecoderMath,
    [ValidateRange(0,65535)][int]$Device,
    [switch]$PowerReasons
)
$ErrorActionPreference='Stop'
if ($PowerReasons -and $Backend -ne 'cuda') {throw 'PowerReasons requires CUDA'}
$seconds='1,2,5,10,20,30,45,60'
$argumentsList=@()
if ($PSBoundParameters.ContainsKey('Device')) {
    if ($Backend -eq 'python') {throw 'Device requires a Rust backend'}
    $argumentsList+=@('--device',$Device)
}
if($DecoderMath) {
    if($Backend -eq 'python' -or ($Backend -eq 'vulkan' -and $DecoderMath -eq 'tf32')){
        throw 'DecoderMath requires a Rust backend and TF32 requires CUDA'
    }
    $argumentsList+=@('--decoder-math',$DecoderMath.ToLowerInvariant())
}
if ($Noise) {
    if ($Backend -eq 'python') {throw 'External noise requires a Rust backend'}
    $argumentsList+=@('--noise',$Noise)
}
if ($Voice -and $Case -in 'short','long') {
    if ($Backend -eq 'python') {throw 'Use the reference case for Python'}
    $argumentsList+=@('--reference-audio',$Voice)
}
if ($Case -eq 'long') {
    $seconds='60'
    $argumentsList+=@('--text',(Get-Content "$PSScriptRoot/long.txt" -Encoding UTF8 -Raw).Trim())
}
if ($Case -eq 'short') {
    # Warm the changing shapes and the mobile GPU clocks for four full cycles.
    # Aggregate individual records by seconds, never the combined median.
    $seconds='1,2,3,4,5'
    if (!$PSBoundParameters.ContainsKey('Warmup')) { $Warmup=20 }
    if (!$PSBoundParameters.ContainsKey('Runs')) { $Runs=25 }
    $argumentsList+='--mixed'
}
if ($Case -eq 'mixed'){
    $seconds='1,20,5,45,10,30,60,3,17,7'
    if (!$PSBoundParameters.ContainsKey('Runs')) { $Runs=100 }
    $argumentsList+='--mixed'
}
if ($Case -eq 'variable') {
    $seconds=31..60 -join ','
    if (!$PSBoundParameters.ContainsKey('Runs')) { $Runs=30 }
    $argumentsList+='--mixed'
}
if ($Case -eq 'reference'){
    if(!$Voice){throw 'Pass -Voice with a reference WAV'}
    $seconds='5'
    if($Backend -eq 'python'){$argumentsList+=@('--ref-wav',$Voice)}
    else{$argumentsList+=@('--reference-audio',$Voice)}
}
New-Item -ItemType Directory -Force $Out | Out-Null
foreach($flag in 'IRO_CUDA_EVENTS','IRO_VULKAN_TIMESTAMPS','IRO_VULKAN_GRAPH_STATS','IRO_STAGE_PROFILE','IRO_NO_GRAPH','IRO_INJECT_DIR',
                 'IRO_CUDA_TF32_OPS','IRO_CUDA_TF32_FIXED','IRO_TF32_WINDOW','IRO_TRIM_STAGE2'){
    if(Test-Path "Env:$flag"){throw "Unset diagnostic option $flag for a production benchmark"}
}
$dest=Join-Path $Out "$Backend-$Case.jsonl"
if(Test-Path -LiteralPath $dest){throw "Choose a fresh -Out directory to preserve $dest"}
$argumentsList+=@('--seconds',$seconds,'--warmup',$Warmup,'--runs',$Runs,'--budget-mib',6144)
$monitor=$null
try {
if($Telemetry -or $PowerReasons){
    $fields='timestamp,name,pstate,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,utilization.memory,memory.used'
    $interval='-l 1'
    if($PowerReasons){
        # Device-wide observations, including startup and warmup. Never set clocks or power.
        $fields+=',clocks_event_reasons.sw_power_cap,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown,index'
        $interval='-lms 200'
        & nvidia-smi "--query-gpu=$fields" --format=csv | Out-Null
        if($LASTEXITCODE -ne 0){throw 'nvidia-smi cannot query clock event reasons'}
    }
    $monitor=Start-Process nvidia-smi -ArgumentList "--query-gpu=$fields --format=csv $interval" -WindowStyle Hidden -RedirectStandardOutput "$dest.gpu.csv" -PassThru
}
if ($Backend -eq 'python'){
    & "$Reference/build_venv/python.exe" -B "$PSScriptRoot/../tools/golden/benchmark.py" --reference $Reference --out $dest @argumentsList
} else {
    & $Exe benchmark --backend $Backend @argumentsList | Tee-Object -FilePath $dest
}
if($LASTEXITCODE -ne 0){throw "Benchmark failed with exit code $LASTEXITCODE"}
} finally {
    if ($monitor -and !$monitor.HasExited) { Stop-Process -Id $monitor.Id }
}

