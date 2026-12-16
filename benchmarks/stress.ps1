param(
    [ValidateSet('cuda','vulkan','python')] [string]$Backend,
    [string]$Reference,
    [ValidateSet('long','mixed','standard','reference')] [string]$Case='mixed',
    [string]$Exe='target/release/irodori.exe',
    [string]$Out='artifacts',
    [string]$Voice
)
$ErrorActionPreference='Stop'
$seconds='1,5,10,20,30,45,60'
$runs=3
$argumentsList=@()
if ($Case -eq 'long') {
    $seconds='60'
    $runs=10
    $argumentsList+=@('--text',(Get-Content "$PSScriptRoot/long.txt" -Encoding UTF8 -Raw).Trim())
}
if ($Case -eq 'mixed'){
    $seconds='1,20,5,45,10,30,60,3,17,7'
    $runs=100
    $argumentsList+='--mixed'
}
if ($Case -eq 'reference'){
    if(!$Voice){throw 'Pass -Voice with a reference WAV'}
    $seconds='5'
    if($Backend -eq 'python'){$argumentsList+=@('--ref-wav',$Voice)}
    else{$argumentsList+=@('--reference-audio',$Voice)}
}
New-Item -ItemType Directory -Force $Out | Out-Null
$dest=Join-Path $Out "$Backend-$Case.jsonl"
$argumentsList+=@('--seconds',$seconds,'--warmup',1,'--runs',$runs,'--budget-mib',6144)
if ($Backend -eq 'python'){
    & "$Reference/build_venv/python.exe" -B "$PSScriptRoot/../tools/golden/benchmark.py" --reference $Reference --out $dest @argumentsList
} else {
    & $Exe benchmark --backend $Backend @argumentsList | Tee-Object -FilePath $dest
}
if($LASTEXITCODE -ne 0){throw "Benchmark failed with exit code $LASTEXITCODE"}

