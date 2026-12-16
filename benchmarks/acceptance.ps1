# Serial acceptance on one GPU. A separate output directory is mandatory.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Out,
    [string]$Exe='target/release/irodori.exe',
    [ValidateSet('cuda','vulkan','python')][string[]]$Backend=@('cuda','vulkan'),
    [ValidateSet('long','standard','mixed','variable','reference')]
    [string[]]$Case=@('long','standard','mixed','variable'),
    [string]$Voice,
    [string]$Reference,
    [string]$Revision,
    [switch]$Telemetry
)
$ErrorActionPreference='Stop'
if(Test-Path -LiteralPath $Out){throw 'Choose a new output directory'}
if($Backend -contains 'python' -and !$Reference){throw 'Supply -Reference for Python'}
if($Case -contains 'reference' -and !$Voice){throw 'Supply -Voice for reference runs'}
$mutex=[Threading.Mutex]::new($false,'Local\IrodoriGpuAcceptance')
$owned=$false
try {
    try { $owned=$mutex.WaitOne(0) }
    catch [Threading.AbandonedMutexException] { $owned=$true }
    if(!$owned){throw 'Another acceptance benchmark is active'}
    if(!$Revision){$Revision=git rev-parse HEAD}
    $flags=@{}
    Get-ChildItem Env:IRO_* | Where-Object Name -Match '^IRO_(CUDA|VULKAN|BATCH|COMPACT|MONO|RESIDUAL|BF16|CFG|EARLY|POOL|TRIM|LUFS)' | ForEach-Object {
        if($_.Value -match '^[A-Za-z0-9_-]+$'){ $flags[$_.Name]=$_.Value }
    }
    $manifest=[ordered]@{
        revision=$Revision;started_utc=[datetime]::UtcNow.ToString('o')
        exe_sha256=if($Backend -contains 'cuda' -or $Backend -contains 'vulkan'){(Get-FileHash -LiteralPath $Exe).Hash}
        long_sha256=(Get-FileHash -LiteralPath "$PSScriptRoot/long.txt").Hash
        voice_sha256=if($Voice){(Get-FileHash -LiteralPath $Voice).Hash}
        backend=$Backend;cases=$Case;flags=$flags;budget_mib=6144
    }
    New-Item -ItemType Directory -Path $Out | Out-Null
    $manifest|ConvertTo-Json|Set-Content -LiteralPath "$Out/run.json" -Encoding utf8
    foreach($scenario in $Case){
        foreach($engine in $Backend){
            Write-Output "$engine $scenario $([datetime]::UtcNow.ToString('o'))"
            & "$PSScriptRoot/stress.ps1" -Backend $engine -Case $scenario -Reference $Reference -Voice $Voice -Exe $Exe -Out $Out -Telemetry:$Telemetry | Out-Null
            $summary=@(& "$PSScriptRoot/summarize.ps1" -Out $Out)
            $summary|Export-Csv -LiteralPath "$Out/results.csv" -NoTypeInformation
            $current=@($summary|Where-Object {$_.engine -eq $engine -and $_.scenario -eq $scenario})
            $expected=if($scenario -eq 'standard'){8}else{1}
            $samples=switch($scenario){'mixed'{100} 'variable'{30} default{10}}
            if($current.Count -ne $expected -or @($current|Where-Object {$_.n -ne $samples -or $_.warmups -ne 3}).Count){
                throw "Incomplete measurements for $engine $scenario"
            }
            if($Telemetry){& "$PSScriptRoot/telemetry.ps1" -Out $Out|Export-Csv -LiteralPath "$Out/telemetry.csv" -NoTypeInformation}
            $current | Format-Table engine,scenario,sec,n,p50_ms,p95_ms,active_mib,reserved_mib,retries
        }
    }
    $manifest.finished_utc=[datetime]::UtcNow.ToString('o')
    $manifest|ConvertTo-Json|Set-Content -LiteralPath "$Out/run.json" -Encoding utf8
} finally {
    if($owned){$mutex.ReleaseMutex()}
    $mutex.Dispose()
}
