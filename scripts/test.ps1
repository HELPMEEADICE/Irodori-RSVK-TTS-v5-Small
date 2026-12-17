param([ValidateSet('cuda','vulkan','both')][string]$Backend='both',[switch]$GPU,[switch]$CheckModels)
$ErrorActionPreference="Stop"
$Backend=$Backend.ToLowerInvariant()
$savedBackend=$env:BACKEND
$savedModels=$env:IRODORI_MODELS
Push-Location "$PSScriptRoot/.."
try {
    $features=if ($Backend -eq 'both') {'cuda,vulkan'} else {$Backend}
    $backends=$features.Split(',')
    $packages=@('-p','irodori','-p','irodori-monitor','-p','iro-weights','-p','iro-gpu')
    foreach ($b in $backends){$packages+=@('-p',"iro-$b")}
    cargo test --release --locked --no-default-features --features $features @packages
    if ($LASTEXITCODE -ne 0){throw 'Unit test failed'}
    if ($CheckModels -or $GPU) {
        if(!$env:IRODORI_MODELS){$env:IRODORI_MODELS=(Resolve-Path models).Path}
        & ./tools/verify-models.ps1 -LockFile ./models-lock.json
        cargo test --release --locked -p iro-weights -- --include-ignored
        if($LASTEXITCODE -ne 0){throw 'Checkpoint test failed'}
    }
    if ($GPU){
        foreach($b in $backends){
            $env:BACKEND=$b
            cargo test --release --locked -p "iro-$b" -- --ignored --test-threads=1
            if($LASTEXITCODE -ne 0){throw "$b operator test failed"}
            cargo test --release --locked -p irodori --lib --no-default-features --features $b decode_seams -- --ignored --nocapture
            if($LASTEXITCODE -ne 0){throw "$b seam test failed"}
        }
    }
} finally {
    $env:BACKEND=$savedBackend
    $env:IRODORI_MODELS=$savedModels
    Pop-Location
}

