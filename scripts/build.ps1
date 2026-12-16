[CmdletBinding()]
param(
    [ValidateSet("both","cuda","vulkan")][string]$Backend="both",
    [string]$ModelSource,
    [switch]$Zip
)
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/.."
$embed=$env:IRO_CUDA_EMBED_PTX
try {
    $features = if ($Backend -eq "both") {"cuda,vulkan"} else {$Backend}
    if ($Backend -ne 'vulkan') {
        $env:IRO_CUDA_EMBED_PTX='1'
        if (!$env:CUDA_PATH) { throw 'Set CUDA_PATH to the local CUDA 13.3 Toolkit.' }
    }
    cargo build --release --locked --no-default-features --features $features
    if ($LASTEXITCODE -ne 0) {throw "cargo build failed with $LASTEXITCODE"}
    $dest="dist/irodori-$Backend"
    New-Item -ItemType Directory -Force $dest,"$dest/licenses","$dest/voices" | Out-Null
    Copy-Item -LiteralPath target/release/irodori.exe,config.yaml,README.md,models-lock.json -Destination $dest
    Copy-Item -Path licenses/*.txt -Destination "$dest/licenses/"
    if ($Backend -ne 'vulkan') {
        $bin=Join-Path $env:CUDA_PATH "bin/x64"
        Copy-Item -LiteralPath "$bin/cublas64_13.dll","$bin/cublasLt64_13.dll" -Destination $dest
        Copy-Item -LiteralPath "$env:CUDA_PATH/LICENSE" -Destination "$dest/licenses/CUDA-LICENSE.txt"
        Copy-Item -LiteralPath "$env:CUDA_PATH/EULA.txt" -Destination "$dest/licenses/CUDA-EULA.txt"
    }
    $options = if ($Backend -eq "both") {@("auto","cuda","vulkan")} else {@($Backend)}
    foreach($mode in $options){
        Copy-Item -LiteralPath "scripts/start-$mode.cmd" -Destination $dest
    }
    if(Test-Path tools/check-package.ps1){
        & ./tools/check-package.ps1 -Package $dest -Backend $Backend
    }
    if($Zip) {
        # Package only program files and notices, never voices or model data.
        $entries=Get-ChildItem -LiteralPath $dest|Where-Object { $_.Name -in @('irodori.exe','config.yaml','README.md','licenses','models-lock.json','cublas64_13.dll','cublasLt64_13.dll') -or $_.Name -match '^start-(auto|cuda|vulkan)\.cmd$' }
        Compress-Archive -LiteralPath $entries.FullName -DestinationPath "$dest-win64.zip" -CompressionLevel Optimal -Force
    }
    if ($ModelSource) {
        $src=(Resolve-Path -LiteralPath $ModelSource).Path
        $modelDir=Join-Path $dest 'models'
        if(!(Test-Path $modelDir)){
            New-Item -ItemType Directory -Path $modelDir | Out-Null
            foreach ($folder in 'Irodori-TTS-v5-Small','Semantic-DACVAE-Japanese-32dim') {
                Copy-Item -LiteralPath (Join-Path $src $folder) -Destination $modelDir -Recurse
            }
        }
        & ./tools/verify-models.ps1 -Models $modelDir
    }
    Write-Output (Resolve-Path $dest).Path
} finally {
    $env:IRO_CUDA_EMBED_PTX=$embed
    Pop-Location
}
