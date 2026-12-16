[CmdletBinding()]
param(
    [ValidateSet("both","cuda","vulkan")][string]$Backend="both",
    [string]$ModelSource,
    [switch]$Zip
)
$ErrorActionPreference='Stop'
$Backend=$Backend.ToLowerInvariant()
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
    $files=@("README.md","PROGRESS.md","ARCHITECTURE.md","PERFORMANCE.md","models-lock.json",
             "crates/cuda/README.md","crates/vulkan/README.md","tools/verify-models.ps1",
             "tools/golden/README.md","benchmarks/results.csv","benchmarks/accuracy.csv","benchmarks/replay.csv",
             "benchmarks/optimized.csv","benchmarks/passage.csv",
             "PROFILING.md","OPTIMIZATION.md","NUMERICAL_VALIDATION.md",
             "benchmarks/phase2-base.csv","benchmarks/phase2-cuda-ref.csv",
             "benchmarks/phase2-vk.csv","benchmarks/phase2-wide.csv","benchmarks/long.txt")
    foreach($item in $files) {
        New-Item -Force -ItemType Directory -Path (Split-Path "$dest/$item") | Out-Null
        Copy-Item -LiteralPath $item -Destination "$dest/$item"
    }
    Copy-Item -LiteralPath target/release/irodori.exe -Destination $dest
    if(!(Test-Path "$dest/config.yaml")){ Copy-Item -LiteralPath config.yaml -Destination $dest }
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
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $entries=$files+@("irodori.exe","config.yaml","licenses/Irodori-MIT.txt","licenses/dacvae.txt")
        if ($Backend -ne 'vulkan') {
            $entries+=@("cublas64_13.dll","cublasLt64_13.dll","licenses/CUDA-LICENSE.txt","licenses/CUDA-EULA.txt")
        }
        foreach($mode in $options){ $entries+="start-$mode.cmd" }
        $stream=[IO.File]::Create((Join-Path (Get-Location).Path "$dest-win64.zip"))
        try {
            $archive=[IO.Compression.ZipArchive]::new($stream,[IO.Compression.ZipArchiveMode]::Create)
            try {
                foreach($item in $entries) {
                    $source=if($item -eq "config.yaml"){"config.yaml"}else{"$dest/$item"}
                    [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive,(Resolve-Path $source).Path,$item) | Out-Null
                }
            } finally { $archive.Dispose() }
        } finally { $stream.Dispose() }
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
