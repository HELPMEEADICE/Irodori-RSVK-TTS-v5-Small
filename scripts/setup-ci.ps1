# Build scripts run on x64 even when Cargo targets ARM64.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$platform = if ($IsWindows) { 'pc-windows-msvc' } else { 'unknown-linux-gnu' }
$target = "$env:ARCH-$platform"
rustup toolchain install stable --profile minimal --component rustfmt,clippy --target $target
$env:RUSTUP_TOOLCHAIN = 'stable'
"RUSTUP_TOOLCHAIN=stable" >> $env:GITHUB_ENV
"BUILD_TARGET=$target" >> $env:GITHUB_ENV
if ($IsWindows) {
    $compiler = (Get-Command glslang.exe).Source
    "GLSLANG_VALIDATOR=$compiler" >> $env:GITHUB_ENV
    if ($env:ARCH -eq 'aarch64') { return }
}

$base = 'https://developer.download.nvidia.com/compute/cuda/redist'
$manifest = Invoke-RestMethod "$base/redistrib_13.3.0.json"
$work = Join-Path $env:RUNNER_TEMP 'cuda-redist'
New-Item -ItemType Directory -Force $work | Out-Null
function Get-CudaComponent($name, $system) {
    $entry = $manifest.$name.$system
    if (!$entry.relative_path) { throw "Missing $name for $system" }
    $archive = Join-Path $work (Split-Path $entry.relative_path -Leaf)
    curl -fsSL --retry 4 "$base/$($entry.relative_path)" -o $archive
    if ((Get-FileHash $archive).Hash -ne $entry.sha256) { throw "Invalid SHA256 for $name" }
    $dir = Join-Path $work $name
    New-Item -ItemType Directory -Force $dir | Out-Null
    tar -xf $archive -C $dir --strip-components 1
}

$system = if ($IsWindows) { 'windows-x86_64' } else { 'linux-x86_64' }
Get-CudaComponent cuda_nvrtc $system
'IRO_CUDA_EMBED_PTX=1' >> $env:GITHUB_ENV
if ($IsWindows) {
    $dll = Get-ChildItem "$work/cuda_nvrtc" -Recurse -Filter 'nvrtc64*.dll' | Select-Object -First 1
    if (!$dll) { throw 'Missing NVRTC' }
    $dll.DirectoryName >> $env:GITHUB_PATH
} else {
    "LD_LIBRARY_PATH=$work/cuda_nvrtc/lib" >> $env:GITHUB_ENV
}
if ($env:BUNDLE -eq 'true') {
    if ($env:ARCH -eq 'aarch64') { $system = 'linux-sbsa' }
    Get-CudaComponent libcublas $system
    Invoke-WebRequest "$base/$($manifest.libcublas.license_path)" -OutFile "$work/CUDA-LICENSE.txt"
    "CUDA_REDIST=$work" >> $env:GITHUB_ENV
}
