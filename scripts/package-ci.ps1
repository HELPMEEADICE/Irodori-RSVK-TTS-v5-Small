# Run from a clean checkout after setup-ci.ps1, using PowerShell 7.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$target = $env:BUILD_TARGET
if (!$target) { throw 'Missing BUILD_TARGET' }
$arch = if ($target.StartsWith('aarch64-')) { 'arm64' } else { 'x86_64' }
$os = if ($IsWindows) { 'windows' } else { 'linux' }
$exe = if ($IsWindows) { 'irodori.exe' } else { 'irodori' }
$monitor = if ($IsWindows) { 'irodori-monitor.exe' } else { 'irodori-monitor' }
cargo build --locked --release --target $target --target-dir target -p irodori-monitor
$variants = if ($IsWindows -and $arch -eq 'arm64') { 'vulkan' } else { 'vulkan','cuda','both' }
$out = New-Item -ItemType Directory -Path dist/ci
foreach ($backend in $variants) {
    $features = if ($backend -eq 'both') { 'cuda,vulkan' } else { $backend }
    if ($backend -ne 'vulkan' -and $env:IRO_CUDA_EMBED_PTX -ne '1') { throw 'Embedded PTX required' }
    cargo build --locked --release --target $target --target-dir target --no-default-features --features $features
    $name = "irodori-$backend-$os-$arch"
    $dir = New-Item -ItemType Directory -Path "target/$name-$([guid]::NewGuid())"
    Copy-Item -LiteralPath "target/$target/release/$monitor" -Destination $dir
    Copy-Item -LiteralPath "target/$target/release/$exe",'README.md','LICENSE','config.yaml','models-lock.json','ARCHITECTURE.md','PERFORMANCE.md' -Destination $dir
    $licenses = New-Item -ItemType Directory "$dir/licenses"
    Copy-Item -LiteralPath 'licenses/Irodori-MIT.txt','licenses/dacvae.txt' -Destination $licenses
    New-Item -ItemType Directory "$dir/voices" | Out-Null
    if ($backend -ne 'vulkan') {
        $root = $env:CUDA_REDIST
        Copy-Item -LiteralPath "$root/CUDA-LICENSE.txt" -Destination $licenses
        foreach ($lib in 'cublas','cublasLt') {
            if ($IsWindows) {
                $file = @(Get-ChildItem "$root/libcublas" -Recurse -Filter "${lib}64_13.dll")
                if ($file.Count -ne 1) { throw "Missing or ambiguous $lib DLL" }
                Copy-Item -LiteralPath $file[0].FullName -Destination $dir
            } else {
                $soname = "lib$lib.so.13"
                cp -L "$root/libcublas/lib/$soname" "$dir/$soname"
            }
        }
    }
    $modes = if ($backend -eq 'both') { 'auto','cuda','vulkan' } else { $backend }
    foreach ($mode in $modes) {
        if ($IsWindows) {
            Copy-Item "scripts/start-$mode.cmd" $dir
        } else {
            @'
#!/bin/sh
set -eu
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec ./irodori-monitor --launch -- --backend BACKEND "$@"
'@.Replace('BACKEND', $mode) | Set-Content "$dir/start-$mode.sh"
            chmod +x "$dir/start-$mode.sh"
        }
    }
    $archive = "$out/$name.7z"
    $verify = New-Item -ItemType Directory "$dir-verified"
    Push-Location $dir
    try {
        7z a -t7z -mx=3 -bsp0 $archive .
        7z x -bsp0 $archive "-o$verify"
        foreach ($file in Get-ChildItem -File -Recurse) {
            $relative = Resolve-Path -Relative $file.FullName
            if ((Get-FileHash $file.FullName).Hash -ne (Get-FileHash "$verify/$relative").Hash) {
                throw "Checksum mismatch for $relative"
            }
        }
        if ($arch -eq 'x86_64') { & "$verify/$exe" --help | Out-Null; & "$verify/$monitor" --help | Out-Null }
    } finally { Pop-Location }
}
