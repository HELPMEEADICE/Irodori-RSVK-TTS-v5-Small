<#
.SYNOPSIS
  Audit the x64 DLL closure of an Irodori release folder without loading binaries.
.EXAMPLE
  .\tools\check-package.ps1 -Package .\dist\irodori-both -Backend Both
.EXAMPLE
  .\tools\check-package.ps1 -Package .\dist\irodori-vulkan -Backend Vulkan
.NOTES
  Both/Cuda expect embedded PTX by default. Add -Nvrtc for a CUDA 13.3 JIT build.
  Select the actual build features. Rust dynamic loads are not in the PE import
  table. The package must satisfy all non-system imports without using PATH.
#>
[CmdletBinding()]
param(
    [string]$Package,
    [ValidateSet('Both','Cuda','Vulkan')][string]$Backend = 'Both',
    [switch]$Nvrtc
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Get-ImportOffset([long]$Rva, $Sections) {
    foreach ($section in $Sections) {
        $delta = $Rva - $section.Rva
        if ($delta -ge 0 -and $delta -lt $section.Size) {
            return ($section.Offset + $delta)
        }
    }
    throw "Import RVA $Rva is outside the file-backed sections"
}

function Get-X64Imports([string]$File) {
    # Read the two import directories without mapping the (large) CUDA DLLs.
    $reader = [IO.BinaryReader]::new([IO.File]::OpenRead($File))
    try {
        $stream = $reader.BaseStream
        if ($reader.ReadUInt16() -ne 0x5A4D) { throw "Missing MZ signature in $File" }
        $stream.Position = 0x3C
        $stream.Position = $reader.ReadUInt32()
        if ($reader.ReadUInt32() -ne 0x4550) { throw "Missing PE signature in $File" }
        if ($reader.ReadUInt16() -ne 0x8664) { throw "Not Windows x64: $File" }
        $count = $reader.ReadUInt16()
        $stream.Position += 12
        $optionalSize = $reader.ReadUInt16()
        $stream.Position += 2
        $optional = $stream.Position
        if ($reader.ReadUInt16() -ne 0x20b) { throw "Not PE32+: $File" }
        $stream.Position = $optional + 108
        $directoryCount = $reader.ReadUInt32()
        if ($optionalSize -lt 112 + 8 * $directoryCount -or $count -gt 96) {
            throw "Invalid PE header in $File"
        }
        $sections = for ($i = 0; $i -lt $count; $i++) {
            $stream.Position = $optional + $optionalSize + 40 * $i + 12
            [pscustomobject]@{
                Rva = [long]$reader.ReadUInt32()
                Size = [long]$reader.ReadUInt32()
                Offset = [long]$reader.ReadUInt32()
            }
        }
        foreach ($directory in 1,13) {
            if ($directory -ge $directoryCount) { continue }
            $stream.Position = $optional + 112 + 8 * $directory
            $rva = $reader.ReadUInt32()
            $size = $reader.ReadUInt32()
            if (!$rva) { continue }
            $start = Get-ImportOffset $rva $sections
            if ($directory -eq 1) { $stride = 20; $nameOffset = 12 }
            else { $stride = 32; $nameOffset = 4 }
            if ($size -lt $stride -or $start + $size -gt $stream.Length) {
                throw "Invalid import directory in $File"
            }
            for ($pos = 0; $pos + $stride -le $size; $pos += $stride) {
                $stream.Position = $start + $pos + $nameOffset
                $nameRva = $reader.ReadUInt32()
                if (!$nameRva) { break }
                $stream.Position = Get-ImportOffset $nameRva $sections
                $name = ''
                while (($byte = $reader.ReadByte()) -ne 0) {
                    if ($name.Length -ge 255) { throw "Overlong import in $File" }
                    $name += [char]$byte
                }
                if ($name -notmatch '^[a-z0-9_][a-z0-9_.+-]*\.dll$') {
                    throw "Unexpected import in $File"
                }
                $name
            }
        }
    }
    finally { $reader.Dispose() }
}

if (!$Package) {
    $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
    $Package = Join-Path $scriptDir '..\target\release'
}
$root = (Get-Item -LiteralPath $Package).FullName
$exe = Join-Path $root 'irodori.exe'
$pending = [Collections.Generic.Queue[string]]::new()
$pending.Enqueue('irodori.exe')
$pending.Enqueue('irodori-monitor.exe')
$checked = @{}
$errorsFound = [Collections.Generic.List[string]]::new()

# No executable is run. Check project-specific markers as well as the PE table.
# A Vulkan-only deployment of the dual binary intentionally needs no CUDA DLLs.
$markers = [Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($exe))
if ($Backend -ne 'Cuda') {
    if (!$markers.Contains('vulkan-1.dll')) { throw "No Vulkan loader in $exe" }
    Write-Output 'External Vulkan requirement: vulkan-1.dll from the graphics driver.'
}
if ($Backend -ne 'Vulkan') {
    if (!$markers.Contains('cuBLAS library unavailable')) { throw "No CUDA backend in $exe" }
    Write-Output 'External CUDA requirement: nvcuda.dll from the NVIDIA driver.'
    $pending.Enqueue('cublas64_13.dll')
    $pending.Enqueue('cublasLt64_13.dll')
    if ($Nvrtc) {
        $pending.Enqueue('nvrtc64_130_0.dll')
        $pending.Enqueue('nvrtc-builtins64_133.dll')
    } elseif (!$markers.Contains('.target sm_75') -or !$markers.Contains('.target sm_80')) {
        $errorsFound.Add('Embedded SM75/SM80 PTX not found. Rebuild with IRO_CUDA_EMBED_PTX=1 or audit a JIT package with -Nvrtc.')
    }
}
$markers = $null

# Conservative Windows 10+ allowlist. Do not let developer PATH, installed
# redistributables or the CUDA toolkit mask missing files in the package.
$system = @(
    'kernel32.dll', 'kernelbase.dll', 'ntdll.dll', 'user32.dll', 'userenv.dll',
    'advapi32.dll', 'ole32.dll', 'shell32.dll', 'ws2_32.dll', 'bcrypt.dll',
    'bcryptprimitives.dll', 'ucrtbase.dll', 'msvcrt.dll', 'secur32.dll',
    'gdi32.dll', 'crypt32.dll', 'rpcrt4.dll', 'shlwapi.dll', 'version.dll'
)
while ($pending.Count) {
    $name = $pending.Dequeue()
    if ($checked.ContainsKey($name)) { continue }
    $checked[$name] = $true
    $file = Join-Path $root $name
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) {
        $errorsFound.Add("Missing from package: $name")
        continue
    }
    $imports = @(Get-X64Imports $file | Sort-Object -Unique)
    Write-Output "x64 $name -> $($imports -join ', ')"
    foreach ($dll in $imports) {
        if ($dll -in $system -or $dll -match '^(api|ext)-ms-win-') { continue }
        if ($dll -match '^(msys-|cygwin|lib(gcc_s|winpthread|stdc\+\+|ssp))') {
            Write-Warning "MSYS2/MinGW runtime dependency: $name -> $dll"
        }
        if ($name -eq 'irodori.exe' -and $dll -match '^(nv(cu|rtc)|cu(da|blas|dnn)|vulkan-)') {
            $errorsFound.Add("GPU library imported at process startup: $dll. Backends must load independently.")
        }
        $pending.Enqueue($dll)
    }
}
if ($errorsFound.Count) { throw ($errorsFound -join [Environment]::NewLine) }
Write-Output "PASS $Backend package: checked $($checked.Count) x64 files. Driver and GPU availability not tested."
