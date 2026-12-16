param([Parameter(Mandatory=$true)][string]$Out)
$ErrorActionPreference='Stop'
function Get-SensorRange($Rows,$Field) {
    $values=@(foreach($row in $Rows) {
        $s=($row.$Field -split ' ')[0]
        if($s -match '^[0-9]+(\.[0-9]+)?$'){
            [double]::Parse($s,[Globalization.CultureInfo]::InvariantCulture)
        }
    })
    if(!$values.Count){return $null}
    $bounds=$values | Measure-Object -Minimum -Maximum
    return "$($bounds.Minimum)..$($bounds.Maximum)"
}
# Include startup and warmup. NVIDIA telemetry is device-wide.
foreach($file in Get-ChildItem -LiteralPath $Out -Filter '*.gpu.csv'){
    $rows=Get-Content -LiteralPath $file.FullName | ForEach-Object {$_ -replace ', +',','} | ConvertFrom-Csv
    foreach($gpu in $rows | Group-Object name){
        $r=$gpu.Group
        [pscustomobject]@{
            series=(Split-Path $file.DirectoryName -Leaf);run=$file.Name;gpu=$gpu.Name;observations=$r.Count
            temp_c=Get-SensorRange $r 'temperature.gpu'
            power_w=Get-SensorRange $r 'power.draw [W]'
            sm_mhz=Get-SensorRange $r 'clocks.current.sm [MHz]'
            vram_mhz=Get-SensorRange $r 'clocks.current.memory [MHz]'
            gpu_pct=Get-SensorRange $r 'utilization.gpu [%]'
            memory_busy_pct=Get-SensorRange $r 'utilization.memory [%]'
        }
    }
}
