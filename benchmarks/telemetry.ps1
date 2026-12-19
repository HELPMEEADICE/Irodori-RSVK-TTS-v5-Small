param([Parameter(Mandatory=$true)][string]$Out,[switch]$PowerReasons)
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
    if($PowerReasons){
        # Only use busy samples. A reason marked N/A must not count as inactive.
        foreach($gpu in $rows | Group-Object index){
            $busy=@($gpu.Group | Where-Object {
                $_.'utilization.gpu [%]' -match '^(\d+) %' -and [int]$Matches[1] -ge 80
            })
            $summary=[ordered]@{
                series=(Split-Path $file.DirectoryName -Leaf);run=$file.Name
                gpu=$gpu.Group[0].name;index=$gpu.Name;busy_samples=$busy.Count
            }
            foreach($reason in 'sw_power_cap','sw_thermal_slowdown','hw_thermal_slowdown','hw_power_brake_slowdown'){
                $field="clocks_event_reasons.$reason"
                if(!$gpu.Group[0].PSObject.Properties[$field]){throw "Missing $field in $($file.Name). Run stress.ps1 -PowerReasons."}
                $known=@($busy | Where-Object {$_.$field -in 'Active','Not Active'})
                $summary[$reason]=if($known.Count -and $known.Count -eq $busy.Count){
                    @($known | Where-Object {$_.$field -eq 'Active'}).Count
                }else{$null}
            }
            [pscustomobject]$summary
        }
        continue
    }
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
