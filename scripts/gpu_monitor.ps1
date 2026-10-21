# Log GPU clocks/power/temperature/throttle flags plus CPU load and the ACPI thermal zone every N seconds to a CSV.
# Stop by creating the file <OutCsv>.stop (or killing the process). Read-only: changes no setting.
param(
  [Parameter(Mandatory = $true)][string]$OutCsv,
  [int]$IntervalSec = 10
)
$fields = "timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,fan.speed,utilization.gpu,pstate," +
  "clocks_throttle_reasons.active,clocks_throttle_reasons.sw_power_cap,clocks_throttle_reasons.hw_slowdown," +
  "clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.hw_thermal_slowdown,clocks_throttle_reasons.hw_power_brake_slowdown," +
  "power.limit,enforced.power.limit"
$header = "timestamp,sm_mhz,mem_mhz,power_w,gpu_temp_c,fan_pct,gpu_util_pct,pstate,throttle_active,sw_power_cap,hw_slowdown,sw_thermal,hw_thermal,hw_power_brake,power_limit_w,enforced_power_limit_w,cpu_util_pct,cpu_freq_pct_max,acpi_zone_c"
Set-Content -Path $OutCsv -Value $header -Encoding ascii
$stop = "$OutCsv.stop"
while (-not (Test-Path $stop)) {
  $t0 = Get-Date
  $g = (nvidia-smi --query-gpu=$fields --format=csv,noheader,nounits 2>$null | Select-Object -First 1) -replace ', ', ','
  $cpu = ''; $frq = ''; $zone = ''
  try {
    $c = (Get-Counter '\Processor Information(_Total)\% Processor Utility', '\Processor Information(_Total)\% of Maximum Frequency' -ErrorAction Stop).CounterSamples
    $cpu = [int]$c[0].CookedValue; $frq = [int]$c[1].CookedValue
  } catch {}
  try {
    $z = (Get-Counter '\Thermal Zone Information(*)\Temperature' -ErrorAction Stop).CounterSamples
    $zone = [math]::Round((($z | Measure-Object CookedValue -Maximum).Maximum) - 273.15, 1)
  } catch {}
  Add-Content -Path $OutCsv -Value "$g,$cpu,$frq,$zone" -Encoding ascii
  $left = $IntervalSec - ((Get-Date) - $t0).TotalSeconds
  if ($left -gt 0) { Start-Sleep -Milliseconds ([int]($left * 1000)) }
}
