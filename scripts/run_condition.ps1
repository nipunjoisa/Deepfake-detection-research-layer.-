# One GPU slow-mode test condition: cool down, start the monitor, run the training harness for -Seconds, stop the monitor.
# Settings changes (power mode etc.) are done by the caller, which also restores them. This script changes nothing.
param(
  [Parameter(Mandatory = $true)][string]$Name,
  [int]$Batch = 4,
  [int]$Seconds = 3600,
  [int]$PauseEvery = 0,
  [int]$PauseS = 0,
  [int]$CkptEvery = 0,
  [int]$CooldownTargetC = 55,
  [int]$CooldownMaxS = 600,
  [string]$Resume = ""
)
$repo = "C:\Users\nipun\Desktop\Nipun\projects\MAJOR PROJECT"
$py = "C:\dfd-data\venvs\dfd\Scripts\python.exe"
$out = "C:\dfd-data\scratch\bench\m16"
New-Item -ItemType Directory -Force $out | Out-Null
Set-Location $repo
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'

$waited = 0
while ($waited -lt $CooldownMaxS) {
  $t = [int](nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits)
  if ($t -le $CooldownTargetC) { break }
  Start-Sleep 15; $waited += 15
}
$tStart = [int](nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits)
"[$(Get-Date -Format s)] ${Name}: cooled for ${waited}s, start temp ${tStart}C" | Tee-Object -FilePath "$out\$Name.driver.log" -Append

$csv = "$out\$Name`_gpu.csv"
Remove-Item -LiteralPath "$csv.stop" -ErrorAction SilentlyContinue
$mon = Start-Process powershell.exe -ArgumentList '-NoProfile', '-File', "`"$repo\scripts\gpu_monitor.ps1`"", '-OutCsv', "`"$csv`"", '-IntervalSec', '10' -WindowStyle Hidden -PassThru

$args2 = @('-u', '-m', 'dfd.train.train', '--config', 'configs/train/smoke_local.yaml',
  '--set', "name=m16_$Name", '--set', "train.batch_clips=$Batch", '--set', 'train.max_steps=1000000',
  '--set', "train.max_seconds=$Seconds", '--set', "train.ckpt_every=$CkptEvery", '--set', 'eval.final=false',
  '--set', "train.pause_every=$PauseEvery", '--set', "train.pause_s=$PauseS")
if ($Resume) { $args2 += @('--resume', $Resume) }
$tr = Start-Process -FilePath $py -ArgumentList $args2 -RedirectStandardOutput "$out\$Name.train.log" -RedirectStandardError "$out\$Name.train.err" -WindowStyle Hidden -PassThru
$null = $tr.Handle
"[$(Get-Date -Format s)] ${Name}: trainer PID $($tr.Id), monitor PID $($mon.Id)" | Tee-Object -FilePath "$out\$Name.driver.log" -Append
$tr.WaitForExit()
New-Item -ItemType File -Path "$csv.stop" -Force | Out-Null
Start-Sleep 12
if (-not $mon.HasExited) { Stop-Process -Id $mon.Id -Force }
"[$(Get-Date -Format s)] ${Name}: done (trainer exit $($tr.ExitCode))" | Tee-Object -FilePath "$out\$Name.driver.log" -Append
