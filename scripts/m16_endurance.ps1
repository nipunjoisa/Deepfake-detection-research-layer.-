# m16 Part C: 90 min endurance in the best Part B condition (Best performance power mode, batch 4), ckpt every 250 steps,
# one hard kill at 45 min and a resume from the last checkpoint. Power overlay is ALWAYS restored.
$out = "C:\dfd-data\scratch\bench\m16"; $repo = "C:\Users\nipun\Desktop\Nipun\projects\MAJOR PROJECT"
$py = "C:\dfd-data\venvs\dfd\Scripts\python.exe"; Set-Location $repo
$orig = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes').ActiveOverlayAcPowerScheme
"original AC overlay: $orig" | Out-File "$out\overlay_original_c5.txt"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
$csv = "$out\c5_endurance_gpu.csv"
function Start-Train($tag, $secs, $resume) {
  $a = @('-u','-m','dfd.train.train','--config','configs/train/smoke_local.yaml','--set','name=m16_c5_endurance','--set','train.batch_clips=4',
    '--set','train.max_steps=1000000','--set',"train.max_seconds=$secs",'--set','train.ckpt_every=250','--set','eval.final=false')
  if ($resume) { $a += @('--resume','auto') }
  $p = Start-Process -FilePath $py -ArgumentList $a -RedirectStandardOutput "$out\c5_$tag.train.log" -RedirectStandardError "$out\c5_$tag.train.err" -WindowStyle Hidden -PassThru
  $null = $p.Handle; return $p
}
try {
  powercfg /overlaysetactive ded574b5-45a0-4f42-8737-46345c09c238
  $w = 0; while ($w -lt 600 -and [int](nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits) -gt 55) { Start-Sleep 15; $w += 15 }
  Remove-Item -LiteralPath "$csv.stop" -ErrorAction SilentlyContinue
  $mon = Start-Process powershell.exe -ArgumentList '-NoProfile','-File',"`"$repo\scripts\gpu_monitor.ps1`"",'-OutCsv',"`"$csv`"",'-IntervalSec','10' -WindowStyle Hidden -PassThru
  $p1 = Start-Train "phase1" 5400 $false
  "[$(Get-Date -Format s)] phase1 started PID $($p1.Id)" | Out-File "$out\c5.driver.log" -Append
  Start-Sleep 2700
  # hard kill (trainer and its dataloader workers), at an arbitrary point between checkpoints
  taskkill /PID $p1.Id /T /F | Out-Null
  "[$(Get-Date -Format s)] phase1 killed" | Out-File "$out\c5.driver.log" -Append
  Start-Sleep 10
  $p2 = Start-Train "phase2" 2700 $true
  "[$(Get-Date -Format s)] phase2 (resume) started PID $($p2.Id)" | Out-File "$out\c5.driver.log" -Append
  $p2.WaitForExit()
  "[$(Get-Date -Format s)] phase2 done exit $($p2.ExitCode)" | Out-File "$out\c5.driver.log" -Append
  New-Item -ItemType File -Path "$csv.stop" -Force | Out-Null; Start-Sleep 12
  if (-not $mon.HasExited) { Stop-Process -Id $mon.Id -Force }
} finally {
  powercfg /overlaysetactive $orig
  "[$(Get-Date -Format s)] overlay restored to $orig" | Out-File "$out\c5.driver.log" -Append
  "C5 DONE" | Out-File "$out\c5.done"
}
