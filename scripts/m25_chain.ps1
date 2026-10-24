# m25: LayerNorm-only -> Effort -> DevFD, each: GPU monitor + train (auto-resume, up to 3 retries) + forward-only evaluation.
$repo = "C:\Users\nipun\Desktop\Nipun\projects\MAJOR PROJECT"; $py = "C:\dfd-data\venvs\dfd\Scripts\python.exe"
$out = "C:\dfd-data\scratch\bench\m25"; New-Item -ItemType Directory -Force $out | Out-Null
$env:DFD_DATA_ROOT = 'C:\dfd-data\r2_subset'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
Set-Location $repo
$runs = @(@{n='m25_ln'; sets=@('name=m25_ln','model.peft=layernorm')},
          @{n='m25_effort'; sets=@('name=m25_effort','model.peft=effort_svd')},
          @{n='m25_devfd'; sets=@('name=m25_devfd','model.peft=devfd')})
foreach ($r in $runs) {
  $csv = "$out\$($r.n)_gpu.csv"; Remove-Item -LiteralPath "$csv.stop" -ErrorAction SilentlyContinue
  $mon = Start-Process powershell.exe -ArgumentList '-NoProfile','-File',"`"$repo\scripts\gpu_monitor.ps1`"",'-OutCsv',"`"$csv`"",'-IntervalSec','10' -WindowStyle Hidden -PassThru
  $done = (Test-Path "$out\$($r.n)_retries.log") -and ((Get-Content "$out\$($r.n)_retries.log" -Raw) -match "finished")
  if ($done) { "[$(Get-Date -Format s)] train $($r.n) already finished, skipping" | Out-File "$out\driver.log" -Append } else {
  "[$(Get-Date -Format s)] start train $($r.n)" | Out-File "$out\driver.log" -Append
  & "$repo\scripts\train_with_retries.ps1" -Config configs/train/m25_ablation.yaml -Sets $r.sets -Log "$out\$($r.n)_retries.log" -StdoutLog "$out\$($r.n)_train.log"
  "[$(Get-Date -Format s)] train $($r.n) exit $LASTEXITCODE" | Out-File "$out\driver.log" -Append }
  New-Item -ItemType File -Path "$csv.stop" -Force | Out-Null; Start-Sleep 12; if (-not $mon.HasExited) { Stop-Process -Id $mon.Id -Force }
  "[$(Get-Date -Format s)] start eval $($r.n)" | Out-File "$out\driver.log" -Append
  & $py -u scripts\eval_m25.py --run $r.n > "$out\$($r.n)_eval.log" 2>&1
  "[$(Get-Date -Format s)] eval $($r.n) exit $LASTEXITCODE" | Out-File "$out\driver.log" -Append
}
"DONE" | Out-File "$out\chain.done"
