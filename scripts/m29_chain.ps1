# m29: PEFT controls (Effort lr check, capacity-matched DevFD, seeds). 8 h budget from the first start (start.txt); a run is only started
# if >= 2 h of budget remain. Restart-safe: finished training and finished evaluations are skipped, and the GPU monitor is only
# started for runs that still need training.
$repo = "C:\Users\nipun\Desktop\Nipun\projects\MAJOR PROJECT"; $py = "C:\dfd-data\venvs\dfd\Scripts\python.exe"
$out = "C:\dfd-data\scratch\bench\m29"; New-Item -ItemType Directory -Force $out | Out-Null
$env:DFD_DATA_ROOT = 'C:\dfd-data\r2_subset'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
Set-Location $repo
if (-not (Test-Path "$out\start.txt")) { (Get-Date).ToString('s') | Out-File "$out\start.txt" -Encoding ascii }
$start = [datetime](Get-Content "$out\start.txt" -TotalCount 1); $deadline = $start.AddHours(8)
function Log($m) { "[$(Get-Date -Format s)] $m" | Out-File "$out\driver.log" -Append }

function Run-One($name, $sets) {
  if ((Get-Date) -gt $deadline.AddHours(-2) -and -not (Test-Path "C:\dfd-data\r2_subset\runs\$name\best.pt")) { Log "budget: not starting $name"; return $false }
  $rl = "$out\${name}_retries.log"
  $trained = (Test-Path $rl) -and ((Get-Content $rl -Raw) -match "finished")
  if (-not $trained) {
    $csv = "$out\${name}_gpu.csv"; Remove-Item -LiteralPath "$csv.stop" -ErrorAction SilentlyContinue
    $mon = Start-Process powershell.exe -ArgumentList '-NoProfile','-File',"`"$repo\scripts\gpu_monitor.ps1`"",'-OutCsv',"`"$csv`"",'-IntervalSec','10' -WindowStyle Hidden -PassThru
    Log "start train $name"
    & "$repo\scripts\train_with_retries.ps1" -Config configs/train/m25_ablation.yaml -Sets (@("name=$name") + $sets) -Log $rl -StdoutLog "$out\${name}_train.log"
    Log "train $name exit $LASTEXITCODE"
    New-Item -ItemType File -Path "$csv.stop" -Force | Out-Null; Start-Sleep 12; if (-not $mon.HasExited) { Stop-Process -Id $mon.Id -Force }
  } else { Log "train $name already finished" }
  if (-not (Test-Path "$repo\reports\data\m25_eval_$name.json")) {
    Log "start eval $name"
    & $py -u scripts\eval_m25.py --run $name > "$out\${name}_eval.log" 2>&1
    Log "eval $name exit $LASTEXITCODE"
  } else { Log "eval $name already done" }
  return $true
}

Run-One 'm29_effort_lr1e-3' @('model.peft=effort_svd', 'optim.lr_backbone=0.001') | Out-Null
# Effort lr by validation AUC only: 1e-4 (m25_effort, 0.8277) vs 1e-3
$v1e3 = (Get-Content "C:\dfd-data\r2_subset\runs\m29_effort_lr1e-3\best.json" | ConvertFrom-Json).val_auc
$v1e4 = (Get-Content "C:\dfd-data\r2_subset\runs\m25_effort\best.json" | ConvertFrom-Json).val_auc
$effLr = if ($v1e3 -gt $v1e4) { '0.001' } else { '0.0001' }
Log "Effort lr choice: val AUC 1e-3 = $v1e3 vs 1e-4 = $v1e4 -> $effLr"
$effLr | Out-File "$out\effort_lr_choice.txt" -Encoding ascii

Run-One 'm29_devfd_matched' @('model.peft=devfd', 'model.peft_kwargs.rank=1', 'model.peft_kwargs.blocks=[7,8,9,10,11]') | Out-Null
foreach ($sd in 1, 2) {
  foreach ($v in @(@{n="m29_ln_s$sd"; p='layernorm'}, @{n="m29_devfd_s$sd"; p='devfd'})) {
    Run-One $v.n @("model.peft=$($v.p)", "seed=$sd", 'eval.val_seed=0') | Out-Null
  }
}
foreach ($sd in 1, 2) { Run-One "m29_effort_s$sd" @('model.peft=effort_svd', "optim.lr_backbone=$effLr", "seed=$sd", 'eval.val_seed=0') | Out-Null }
Log "chain finished"
"DONE" | Out-File "$out\chain.done"
