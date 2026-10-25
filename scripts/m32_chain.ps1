# m32: LayerNorm-only lr 1e-3 (s0, s1), DevFD lr 3e-4 (s0) and DevFD at its chosen lr (s1), Effort lr 1e-3 (s1). 8 h budget from start.txt;
# a run is only started if >= 2 h remain. Restart-safe (finished training / evaluation skipped; monitor started only if training is needed).
$repo = "C:\Users\nipun\Desktop\Nipun\projects\MAJOR PROJECT"; $py = "C:\dfd-data\venvs\dfd\Scripts\python.exe"
$out = "C:\dfd-data\scratch\bench\m32"; New-Item -ItemType Directory -Force $out | Out-Null
$env:DFD_DATA_ROOT = 'C:\dfd-data\r2_subset'; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
Set-Location $repo
if (-not (Test-Path "$out\start.txt")) { (Get-Date).ToString('s') | Out-File "$out\start.txt" -Encoding ascii }
$start = [datetime](Get-Content "$out\start.txt" -TotalCount 1); $deadline = $start.AddHours(8)
function Log($m) { "[$(Get-Date -Format s)] $m" | Out-File "$out\driver.log" -Append }
function Run-One($name, $sets) {
  $rl = "$out\${name}_retries.log"
  $trained = (Test-Path $rl) -and ((Get-Content $rl -Raw) -match "finished")
  $evald = Test-Path "$repo\reports\data\m25_eval_$name.json"
  if ((Get-Date) -gt $deadline.AddHours(-2) -and -not $trained -and -not $evald) { Log "budget: not starting $name"; return $false }
  if (-not $trained) {
    $csv = "$out\${name}_gpu.csv"; Remove-Item -LiteralPath "$csv.stop" -ErrorAction SilentlyContinue
    $mon = Start-Process powershell.exe -ArgumentList '-NoProfile','-File',"`"$repo\scripts\gpu_monitor.ps1`"",'-OutCsv',"`"$csv`"",'-IntervalSec','10' -WindowStyle Hidden -PassThru
    Log "start train $name"
    & "$repo\scripts\train_with_retries.ps1" -Config configs/train/m25_ablation.yaml -Sets (@("name=$name") + $sets) -Log $rl -StdoutLog "$out\${name}_train.log"
    Log "train $name exit $LASTEXITCODE"
    New-Item -ItemType File -Path "$csv.stop" -Force | Out-Null; Start-Sleep 12; if (-not $mon.HasExited) { Stop-Process -Id $mon.Id -Force }
  } else { Log "train $name already finished" }
  if (-not $evald) {
    Log "start eval $name"
    & $py -u scripts\eval_m25.py --run $name > "$out\${name}_eval.log" 2>&1
    Log "eval $name exit $LASTEXITCODE"
  } else { Log "eval $name already done" }
  return $true
}
function BestVal($run) { (Get-Content "C:\dfd-data\r2_subset\runs\$run\best.json" | ConvertFrom-Json).val_auc }

Run-One 'm32_ln_lr1e-3' @('model.peft=layernorm', 'optim.lr_backbone=0.001') | Out-Null
Run-One 'm32_devfd_lr3e-4' @('model.peft=devfd', 'optim.lr_backbone=0.0003') | Out-Null
# DevFD lr by validation AUC only: 1e-4 (m25_devfd) vs 3e-4
$devLr = '0.0001'
if (Test-Path "C:\dfd-data\r2_subset\runs\m32_devfd_lr3e-4\best.json") { if ((BestVal 'm32_devfd_lr3e-4') -gt (BestVal 'm25_devfd')) { $devLr = '0.0003' } }
Log "DevFD lr choice: 3e-4 val $(if (Test-Path 'C:\dfd-data\r2_subset\runs\m32_devfd_lr3e-4\best.json') { BestVal 'm32_devfd_lr3e-4' }) vs 1e-4 val $(BestVal 'm25_devfd') -> $devLr"
$devLr | Out-File "$out\devfd_lr_choice.txt" -Encoding ascii
Run-One 'm32_ln_lr1e-3_s1' @('model.peft=layernorm', 'optim.lr_backbone=0.001', 'seed=1', 'eval.val_seed=0') | Out-Null
Run-One 'm32_effort_lr1e-3_s1' @('model.peft=effort_svd', 'optim.lr_backbone=0.001', 'seed=1', 'eval.val_seed=0') | Out-Null
Run-One 'm32_devfd_s1' @('model.peft=devfd', "optim.lr_backbone=$devLr", 'seed=1', 'eval.val_seed=0') | Out-Null
Log "chain finished"; "DONE" | Out-File "$out\chain.done"
