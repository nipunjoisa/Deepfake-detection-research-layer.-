$py = "C:\dfd-data\venvs\dfd\Scripts\python.exe"; $out = "C:\dfd-data\scratch\bench\m20"
Set-Location "C:\Users\nipun\Desktop\Nipun\projects\MAJOR PROJECT"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
foreach ($r in @(@{n='eff_shared';p='effort_svd'},@{n='dev_shared';p='devfd'})) {
  "[$(Get-Date -Format s)] start $($r.n) gpu: $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader)" | Out-File "$out\driver.log" -Append
  & $py -u -m dfd.train.train --config configs/train/smoke_local.yaml --set "name=m20_$($r.n)" --set train.max_steps=200 --set train.ckpt_every=0 --set eval.final=false --set "model.peft=$($r.p)" > "$out\$($r.n).log" 2> "$out\$($r.n).err"
  "[$(Get-Date -Format s)] done  $($r.n) exit $LASTEXITCODE gpu: $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader)" | Out-File "$out\driver.log" -Append
}
"DONE" | Out-File "$out\smoke.done"
