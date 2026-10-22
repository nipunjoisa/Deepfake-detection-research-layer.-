# m20 step 4: 200-step harness smoke runs of the three PEFT variants (one process per config).
$py = "C:\dfd-data\venvs\dfd\Scripts\python.exe"; $out = "C:\dfd-data\scratch\bench\m20"
Set-Location "C:\Users\nipun\Desktop\Nipun\projects\MAJOR PROJECT"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
$runs = @(
  @{n='ln_lr1e-3';   a=@('model.peft=layernorm')},   # (first run; shared lr = the config default 1e-3; an optim.lr=1e-3 override parses as a string)
  @{n='eff_shared';  a=@('model.peft=effort_svd')},
  @{n='eff_paper';   a=@('model.peft=effort_svd','optim.lr_backbone=2e-4','optim.lr_head=1e-3')},
  @{n='dev_shared';  a=@('model.peft=devfd')},
  @{n='dev_paper';   a=@('model.peft=devfd','optim.lr_backbone=1e-4','optim.lr_head=1e-3')}
)
foreach ($r in $runs) {
  $t = nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader
  "[$(Get-Date -Format s)] start $($r.n) gpu: $t" | Out-File "$out\driver.log" -Append
  $args2 = @('-u','-m','dfd.train.train','--config','configs/train/smoke_local.yaml','--set',"name=m20_$($r.n)",'--set','train.max_steps=200','--set','train.ckpt_every=0','--set','eval.final=false')
  foreach ($x in $r.a) { $args2 += @('--set',$x) }
  & $py @args2 > "$out\$($r.n).log" 2> "$out\$($r.n).err"
  $t = nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader
  "[$(Get-Date -Format s)] done  $($r.n) exit $LASTEXITCODE gpu: $t" | Out-File "$out\driver.log" -Append
}
"DONE" | Out-File "$out\smoke.done"
