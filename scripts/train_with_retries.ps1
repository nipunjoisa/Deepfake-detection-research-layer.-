# Windows twin of scripts/train_with_retries.sh: run dfd.train.train with auto-resume, up to 3 retries.
#   scripts/train_with_retries.ps1 -Config configs/train/x.yaml -Sets @('name=foo','model.peft=devfd') [-Log C:\path\retries.log]
# Each attempt passes --resume auto (resume is exact: the data stream, degradation seeds and LR schedule are pure functions of the step).
param(
  [Parameter(Mandatory = $true)][string]$Config,
  [string[]]$Sets = @(),
  [string]$Log = "C:\dfd-data\logs\train_retries.log",
  [string]$StdoutLog = ""
)
$repo = Split-Path -Parent $PSScriptRoot
$py = if ($env:DFD_PY) { $env:DFD_PY } else { "C:\dfd-data\venvs\dfd\Scripts\python.exe" }
New-Item -ItemType Directory -Force (Split-Path $Log) | Out-Null
Set-Location $repo
$a = @('-u', '-m', 'dfd.train.train', '--config', $Config)
foreach ($s in $Sets) { $a += @('--set', $s) }
$a += @('--resume', 'auto')
$rc = 1
for ($attempt = 1; $attempt -le 4; $attempt++) {
  "$(Get-Date -Format 's') attempt ${attempt}: $Config $($Sets -join ' ')" | Out-File $Log -Append
  if ($StdoutLog) { & $py @a >> $StdoutLog 2>&1 } else { & $py @a }
  $rc = $LASTEXITCODE
  if ($rc -eq 0) { "$(Get-Date -Format 's') finished (attempt $attempt)" | Out-File $Log -Append; exit 0 }
  "$(Get-Date -Format 's') attempt $attempt exited rc=$rc" | Out-File $Log -Append
  if ($attempt -lt 4) { Start-Sleep 30 }
}
"$(Get-Date -Format 's') giving up after 3 retries" | Out-File $Log -Append
exit $rc
