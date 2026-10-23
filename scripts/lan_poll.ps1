Set-Location "C:\Users\nipun\Desktop\Nipun\projects\MAJOR PROJECT"
$end = (Get-Date).AddHours(3)
"polling started $(Get-Date -Format s)" | Out-File C:\dfd-data\scratch\lan_poll.log
while ((Get-Date) -lt $end) {
  git pull --rebase --autostash 2>&1 | Out-Null
  if (Test-Path reports\data\lan_transfer.txt) { "FOUND $(Get-Date -Format s)" | Out-File C:\dfd-data\scratch\lan_poll.log -Append; "found" | Out-File C:\dfd-data\scratch\lan_found.flag; break }
  Start-Sleep 120
}
if (-not (Test-Path C:\dfd-data\scratch\lan_found.flag)) { "TIMEOUT $(Get-Date -Format s)" | Out-File C:\dfd-data\scratch\lan_poll.log -Append; "timeout" | Out-File C:\dfd-data\scratch\lan_found.flag }
