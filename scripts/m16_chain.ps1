# m16 chain: conditions 2-4 back to back. Condition 2 switches the AC power-mode overlay to Best performance and ALWAYS restores it.
$orig = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes').ActiveOverlayAcPowerScheme
"original AC overlay: $orig" | Out-File C:\dfd-data\scratch\bench\m16\overlay_original.txt
$r = "C:\Users\nipun\Desktop\Nipun\projects\MAJOR PROJECT\scripts\run_condition.ps1"
try {
  powercfg /overlaysetactive ded574b5-45a0-4f42-8737-46345c09c238
  & $r -Name c2_bestperf -Batch 4 -Seconds 3600
} finally {
  powercfg /overlaysetactive $orig
}
& $r -Name c3_duty -Batch 4 -Seconds 3600 -PauseEvery 100 -PauseS 20
& $r -Name c4_batch2 -Batch 2 -Seconds 3600
"CHAIN DONE" | Out-File C:\dfd-data\scratch\bench\m16\chain.done
