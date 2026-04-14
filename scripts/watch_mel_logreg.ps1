$pid = 26908
$pollSeconds = 5

while ($true) {
    Clear-Host
    $p = Get-Process -Id $pid -ErrorAction SilentlyContinue
    if (-not $p) {
        Write-Host "mel_logreg process not running"
        break
    }

    $elapsed = (Get-Date) - $p.StartTime

    Write-Host ""
    Write-Host "Mel-LogReg Monitor" -ForegroundColor Cyan
    Write-Host "------------------"
    [PSCustomObject]@{
        PID          = $p.Id
        CPUSeconds   = [math]::Round($p.CPU, 1)
        Elapsed      = ("{0:dd\.hh\:mm\:ss}" -f $elapsed)
        WorkingSetMB = [math]::Round($p.WorkingSet64 / 1MB, 1)
    } | Format-Table -AutoSize

    Write-Host ""
    Write-Host "This run is silent during feature extraction and model fitting."
    Write-Host "Expected workload for top-30 baseline: train 20544, val 4408, test 4403, total 29355 tracks."
    Write-Host "CPU time rising means it is still actively working."

    Start-Sleep -Seconds $pollSeconds
}
