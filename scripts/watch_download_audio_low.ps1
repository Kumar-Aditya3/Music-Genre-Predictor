$downloadDir = "d:\jamendo_audio_low"
$extractDir = "d:\jamendo_audio_low_extracted"
$downloadLog = "d:\projects\Music-Genre-Classifier\outputs\logs\download_audio_low.log"
$extractLog = "d:\projects\Music-Genre-Classifier\outputs\logs\extract_audio_low.log"
$pollSeconds = 5

while ($true) {
    Clear-Host

    $tarFiles = @(Get-ChildItem $downloadDir -Filter "*.tar" -ErrorAction SilentlyContinue)
    $tempFiles = @(Get-ChildItem $downloadDir -File -ErrorAction SilentlyContinue | Where-Object { $_.Extension -ne ".tar" })
    $extractedDirs = @(Get-ChildItem $extractDir -Directory -ErrorAction SilentlyContinue)
    $currentTemp = $tempFiles | Sort-Object LastWriteTime -Descending | Select-Object -First 1

    Write-Host ""
    Write-Host "Audio-Low Download Monitor" -ForegroundColor Cyan
    Write-Host "--------------------------"
    [PSCustomObject]@{
        DownloadedTarFiles = $tarFiles.Count
        ExtractedDirs      = $extractedDirs.Count
        TempFiles          = $tempFiles.Count
        CurrentTempName    = if ($currentTemp) { $currentTemp.Name } else { "" }
        CurrentTempGB      = if ($currentTemp) { [Math]::Round($currentTemp.Length / 1GB, 2) } else { "" }
    } | Format-Table -AutoSize

    if (Test-Path $downloadLog) {
        Write-Host ""
        Write-Host "Recent download log lines" -ForegroundColor Cyan
        Write-Host "-------------------------"
        Get-Content $downloadLog -Tail 10
    }

    if (Test-Path $extractLog) {
        Write-Host ""
        Write-Host "Recent extract log lines" -ForegroundColor Cyan
        Write-Host "------------------------"
        Get-Content $extractLog -Tail 8
    }

    Start-Sleep -Seconds $pollSeconds
}
