$downloadLog = "d:\projects\Music-Genre-Classifier\outputs\logs\download_audio_low.log"
$extractLog = "d:\projects\Music-Genre-Classifier\outputs\logs\extract_audio_low.log"
$melLog = "d:\projects\Music-Genre-Classifier\outputs\logs\extract_mels_from_audio_low.log"
$downloadDir = "d:\jamendo_audio_low"
$audioDir = "d:\jamendo_audio_low_extracted"
$melDir = "d:\jamendo_melspecs_from_audio_low"
$pollSeconds = 5

while ($true) {
    Clear-Host

    $downloadTar = @(Get-ChildItem $downloadDir -Filter "*.tar" -ErrorAction SilentlyContinue)
    $downloadPartial = @(Get-ChildItem $downloadDir -Filter "*.partial" -ErrorAction SilentlyContinue)
    $audioShards = @(Get-ChildItem $audioDir -Directory -ErrorAction SilentlyContinue)
    $melShards = @(Get-ChildItem $melDir -Directory -ErrorAction SilentlyContinue)
    $latestPartial = $downloadPartial | Sort-Object LastWriteTime -Descending | Select-Object -First 1

    Write-Host ""
    Write-Host "Audio -> Mel Pipeline Monitor" -ForegroundColor Cyan
    Write-Host "-----------------------------"
    [PSCustomObject]@{
        DownloadTarFiles    = $downloadTar.Count
        DownloadPartial     = if ($latestPartial) { $latestPartial.Name } else { "" }
        PartialGB           = if ($latestPartial) { [Math]::Round($latestPartial.Length / 1GB, 2) } else { "" }
        AudioShardDirs      = $audioShards.Count
        MelShardDirs        = $melShards.Count
    } | Format-Table -AutoSize

    if (Test-Path $downloadLog) {
        Write-Host ""
        Write-Host "Recent download log lines" -ForegroundColor Cyan
        Write-Host "-------------------------"
        Get-Content $downloadLog -Tail 8
    }

    if (Test-Path $extractLog) {
        Write-Host ""
        Write-Host "Recent audio extract log lines" -ForegroundColor Cyan
        Write-Host "------------------------------"
        Get-Content $extractLog -Tail 8
    }

    if (Test-Path $melLog) {
        Write-Host ""
        Write-Host "Recent mel extraction log lines" -ForegroundColor Cyan
        Write-Host "-------------------------------"
        Get-Content $melLog -Tail 8
    }

    Start-Sleep -Seconds $pollSeconds
}
