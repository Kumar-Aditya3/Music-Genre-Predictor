$statePath = "d:\projects\Music-Genre-Classifier\outputs\logs\extract_melspec_tars_rolling_state.json"
$logPath = "d:\projects\Music-Genre-Classifier\outputs\logs\extract_melspec_tars_rolling.log"
$src = "d:\mtg_melspecs\data"
$dest = "d:\mtg_melspecs\extracted_raw_30s_melspecs"

$total = @(Get-ChildItem $src -Filter "raw_30s_melspecs-*.tar" -ErrorAction SilentlyContinue).Count
$remaining = $total
$completed = 0
$deleted = 0

if (Test-Path $statePath) {
    $state = Get-Content $statePath | ConvertFrom-Json
    $completed = @($state.completed).Count
    $deleted = @($state.deleted).Count
}

$remaining = @(Get-ChildItem $src -Filter "raw_30s_melspecs-*.tar" -ErrorAction SilentlyContinue).Count
$extracted = if (Test-Path $dest) { @(Get-ChildItem $dest -Directory -ErrorAction SilentlyContinue).Count } else { 0 }
$percent = if (($completed + $remaining) -gt 0) { [math]::Round(($completed / ($completed + $remaining)) * 100, 1) } else { 0 }

Write-Host ""
Write-Host "Rolling extraction progress" -ForegroundColor Cyan
Write-Host "--------------------------"
[PSCustomObject]@{
    CompletedTars      = $completed
    DeletedTars        = $deleted
    RemainingTarsOnDisk = $remaining
    ExtractedShardDirs = $extracted
    ProgressPercent    = "$percent%"
} | Format-Table -AutoSize

if (Test-Path $logPath) {
    Write-Host ""
    Write-Host "Last log lines" -ForegroundColor Cyan
    Write-Host "--------------"
    Get-Content $logPath -Tail 15
}
