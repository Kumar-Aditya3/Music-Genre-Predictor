$logPath = "d:\projects\Music-Genre-Classifier\outputs\logs\train_spectrotemporal.log"
$historyPath = "d:\projects\Music-Genre-Classifier\outputs\logs\train_history_spectrotemporal.csv"
$totalEpochs = 40
$pollSeconds = 5

function Get-HistoryRows {
    param([string]$Path)
    if (-not (Test-Path $Path)) { return @() }
    try {
        $rows = Import-Csv $Path
        if ($null -eq $rows) { return @() }
        return @($rows)
    } catch {
        return @()
    }
}

function Get-TrainingProcess {
    $candidates = Get-Process python -ErrorAction SilentlyContinue
    foreach ($proc in $candidates) {
        try {
            $cmd = (Get-CimInstance Win32_Process -Filter "ProcessId = $($proc.Id)").CommandLine
            if ($cmd -and $cmd -like "*scripts/train_jamendo.py*" -and $cmd -like "*spectrotemporal*") {
                return $proc
            }
        } catch {
        }
    }
    return $null
}

function Get-EtaText {
    param(
        [int]$CompletedEpochs,
        [datetime]$StartTime,
        [int]$TotalEpochs
    )
    if ($CompletedEpochs -le 0) {
        return "ETA pending first completed epoch"
    }

    $elapsed = (Get-Date) - $StartTime
    $avgSeconds = $elapsed.TotalSeconds / $CompletedEpochs
    $remainingEpochs = [Math]::Max(0, $TotalEpochs - $CompletedEpochs)
    $eta = (Get-Date).AddSeconds($avgSeconds * $remainingEpochs)
    $remaining = [TimeSpan]::FromSeconds($avgSeconds * $remainingEpochs)
    return ("{0:dd\.hh\:mm\:ss} remaining, finishes around {1}" -f $remaining, $eta.ToString("yyyy-MM-dd HH:mm:ss"))
}

while ($true) {
    Clear-Host
    $proc = Get-TrainingProcess
    $rows = Get-HistoryRows -Path $historyPath
    $completedEpochs = @($rows).Count
    $currentEpoch = if ($proc) { [Math]::Min($completedEpochs + 1, $totalEpochs) } else { $completedEpochs }

    Write-Host ""
    Write-Host "Spectrotemporal Training Monitor" -ForegroundColor Cyan
    Write-Host "-------------------------------"

    if ($proc) {
        $elapsed = (Get-Date) - $proc.StartTime
        $etaText = Get-EtaText -CompletedEpochs $completedEpochs -StartTime $proc.StartTime -TotalEpochs $totalEpochs
        [PSCustomObject]@{
            Status          = "Running"
            PID             = $proc.Id
            CurrentEpoch    = "$currentEpoch / $totalEpochs"
            CompletedEpochs = $completedEpochs
            CPUSeconds      = [Math]::Round($proc.CPU, 1)
            Elapsed         = ("{0:dd\.hh\:mm\:ss}" -f $elapsed)
            ETA             = $etaText
        } | Format-Table -AutoSize
    } else {
        [PSCustomObject]@{
            Status          = "Not running"
            PID             = ""
            CurrentEpoch    = "$completedEpochs / $totalEpochs"
            CompletedEpochs = $completedEpochs
            CPUSeconds      = ""
            Elapsed         = ""
            ETA             = "n/a"
        } | Format-Table -AutoSize
    }

    if ($completedEpochs -gt 0) {
        $last = $rows[-1]
        Write-Host ""
        Write-Host "Last completed epoch metrics" -ForegroundColor Cyan
        Write-Host "----------------------------"
        [PSCustomObject]@{
            Epoch         = $completedEpochs
            Loss          = $last.loss
            ValLoss       = $last.val_loss
            ValMacroF1    = $last.val_macro_f1
            ValMicroF1    = $last.val_micro_f1
            ValPrAucMacro = $last.val_pr_auc_macro
            LearningRate  = $last.learning_rate
        } | Format-Table -AutoSize
    } else {
        Write-Host ""
        Write-Host "Last completed epoch metrics" -ForegroundColor Cyan
        Write-Host "----------------------------"
        Write-Host "No epoch finished yet. ETA will appear after epoch 1 completes."
    }

    if (Test-Path $logPath) {
        Write-Host ""
        Write-Host "Recent log lines" -ForegroundColor Cyan
        Write-Host "----------------"
        Get-Content $logPath -Tail 12
    }

    if (-not $proc -and $completedEpochs -gt 0) { break }
    Start-Sleep -Seconds $pollSeconds
}
