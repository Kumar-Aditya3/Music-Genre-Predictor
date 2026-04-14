$pipelineLog = "d:\projects\Music-Genre-Classifier\outputs\logs\audio_low_to_panns_pipeline.log"
$downloadLog = "d:\projects\Music-Genre-Classifier\outputs\logs\download_audio_low.log"
$extractLog = "d:\projects\Music-Genre-Classifier\outputs\logs\extract_audio_low.log"
$embedLog = "d:\projects\Music-Genre-Classifier\outputs\logs\extract_embeddings_panns.log"
$classifierLog = "d:\projects\Music-Genre-Classifier\outputs\logs\train_panns_classifier.log"
$extractState = "d:\projects\Music-Genre-Classifier\outputs\logs\extract_audio_low_state.json"
$embedState = "d:\projects\Music-Genre-Classifier\outputs\logs\extract_embeddings_panns_state.json"
$totalShards = 100

function Get-PipelineProc {
    Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.Name -like 'python*' -and $_.CommandLine -like '*run_audio_low_to_panns_pipeline.py*'
    } | Select-Object -First 1
}

function Get-ProcCount {
    param([string]$Pattern)
    $procs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.Name -like 'python*' -and $_.CommandLine -like $Pattern
    }
    return @($procs).Count
}

function Read-JsonSafe {
    param([string]$Path)
    if (-not (Test-Path $Path)) { return $null }
    try { return Get-Content $Path -Raw | ConvertFrom-Json } catch { return $null }
}

function Get-RecentAlerts {
    param([string[]]$Paths)
    $patterns = 'ERROR','Traceback','failed','Failed','WARNING','Checksum mismatch','stopped with failures'
    $alerts = @()
    foreach ($path in $Paths) {
        if (-not (Test-Path $path)) { continue }
        $lines = Get-Content $path -Tail 40
        foreach ($line in $lines) {
            foreach ($pattern in $patterns) {
                if ($line -like "*$pattern*") {
                    $alerts += ("[{0}] {1}" -f ([System.IO.Path]::GetFileName($path)), $line)
                    break
                }
            }
        }
    }
    return $alerts | Select-Object -Unique | Select-Object -Last 8
}

while ($true) {
    Clear-Host

    $extract = Read-JsonSafe -Path $extractState
    $embed = Read-JsonSafe -Path $embedState
    $pipeline = Get-PipelineProc
    $train = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -like '*train_panns_classifier.py*' }
    $downloaders = Get-ProcCount -Pattern '*download_audio_low_resilient.py*'
    $extractors = Get-ProcCount -Pattern '*extract_audio_low_rolling.py*'
    $embedders = Get-ProcCount -Pattern '*extract_embeddings_panns_rolling.py*'
    $alerts = Get-RecentAlerts -Paths @($pipelineLog, $downloadLog, $extractLog, $embedLog, $classifierLog)
    $extractCount = if ($extract) { @($extract.extracted).Count } else { 0 }
    $embedCount = if ($embed) { @($embed.completed_shards).Count } else { 0 }
    $phase = "Download/Extract"
    if ($embedCount -gt 0 -and -not $train) { $phase = "PANN Embeddings" }
    if ($train) { $phase = "Classifier Training" }
    if ((Test-Path $pipelineLog) -and ((Get-Content $pipelineLog -Tail 20) -join "`n") -like '*PIPELINE_COMPLETE*') { $phase = "Complete" }

    Write-Host ""
    Write-Host "Audio-Low -> PANNs Monitor" -ForegroundColor Cyan
    Write-Host "--------------------------"
    [PSCustomObject]@{
        Phase              = $phase
        PipelinePID        = if ($pipeline) { $pipeline.ProcessId } else { "" }
        Downloaders        = $downloaders
        Extractors         = $extractors
        Embedders          = $embedders
        ExtractedShards    = $extractCount
        ExtractPct         = if ($totalShards) { "{0:N1}%" -f (100.0 * $extractCount / $totalShards) } else { "" }
        DeletedTars        = if ($extract) { @($extract.deleted).Count } else { 0 }
        EmbeddedShards     = $embedCount
        EmbedPct           = if ($totalShards) { "{0:N1}%" -f (100.0 * $embedCount / $totalShards) } else { "" }
        DeletedAudioShards = if ($embed) { @($embed.deleted_audio_shards).Count } else { 0 }
        TrainingRunning    = if ($train) { "Yes" } else { "No" }
    } | Format-Table -AutoSize

    Write-Host ""
    Write-Host "Alerts" -ForegroundColor Cyan
    Write-Host "------"
    if ($alerts.Count -gt 0) {
        foreach ($alert in $alerts) {
            Write-Host $alert -ForegroundColor Yellow
        }
    } elseif (-not $pipeline) {
        Write-Host "Pipeline supervisor is not running." -ForegroundColor Yellow
    } else {
        Write-Host "No recent errors detected."
    }

    foreach ($entry in @(
        @{Title="Pipeline"; Path=$pipelineLog},
        @{Title="Download"; Path=$downloadLog},
        @{Title="Extract"; Path=$extractLog},
        @{Title="PANNs Embed"; Path=$embedLog},
        @{Title="Classifier"; Path=$classifierLog}
    )) {
        Write-Host ""
        Write-Host $entry.Title -ForegroundColor Cyan
        Write-Host ("-" * $entry.Title.Length)
        if (Test-Path $entry.Path) {
            Get-Content $entry.Path -Tail 6
        } else {
            Write-Host "No log yet."
        }
    }

    Start-Sleep -Seconds 5
}
