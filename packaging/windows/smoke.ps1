param([string]$Executable)
$ErrorActionPreference = 'Stop'
$variant = if ($Executable) { 'packaged' } else { 'source' }
$env:LOCALAPPDATA = Join-Path $env:RUNNER_TEMP "Aircraft Agent smoke $variant"
$port = 18765
$base = "http://127.0.0.1:$port"
if ($Executable) {
    $launcher = Join-Path $env:RUNNER_TEMP 'Aircraft Agent standalone.exe'
    Copy-Item $Executable $launcher
    $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
    Remove-Item Env:PYTHONHOME,Env:PYTHONPATH -ErrorAction SilentlyContinue
    $demo = @('--demo')
    $web = @('--no-browser', '--port', "$port")
} else {
    $launcher = (Get-Command python).Source
    $script = (Resolve-Path 'packaging/windows/launcher.py').Path
    $demo = @($script, '--demo')
    $web = @('"' + $script + '"', '--no-browser', '--port', "$port")
}
& $launcher @demo
if ($LASTEXITCODE -ne 0) { throw "Offline demo failed ($LASTEXITCODE)" }
$runs = Join-Path $env:LOCALAPPDATA 'Aircraft Agent/outputs/runs'
$run = Get-ChildItem $runs -Directory | Select-Object -First 1
if (-not (Test-Path (Join-Path $run.FullName 'artifacts/report.html'))) {
    throw 'Demo report missing'
}
$process = Start-Process -FilePath $launcher -ArgumentList $web -PassThru -NoNewWindow
try {
    $ready = $false
    for ($attempt = 0; $attempt -lt 90; $attempt++) {
        $process.Refresh()
        if ($process.HasExited) { throw "Server failed ($($process.ExitCode))" }
        try { $ready = (Invoke-WebRequest "$base/" -TimeoutSec 2).StatusCode -eq 200 }
        catch { Start-Sleep -Seconds 1 }
        if ($ready) { break }
    }
    if (-not $ready) { throw 'Server startup timed out' }
    if ((Invoke-WebRequest "$base/workbench-assets/workbench.js").StatusCode -ne 200) { throw 'Missing JS asset' }
    $settingsPage = Invoke-WebRequest "$base/settings/model"
    if ($settingsPage.StatusCode -ne 200 -or $settingsPage.Content -notmatch 'name="model"') {
        throw 'Model settings form missing'
    }
    if ($settingsPage.Headers['Referrer-Policy'] -ne 'same-origin') {
        throw 'Settings form must preserve the same-origin browser Origin header'
    }
    $modelForm = @{
        model = 'aircraft-smoke-model'
        base_url = 'http://127.0.0.1:1/v1'
        api_key = 'aircraft-smoke-key'
    }
    $blocked = Invoke-WebRequest "$base/settings/model" -Method Post -Headers @{Origin = 'null'} -Body $modelForm -SkipHttpErrorCheck
    if ($blocked.StatusCode -ne 403) { throw 'Null-origin model settings submission was accepted' }
    $saved = Invoke-WebRequest "$base/settings/model" -Method Post -Headers @{Origin = $base} -Body $modelForm
    if ($saved.StatusCode -ne 200 -or $saved.Content -notmatch 'aircraft-smoke-model' -or
        $saved.Content -match 'aircraft-smoke-key') { throw 'Model settings were not saved safely' }
    $config = Get-Content (Join-Path $env:LOCALAPPDATA 'Aircraft Agent/model-settings.json') -Raw | ConvertFrom-Json
    if ($config.model -ne 'aircraft-smoke-model') { throw 'Model settings were not persisted' }
    $proof = Invoke-RestMethod "$base/api/runs/$($run.Name)/evidence/verify"
    if ($proof.status -ne 'pass' -or $proof.node_count -lt 2) { throw 'Demo evidence verification failed' }
    $chat = Invoke-RestMethod "$base/api/chats" -Method Post
    $csv = Get-Item 'dataset/last_avg/synthetic_demo.csv'
    Invoke-RestMethod "$base/api/chats/$($chat.id)/attachments" -Method Post -Form @{file = $csv}
    $detail = Invoke-RestMethod "$base/api/chats/$($chat.id)"
    if ($detail.attachments.Count -ne 1) { throw 'CSV upload was not persisted' }
    Write-Host "Windows smoke passed: demo report, $($proof.node_count) evidence nodes, workbench, model settings and CSV upload"
}
finally {
    if (-not $process.HasExited) { taskkill /PID $process.Id /T /F | Out-Null }
}
