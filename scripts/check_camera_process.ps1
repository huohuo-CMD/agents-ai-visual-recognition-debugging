Write-Host "=== Checking processes using camera ===" -ForegroundColor Cyan

$processes = @("Skype", "Teams", "Zoom", "WeChat", "QQ", "DingTalk", "Feishu", "Lark", "Tencent")

foreach ($p in $processes) {
    $proc = Get-Process -Name $p -ErrorAction SilentlyContinue
    if ($proc) {
        Write-Host "Found: $($proc.Name) (PID: $($proc.Id))" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "=== Common camera-using apps check complete ===" -ForegroundColor Cyan
Write-Host ""
Write-Host "To manually check:"
Write-Host "  1. Press Ctrl+Shift+Esc to open Task Manager"
Write-Host "  2. Look for apps using Camera in Processes tab"
Write-Host "  3. End any app that might be using the camera"