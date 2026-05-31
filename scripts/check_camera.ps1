$devices = Get-PnpDevice -Class Camera
foreach ($dev in $devices) {
    Write-Host "Camera: $($dev.FriendlyName)"
    Write-Host "  Status: $($dev.Status)"
    Write-Host "  Present: $($dev.Present)"
}

Write-Host ""
Write-Host "=== Windows Camera Privacy Check ===" -ForegroundColor Cyan
Write-Host ""
Write-Host "Please check settings at:" -ForegroundColor Yellow
Write-Host "  Start -> Settings -> Privacy & Security -> Camera"
Write-Host ""
Write-Host "Ensure these are ON:"
Write-Host "  [ON] Allow apps to access your camera"
Write-Host "  [ON] Allow desktop apps to access your camera"
Write-Host ""

$regPath = "HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam"
if (Test-Path $regPath) {
    $value = (Get-ItemProperty $regPath).Value
    Write-Host "Registry value: $value"
} else {
    Write-Host "Registry key not found"
}