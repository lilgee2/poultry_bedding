# Poultry Bedding Monitor - Windows CLI Build & Install Script
param (
    [switch]$Install = $false
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

# Locate Gradle
$GradleCandidate = "C:\Users\PC\.gradle\wrapper\dists\gradle-8.7-bin\bhs2wmbdwecv87pi65oeuq5iu\gradle-8.7\bin\gradle.bat"
if (-not (Test-Path $GradleCandidate)) {
    $GradleCandidate = (Get-ChildItem -Path "$env:USERPROFILE\.gradle\wrapper\dists" -Filter "gradle.bat" -Recurse | Select-Object -First 1).FullName
}

if (-not $GradleCandidate) {
    Write-Error "Could not find a local gradle.bat. Please open android-app in Android Studio once to allow it to initialize."
    exit 1
}

# Locate ADB
$AdbPath = "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe"

Write-Host "==========================================================" -ForegroundColor Green
Write-Host " Poultry Bedding Monitor: Building Debug APK (CLI)" -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Green
Write-Host "Using Gradle: $GradleCandidate" -ForegroundColor Cyan
Write-Host "Using Android SDK: $env:LOCALAPPDATA\Android\Sdk" -ForegroundColor Cyan

Set-Location $ScriptDir

# 1. Build APK
Write-Host "`n[1/2] Running assembleDebug..." -ForegroundColor Yellow
& $GradleCandidate assembleDebug --no-daemon

$ApkPath = "$ScriptDir\app\build\outputs\apk\debug\app-debug.apk"
if (Test-Path $ApkPath) {
    $ApkSizeMb = [math]::Round((Get-Item $ApkPath).Length / 1MB, 2)
    Write-Host "`n[SUCCESS] APK Generated Successfully!" -ForegroundColor Green
    Write-Host "Location: $ApkPath ($ApkSizeMb MB)" -ForegroundColor Green

    # 2. Install if requested or if device is connected
    if ($Install -or (Test-Path $AdbPath)) {
        $devices = & $AdbPath devices | Select-String -Pattern "\bdevice\b"
        if ($devices) {
            Write-Host "`n[2/2] Android device detected. Installing APK via ADB..." -ForegroundColor Yellow
            & $AdbPath install -r $ApkPath
            Write-Host "`n[SUCCESS] App installed on device! Launch 'Poultry Bedding Classifier' to begin." -ForegroundColor Green
        } else {
            Write-Host "`nNo Android device attached via USB. Connect your phone with USB Debugging enabled, then run:" -ForegroundColor Cyan
            Write-Host "  $AdbPath install $ApkPath" -ForegroundColor White
        }
    }
} else {
    Write-Error "Build finished but APK was not found at $ApkPath"
}

