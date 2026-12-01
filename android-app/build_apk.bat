@echo off
setlocal
echo ========================================================
echo  Poultry Bedding Monitor: Building Debug APK (Windows)
echo ========================================================

set "GRADLE_BIN=C:\Users\PC\.gradle\wrapper\dists\gradle-8.7-bin\bhs2wmbdwecv87pi65oeuq5iu\gradle-8.7\bin\gradle.bat"
set "ADB_BIN=C:\Users\PC\AppData\Local\Android\Sdk\platform-tools\adb.exe"

cd /d "%~dp0"

echo [1/2] Building APK...
call "%GRADLE_BIN%" assembleDebug --no-daemon
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Build failed! Check the output above.
    pause
    exit /b %ERRORLEVEL%
)

set "APK_PATH=%~dp0app\build\outputs\apk\debug\app-debug.apk"
if exist "%APK_PATH%" (
    echo.
    echo [SUCCESS] APK Generated at: "%APK_PATH%"
    echo.
    echo [2/2] Checking for connected devices...
    call "%ADB_BIN%" devices
    echo Installing APK to device...
    call "%ADB_BIN%" install -r "%APK_PATH%"
) else (
    echo [ERROR] APK not found at "%APK_PATH%"
)

pause

