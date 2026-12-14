@echo off
setlocal
chcp 65001 >nul

set "APP_DIR=C:\Users\Konce\.gemini\antigravity\scratch\lora_cit_planlayici"
set "PYTHON_EXE=C:\Users\Konce\AppData\Local\Programs\Python\Python312\python.exe"

echo [1/3] 8502 portundaki eski Streamlit islemi kontrol ediliyor...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8502 " ^| findstr "LISTENING"') do (
    echo Eski islem kapatiliyor - PID: %%a
    taskkill /F /PID %%a >nul 2>&1
)

echo [2/3] Proje klasorune geciliyor ve sunucu baslatiliyor...
cd /d "%APP_DIR%"
start "LoRa Cit Planlayici (8502)" "%PYTHON_EXE%" -m streamlit run app.py --server.port 8502 --server.headless true

echo [3/3] Tarayici aciliyor (http://localhost:8502)...
ping -n 4 127.0.0.1 >nul
start "" "http://localhost:8502"
endlocal
