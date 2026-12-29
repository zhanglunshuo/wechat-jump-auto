@echo off
chcp 65001 >nul
cd /d "%~dp0src"
python -m PyInstaller --noconfirm --clean --onefile --windowed --name "跳一跳自动连跳" --icon app.ico ^
  --add-data "score_tpl.npz;." --add-data "config_default.json;." ^
  --hidden-import jump --hidden-import detect --hidden-import wutil --hidden-import score --hidden-import learn ^
  app_main.py
if errorlevel 1 (
  echo.
  echo 打包失败，请先执行: pip install pyinstaller opencv-python numpy pillow
  pause
  exit /b 1
)
echo.
echo 打包完成: %cd%\dist\跳一跳自动连跳.exe
pause
