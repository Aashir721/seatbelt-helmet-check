@echo off
rem Double-click to start the app. The first run installs what is needed.
cd /d "%~dp0"

rem A PC with its own start script (not part of the repository) uses that
if not exist start_local.ps1 goto environment
powershell -NoProfile -ExecutionPolicy Bypass -File start_local.ps1
goto finished

:environment
if exist .venv\Scripts\python.exe goto packages
py -3.13 -c "pass" >nul 2>&1
if %errorlevel%==0 goto use_launcher
python -c "import sys; sys.exit(sys.version_info[:2] != (3, 13))" >nul 2>&1
if %errorlevel%==0 goto use_python
echo Python 3.13 was not found.
echo Install it from https://www.python.org/downloads/ with "Add python.exe to PATH"
echo ticked, then double-click start.bat again.
goto failed

:use_launcher
echo Creating the virtual environment in .venv ...
py -3.13 -m venv .venv
goto created

:use_python
echo Creating the virtual environment in .venv ...
python -m venv .venv

:created
if not %errorlevel%==0 goto failed

:packages
rem Install again only when requirements.txt has changed
fc /b requirements.txt .venv\installed-requirements.txt >nul 2>&1
if not errorlevel 1 goto models
echo Installing the packages. The first time this takes several minutes ...
.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
if not %errorlevel%==0 goto failed
copy /y requirements.txt .venv\installed-requirements.txt >nul

:models
.venv\Scripts\python.exe scripts\download_models.py
if not %errorlevel%==0 goto failed
echo Starting the app. Press Ctrl+C to stop it.
.venv\Scripts\python.exe main.py

:finished
rem Any other code is an error, a crash (negative) too. -1073741510 is Ctrl+C.
if %errorlevel%==0 exit /b 0
if %errorlevel%==-1073741510 exit /b 0

:failed
echo.
echo Something went wrong. Read the message above.
pause
exit /b 1
