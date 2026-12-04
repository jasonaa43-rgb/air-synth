@echo off
cd /d "%~dp0"
set PY=python
where py >nul 2>nul && set PY=py -3.14
%PY% -m pip install -r requirements.txt
echo.
echo ===== Finished. If you see Error above, take a screenshot. =====
pause
