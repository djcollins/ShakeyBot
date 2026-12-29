@echo off
setlocal
for %%D in ("%~dp0..") do set "PROJECT=%%~fD"
wsl.exe -d Ubuntu-24.04 --cd "%PROJECT%" --exec bash training/wsl.sh %*
exit /b %errorlevel%
