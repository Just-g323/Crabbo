@echo off
rem Turns Crabbo on, with a crab next to the clock, and opens the app.
rem If it can't start, this window stays open and says why.
cd /d "%~dp0"
if not exist crabbo.exe call build.bat || (pause & exit /b 1)
crabbo.exe on || (crabbo.exe & pause & exit /b 1)
start "" crabbo-app.exe
