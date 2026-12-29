@echo off
rem Builds Crabbo after a change to its code. Needs Rust from https://rustup.rs
rem Turn Crabbo off, and close its window and its crab first.
cd /d "%~dp0"
cargo build --release || exit /b 1
copy /y target\release\crabbo.exe crabbo.exe >nul || exit /b 1
copy /y target\release\crabbo-switch.exe crabbo-switch.exe >nul || exit /b 1
copy /y target\release\crabbo-app.exe crabbo-app.exe >nul || exit /b 1
