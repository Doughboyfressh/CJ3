@echo off
rem Compile one bootstrap stage from test.cmd. Keep the command separate so
rem cmd.exe does not have to scan the entire test suite for a batch label.
if exist %2 del %2
if exist %2 (echo FAIL could not clear %2 & exit /b 1)
%1 examples\pic.pi %2 %3 >nul
if errorlevel 1 (echo FAIL %1 could not build %2 & exit /b 1)
if not exist %2 (echo FAIL %1 did not write %2 & exit /b 1)
if %~z2 equ 0 (echo FAIL %1 wrote an empty %2 & exit /b 1)
exit /b 0
