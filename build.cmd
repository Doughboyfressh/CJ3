@echo off
rem Build Pi -- no Rust anywhere. seed\pic.exe is Pi's own compiler (written in Pi, compiled by itself).
rem It compiles examples\pic.pi twice so the compiler in use always has the current source's code generation
rem (one pass from an older seed gives the new logic but the old code), then compiles whatever you name.
rem Usage:
rem   build.cmd                     build out\pic.exe from examples\pic.pi
rem   build.cmd prog.pi             compile prog.pi -> out\<prog>.exe
rem   build.cmd prog.pi out.exe     compile prog.pi -> out.exe
rem   build.cmd prog.pi out linux   the same program for Linux (pic cross-compiles either way)
rem   build.cmd reseed              after editing pic.pi: run test.cmd and, if it passes, make the new compilers the
rem                                 seeds (seed\pic.exe for Windows and seed\pic for Linux)
setlocal
cd /d "%~dp0"
if not exist out mkdir out
if /i "%~1"=="reseed" goto reseed
rem never let a compiler left from an earlier build pass for this one
if exist out\pic1.exe del out\pic1.exe
if exist out\pic.exe del out\pic.exe
if exist out\pic1.exe exit /b 1
if exist out\pic.exe exit /b 1
seed\pic.exe examples\pic.pi out\pic1.exe >nul
if errorlevel 1 (echo build: the seed failed to compile the compiler & exit /b 1)
if not exist out\pic1.exe (echo build: the seed failed to compile the compiler & exit /b 1)
out\pic1.exe examples\pic.pi out\pic.exe >nul
if errorlevel 1 (echo build: the compiler failed to compile itself & exit /b 1)
if not exist out\pic.exe (echo build: the compiler failed to compile itself & exit /b 1)
if "%~1"=="" ( echo Built out\pic.exe & exit /b 0 )
set "OUT=%~2"
if "%OUT%"=="" set "OUT=out\%~n1.exe"
if exist "%OUT%" del "%OUT%"
if "%~3"=="" (out\pic.exe "%~1" "%OUT%" >nul) else (out\pic.exe "%~1" "%OUT%" %~3 >nul)
if exist "%OUT%" (echo Built %OUT% & exit /b 0)
echo build: %~1 did not compile
exit /b 1

:reseed
call "%~dp0test.cmd"
if errorlevel 1 (echo reseed: the suite failed, the seeds are unchanged & exit /b 1)
rem Verify both copies before replacing either working compiler.
set "stage=seed\.reseed-%RANDOM%-%RANDOM%"
mkdir "%stage%" || exit /b 1
copy /b /y out\t_g2.exe "%stage%\pic.exe" >nul || goto reseed_failed
copy /b /y out\t_gl "%stage%\pic" >nul || goto reseed_failed
fc /b out\t_g2.exe "%stage%\pic.exe" >nul || goto reseed_failed
fc /b out\t_gl "%stage%\pic" >nul || goto reseed_failed
copy /b /y seed\pic.exe "%stage%\previous" >nul || goto reseed_failed
fc /b seed\pic.exe "%stage%\previous" >nul || goto reseed_failed
move /y "%stage%\pic.exe" seed\pic.exe >nul || goto reseed_failed
move /y "%stage%\pic" seed\pic >nul || goto restore_seed
del "%stage%\previous"
rmdir "%stage%"
fc /b out\t_g2.exe seed\pic.exe >nul || goto reseed_failed
fc /b out\t_gl seed\pic >nul || goto reseed_failed
echo reseed: seed\pic.exe and seed\pic are now the compilers built from the current examples\pic.pi
exit /b 0

:restore_seed
move /y "%stage%\previous" seed\pic.exe >nul && goto reseed_failed
echo reseed: recover seed\pic.exe from %stage%\previous
exit /b 1

:reseed_failed
if exist "%stage%" rmdir /s /q "%stage%"
echo reseed: failed to install and verify both compilers
exit /b 1
