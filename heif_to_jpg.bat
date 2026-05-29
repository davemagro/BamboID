@echo off

rem usage
rem heic_to_jpg.bat "src" "dst"

set "SRC=%~1"
set "DST=%~2"

if not exist "%DST%" mkdir "%DST%"

for %%f in ("%SRC%\*.heic") do (
    magick "%%f" "%DST%\%%~nf.jpg"
    echo Converted: %%f -^> "%DST%\%%~nf.jpg"
)

echo Done!