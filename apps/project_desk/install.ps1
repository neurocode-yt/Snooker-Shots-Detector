$ErrorActionPreference = 'Stop'
$python = (Get-Command python.exe).Source
& $python -m pip install 'customtkinter==6.0.0'
if ($LASTEXITCODE) { throw 'Could not install CustomTkinter' }
$pythonw = Join-Path (Split-Path $python) 'pythonw.exe'
if (!(Test-Path $pythonw)) { throw 'Use a Windows Python installation with Tk and pythonw.exe' }
$desktop = [Environment]::GetFolderPath('Desktop')
$link = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $desktop 'Project Desk.lnk'))
$link.TargetPath = $pythonw
$link.Arguments = '"' + (Join-Path $PSScriptRoot 'desk.py') + '"'
$link.WorkingDirectory = $PSScriptRoot
$link.IconLocation = (Join-Path $PSScriptRoot 'desk.ico') + ',0'
$link.Save()
