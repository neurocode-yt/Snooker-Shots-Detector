$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$python = (Resolve-Path (Join-Path $root '.venv/Scripts/pythonw.exe')).Path
$desktop = [Environment]::GetFolderPath('Desktop')
$link = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $desktop 'Snooker Shorts.lnk'))
$link.TargetPath = $python
$link.Arguments = '"' + (Join-Path $PSScriptRoot 'launch.py') + '"'
$link.WorkingDirectory = $root
$link.Description = 'Create vertical videos from Snooker AI projects or local clips'
$link.IconLocation = 'shell32.dll,115'
$link.Save()
