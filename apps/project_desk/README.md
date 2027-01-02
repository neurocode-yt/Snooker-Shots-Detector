# Project Desk

On Windows with Python 3.12 and Tk, run `./install.ps1` from this directory in PowerShell. Open Project Desk on the desktop. Keep the checkout in place or rerun the installer after moving it. Run `python -m unittest test_desk` here for tests.

A fresh profile starts with Snooker Video Editor. Set up the Snooker environment as described in the repository README first. Launch reuses port 8000 if occupied, otherwise it opens start.bat. Close the server window to stop it.

Use Add app for a trusted file, executable or shortcut and Add folder for source trees. Stars mark favorites. Ctrl+F searches the current section. Escape returns to the full library. Use the three dots to rename, inspect, relink or remove a card. Removal leaves files in place.

Back up or transfer the library via `%LOCALAPPDATA%\ProjectDesk\projects.json` with the app closed. Local paths and private repository names stay out of Git. This JSON array contains name, kind, target and optional note, source (folder) and star (boolean). Only import trusted profiles. App and Folder targets are absolute paths. GitHub targets use https://github.com/ URLs. Android targets are installed package IDs separated by spaces, tried in order with adb on PATH and one authorized device connected. This opens the app on the device without installing it.
