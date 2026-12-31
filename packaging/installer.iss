; Inno Setup recipe for the Windows installer. Installs for the current user, so it needs no
; administrator rights.  iscc /DVersion=1.2.3 packaging\installer.iss
[Setup]
AppId={{6C1A3B0E-7E0B-4E0B-9E57-5B1D1C5A7C0D}
AppName=SketchCAD
AppVersion={#Version}
AppPublisher=SketchCAD
AppPublisherURL=https://github.com/specialk777777777/SketchCAD
DefaultDirName={autopf}\SketchCAD
DefaultGroupName=SketchCAD
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
SetupIconFile=sketchcad.ico
UninstallDisplayIcon={app}\SketchCAD.exe
ChangesAssociations=yes
OutputDir=..\build\release
OutputBaseFilename=SketchCAD-{#Version}-Windows-Setup

[Tasks]
Name: desktopicon; Description: "Create a desktop shortcut"

[InstallDelete]
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\build\out\SketchCAD\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\SketchCAD"; Filename: "{app}\SketchCAD.exe"
Name: "{autodesktop}\SketchCAD"; Filename: "{app}\SketchCAD.exe"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.sketchcad"; ValueType: string; ValueData: "SketchCAD.Project"; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\SketchCAD.Project"; ValueType: string; ValueData: "SketchCAD project"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\SketchCAD.Project\shell\open\command"; ValueType: string; ValueData: """{app}\SketchCAD.exe"" ""%1"""

[Run]
Filename: "{app}\SketchCAD.exe"; Description: "Start SketchCAD"; Flags: nowait postinstall skipifsilent
