#ifndef Stage
#error Supply Stage
#endif
[Setup]
AppId=SOMAR-Matrix-Lab
AppName=SOMAR Matrix
AppVersion=1.3.0-rc1
AppPublisher=Felipe Sistemas
DefaultDirName={localappdata}\Programs\SOMAR Matrix
DefaultGroupName=SOMAR Matrix
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputBaseFilename=SOMAR-Matrix-1.3.0-rc1-x64
SetupIconFile={#Stage}\.somar\chat\somar.ico
UninstallDisplayIcon={app}\.somar\chat\somar.ico
Compression=lzma/fast
SolidCompression=yes
WizardStyle=modern
DisableProgramGroupPage=yes
LicenseFile={#Stage}\LICENSE
[Languages]
Name: "ptbr"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"
[Files]
Source: "{#Stage}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
[Icons]
Name: "{userdesktop}\SOMAR Matrix"; Filename: "{app}\SOMAR.exe"; IconFilename: "{app}\.somar\chat\somar.ico"
Name: "{group}\SOMAR Matrix"; Filename: "{app}\SOMAR.exe"; IconFilename: "{app}\.somar\chat\somar.ico"
Name: "{group}\Studio local"; Filename: "{app}\SOMAR.exe"; Parameters: "--studio"; IconFilename: "{app}\.somar\chat\somar.ico"
Name: "{group}\Configurar rede"; Filename: "{app}\SOMAR.exe"; Parameters: "--config"; IconFilename: "{app}\.somar\chat\somar.ico"
[Run]
Filename: "{app}\SOMAR.exe"; Description: "Abrir SOMAR Matrix"; Flags: postinstall nowait skipifsilent
