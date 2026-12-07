; CrackPre 安裝檔。由 installer\build_installer.py 呼叫，不要直接編譯：
;   ISCC /DAppVersion=3.7.1 /DStageDir=...\build\stage /DOutputDir=...\dist CrackPre.iss
;
; 安裝到使用者自己的資料夾（不需要系統管理員權限）。App 第一次開啟時會用 pip
; 把 PyTorch 裝進 {app}\python，裝在 Program Files 會因為沒有寫入權限而失敗。

#ifndef AppVersion
  #error 請用 build_installer.py 建置（缺少 AppVersion）
#endif

[Setup]
AppId={{6B1E2C7A-4F3D-4E8B-9A51-C2D7E0F3A914}
AppName=CrackPre
AppVersion={#AppVersion}
AppVerName=CrackPre {#AppVersion}
AppPublisher=CrackPre
DefaultDirName={localappdata}\Programs\CrackPre
DefaultGroupName=CrackPre
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir={#OutputDir}
OutputBaseFilename=CrackPre-Setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
UninstallDisplayName=CrackPre {#AppVersion}
CloseApplications=yes

[Languages]
#ifexist "compiler:Languages\ChineseTraditional.isl"
Name: "zh_tw"; MessagesFile: "compiler:Languages\ChineseTraditional.isl"
#endif
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\CrackPre"; Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\app\main.py"""; WorkingDir: "{app}\app"
Name: "{group}\{cm:UninstallProgram,CrackPre}"; Filename: "{uninstallexe}"
Name: "{userdesktop}\CrackPre"; Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\app\main.py"""; WorkingDir: "{app}\app"; Tasks: desktopicon

[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\app\main.py"""; WorkingDir: "{app}\app"; Description: "{cm:LaunchProgram,CrackPre}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; App 執行後才產生的東西：下載的模型、pip 裝的 PyTorch、bytecode 快取。
; 使用者的設定與命中結果在 %APPDATA%\CrackPre，刻意保留。
Type: filesandordirs; Name: "{app}\app\models"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\app"
