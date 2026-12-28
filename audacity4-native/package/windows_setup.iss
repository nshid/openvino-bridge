#ifndef Stage
  #error Stage must point to the prepared package payload.
#endif
#ifndef OutputDir
  #error OutputDir must point to the release directory.
#endif
#ifndef BridgeVersion
  #define BridgeVersion "1.0.0"
#endif

[Setup]
AppId={{E0F95D23-C0DD-40CE-9B64-39747CB95563}
AppName=OpenVINO Bridge for Audacity 4
AppVersion={#BridgeVersion}
VersionInfoVersion={#BridgeVersion}.0
AppPublisher=OpenVINO Bridge
DefaultDirName={localappdata}\OpenVINO-Bridge\package
DisableDirPage=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64os
OutputDir={#OutputDir}
OutputBaseFilename=openvino-bridge-audacity4-{#BridgeVersion}-windows-x64-setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
DisableWelcomePage=no
LicenseFile=../../LICENSE
UsePreviousSetupType=no
AlwaysShowComponentsList=yes
ShowComponentSizes=no
SetupLogging=yes
UninstallDisplayName=OpenVINO Bridge for Audacity 4

[Types]
Name: "recommended"; Description: "Install recommended bridge effects"
Name: "all"; Description: "Install all bridge effects"
Name: "custom"; Description: "Custom installation"; Flags: iscustom

[Components]
Name: "audiosr"; Description: "Audio super resolution models (shared)"; Types: recommended all
Name: "audiosr\basic"; Description: "Basic (General) model"; Types: recommended all
Name: "audiosr\speech"; Description: "Speech model"; Types: recommended all
Name: "audiosr\fp32"; Description: "FP32 DirectML diffusion model (AMD GPU)"; Types: all
Name: "audiosr\fp16"; Description: "FP16 DirectML diffusion model (AMD GPU)"; Types: all
Name: "noise"; Description: "Noise suppression"; Types: recommended all
Name: "noise\deepfilternet3"; Description: "DeepFilterNet3"; Types: recommended all
Name: "noise\deepfilternet2"; Description: "DeepFilterNet2"; Types: recommended all
Name: "noise\denseunet"; Description: "DenseUNet (legacy)"; Types: all
Name: "music"; Description: "Music separation (HTDemucs)"; Types: recommended all
Name: "transcription"; Description: "Whisper transcription"; Types: recommended all
Name: "transcription\base"; Description: "Base"; Types: recommended all
Name: "transcription\small_standard"; Description: "Small"; Types: all
Name: "transcription\small"; Description: "Small English (tinydiarize)"; Types: all
Name: "transcription\medium"; Description: "Medium"; Types: all
Name: "transcription\large_v1"; Description: "Large v1"; Types: all
Name: "transcription\large_v2"; Description: "Large v2"; Types: all
Name: "transcription\large_v3"; Description: "Large v3"; Types: all
Name: "transcription\speaker"; Description: "Speaker turns (small English only)"; Types: all
Name: "musicgen"; Description: "Music generation (shared)"; Types: recommended all
Name: "musicgen\mono"; Description: "Small mono"; Types: recommended all
Name: "musicgen\stereo"; Description: "Small stereo"; Types: all

[Messages]
WizardSelectComponents=Select Effects
SelectComponentsDesc=Which Audacity 4 effects should be configured?
SelectComponentsLabel2=Selected OpenVINO models will be downloaded if missing. AMD DirectML assets are separate.

[Files]
Source: "{#Stage}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion
Source: "detect_installed_components.ps1"; Flags: dontcopy

[Icons]
Name: "{autoprograms}\Configure OpenVINO Bridge for Audacity 4"; Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoExit -NoProfile -ExecutionPolicy Bypass -File ""{app}\audacity4-native\setup_package_windows.ps1"" -AudacityExe ""{code:SelectedAudacity}"" -ExtensionRoot ""{code:SelectedExtensions}"""; WorkingDir: "{app}"

[Code]
type
  TBridgeMessage = record
    Handle: LongWord;
    Msg: LongWord;
    WParam: LongWord;
    LParam: LongInt;
    Time: LongWord;
    X: LongInt;
    Y: LongInt;
  end;

function PeekMessage(var Msg: TBridgeMessage; Handle: LongWord;
  MinFilter, MaxFilter, RemoveFlag: LongWord): Boolean;
  external 'PeekMessageW@user32.dll stdcall';
function TranslateMessage(const Msg: TBridgeMessage): Boolean;
  external 'TranslateMessage@user32.dll stdcall';
function DispatchMessage(const Msg: TBridgeMessage): LongInt;
  external 'DispatchMessageW@user32.dll stdcall';

var
  AudacityPage: TInputFileWizardPage;
  ExtensionsPage: TInputDirWizardPage;
  ModelsPage: TInputDirWizardPage;
  SizeNote: TNewStaticText;
  OriginalTypesChanged: TNotifyEvent;
  LastDetectedExtensions: String;
  RemoveBridgeExtensions: Boolean;
  UninstallExtensionsRoot: String;
  BridgeProgressPage: TOutputProgressWizardPage;
  BridgeDetailsButton: TNewButton;
  BridgeCancelButton: TNewButton;
  BridgeDetailsMemo: TNewMemo;
  BridgeDetailsText: String;
  BridgeTasksDone: Integer;
  BridgeTasksTotal: Integer;
  BridgeProgressLines: Integer;
  BridgeRunning: Boolean;
  BridgeCancelRequested: Boolean;
  BridgeCancelFile: String;
  BridgeSetupExitCode: Integer;

procedure UpdateSizeNote(Sender: TObject); forward;
procedure TypesChanged(Sender: TObject); forward;
procedure ToggleBridgeDetails(Sender: TObject); forward;
procedure OnBridgeOutput(const S: String; const Error, FirstLine: Boolean); forward;
procedure RequestBridgeCancel(Sender: TObject); forward;

function HasExplicitComponentSelection: Boolean;
var
  I: Integer;
  Arg: String;
begin
  Result := False;
  for I := 1 to ParamCount do begin
    Arg := Uppercase(ParamStr(I));
    if (Pos('/TYPE=', Arg) = 1) or (Pos('/COMPONENTS=', Arg) = 1) or
       (Pos('/LOADINF=', Arg) = 1) then begin
      Result := True;
      Exit;
    end;
  end;
end;

procedure SelectInstalledComponents;
var
  OutputFile: String;
  Components: String;
  Lines: TArrayOfString;
  Params: String;
  ResultCode: Integer;
begin
  // Explicit unattended selections must take precedence over detected installs.
  // A silent install with no selection uses its recommended preset.
  if WizardSilent or HasExplicitComponentSelection then Exit;
  if CompareText(LastDetectedExtensions, ExtensionsPage.Values[0]) = 0 then Exit;
  ExtractTemporaryFile('detect_installed_components.ps1');
  OutputFile := ExpandConstant('{tmp}\openvino-bridge-installed-components.txt');
  if FileExists(OutputFile) then DeleteFile(OutputFile);
  Params := '-NoProfile -ExecutionPolicy Bypass -File ' +
    AddQuotes(ExpandConstant('{tmp}\detect_installed_components.ps1')) +
    ' -ExtensionRoot ' + AddQuotes(ExtensionsPage.Values[0]) +
    ' -OutputFile ' + AddQuotes(OutputFile);
  if not Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
    Params, ExpandConstant('{tmp}'), SW_HIDE, ewWaitUntilTerminated, ResultCode) then Exit;
  if ResultCode <> 0 then Exit;
  if not LoadStringsFromFile(OutputFile, Lines) then Exit;
  if GetArrayLength(Lines) = 0 then Exit;
  Components := Lines[0];
  if Components = '' then Exit;
  LastDetectedExtensions := ExtensionsPage.Values[0];
  WizardForm.TypesCombo.ItemIndex := 2;
  TypesChanged(WizardForm.TypesCombo);
  WizardSelectComponents('!audiosr,!audiosr\basic,!audiosr\speech,!audiosr\fp32,!audiosr\fp16,' +
    '!noise,!noise\deepfilternet2,!noise\deepfilternet3,!noise\denseunet,!music,' +
    '!transcription,!transcription\base,!transcription\small_standard,!transcription\small,' +
    '!transcription\medium,!transcription\large_v1,!transcription\large_v2,!transcription\large_v3,' +
    '!transcription\speaker,!musicgen,!musicgen\mono,!musicgen\stereo');
  WizardSelectComponents(Components);
  UpdateSizeNote(nil);
end;

procedure UpdateSizeNote(Sender: TObject);
var
  Bytes: Int64;
  Hundredths: Int64;
  Fraction: String;
begin
  // Reference footprints measured from one complete supported asset set.
  // Existing assets are reused; missing selected OpenVINO assets are fetched.
  Bytes := 0;
  if WizardIsComponentSelected('audiosr') then Bytes := Bytes + 1010172074;
  if WizardIsComponentSelected('audiosr\basic') then Bytes := Bytes + 520888752;
  if WizardIsComponentSelected('audiosr\speech') then Bytes := Bytes + 520888752;
  if WizardIsComponentSelected('audiosr\fp32') then Bytes := Bytes + 1037916765;
  if WizardIsComponentSelected('audiosr\fp16') then Bytes := Bytes + 521093680;
  if WizardIsComponentSelected('noise\deepfilternet3') then Bytes := Bytes + 9045784;
  if WizardIsComponentSelected('noise\deepfilternet2') then Bytes := Bytes + 9700989;
  if WizardIsComponentSelected('noise\denseunet') then Bytes := Bytes + 9315388;
  if WizardIsComponentSelected('music') then Bytes := Bytes + 170747491;
  if WizardIsComponentSelected('transcription') then begin
    if WizardIsComponentSelected('transcription\base') then Bytes := Bytes + 147951465;
    if WizardIsComponentSelected('transcription\small_standard') then Bytes := Bytes + 488000000;
    if WizardIsComponentSelected('transcription\small') then Bytes := Bytes + 487614184;
    if WizardIsComponentSelected('transcription\medium') then Bytes := Bytes + 2763649009;
    if WizardIsComponentSelected('transcription\large_v1') then Bytes := Bytes + 5643116237;
    if WizardIsComponentSelected('transcription\large_v2') then Bytes := Bytes + 5643116237;
    if WizardIsComponentSelected('transcription\large_v3') then Bytes := Bytes + 5644263320;
  end;
  if WizardIsComponentSelected('transcription\speaker') then Bytes := Bytes + 26500000;
  if WizardIsComponentSelected('musicgen') then begin
    Bytes := Bytes + 342495982;
    if WizardIsComponentSelected('musicgen\mono') then Bytes := Bytes + 1220980259;
    if WizardIsComponentSelected('musicgen\stereo') then Bytes := Bytes + 1355200757;
  end;
  Hundredths := (Bytes + 5000000) div 10000000;
  Fraction := IntToStr(Hundredths mod 100);
  if Length(Fraction) < 2 then Fraction := '0' + Fraction;
  SizeNote.Caption := 'Current selection requires approximately at least ' +
    IntToStr(Hundredths div 100) + '.' + Fraction + ' GB.';
end;

procedure TypesChanged(Sender: TObject);
begin
  OriginalTypesChanged(Sender);
  if WizardSetupType(False) = 'custom' then
    WizardForm.SelectComponentsLabel.Caption :=
      'Selected OpenVINO models will be downloaded if missing. AMD DirectML assets are separate.'
  else
    WizardForm.SelectComponentsLabel.Caption :=
      'Review this preset. Choose Custom installation to change effects.';
  UpdateSizeNote(Sender);
end;

procedure ComponentsClicked(Sender: TObject);
begin
  // The built-in type handler restores its fixed component set without
  // disabling the list, so users can still scroll and expand it.
  if WizardSetupType(False) <> 'custom' then
    OriginalTypesChanged(WizardForm.TypesCombo);
  UpdateSizeNote(Sender);
end;

function DetectedAudacity: String;
var
  Candidate: String;
  Drive: Integer;
begin
  Result := '';
  if RegQueryStringValue(HKCU, 'Software\Microsoft\Windows\CurrentVersion\App Paths\Audacity4.exe', '', Candidate) and FileExists(Candidate) then
    Result := Candidate;
  if (Result = '') and RegQueryStringValue(HKLM64, 'Software\Microsoft\Windows\CurrentVersion\App Paths\Audacity4.exe', '', Candidate) and FileExists(Candidate) then
    Result := Candidate;
  if (Result = '') and FileExists(ExpandConstant('{autopf}\Audacity 4\bin\Audacity4.exe')) then
    Result := ExpandConstant('{autopf}\Audacity 4\bin\Audacity4.exe');
  if (Result = '') and FileExists(ExpandConstant('{pf64}\Audacity 4\bin\Audacity4.exe')) then
    Result := ExpandConstant('{pf64}\Audacity 4\bin\Audacity4.exe');
  if Result = '' then
    for Drive := Ord('C') to Ord('Z') do begin
      Candidate := Chr(Drive) + ':\Program Files\Audacity 4\bin\Audacity4.exe';
      if FileExists(Candidate) then begin Result := Candidate; Break; end;
    end;
end;

function CommandLineValue(const Key: String): String;
var
  I: Integer;
  Arg: String;
  Prefix: String;
begin
  Result := '';
  Prefix := '/' + Uppercase(Key) + '=';
  for I := 1 to ParamCount do begin
    Arg := ParamStr(I);
    if Pos(Prefix, Uppercase(Arg)) = 1 then begin
      Result := Copy(Arg, Length(Prefix) + 1, Length(Arg));
      Exit;
    end;
  end;
end;

function HasSelectedEffects: Boolean; forward;

procedure InitializeWizard;
var
  I: Integer;
begin
  BridgeProgressPage := CreateOutputProgressPage('Installing OpenVINO Bridge',
    'Downloading models and configuring the selected Audacity 4 effects.');
  BridgeDetailsButton := TNewButton.Create(BridgeProgressPage);
  BridgeDetailsButton.Parent := BridgeProgressPage.Surface;
  BridgeDetailsButton.Left := 0;
  BridgeDetailsButton.Top := BridgeProgressPage.ProgressBar.Top +
    BridgeProgressPage.ProgressBar.Height + ScaleY(12);
  BridgeDetailsButton.Width := ScaleX(110);
  BridgeDetailsButton.Caption := 'Show details';
  BridgeDetailsButton.OnClick := @ToggleBridgeDetails;
  BridgeCancelButton := TNewButton.Create(BridgeProgressPage);
  BridgeCancelButton.Parent := BridgeProgressPage.Surface;
  BridgeCancelButton.Left := BridgeDetailsButton.Left + BridgeDetailsButton.Width + ScaleX(8);
  BridgeCancelButton.Top := BridgeDetailsButton.Top;
  BridgeCancelButton.Width := ScaleX(110);
  BridgeCancelButton.Caption := 'Cancel install';
  BridgeCancelButton.OnClick := @RequestBridgeCancel;
  BridgeDetailsMemo := TNewMemo.Create(BridgeProgressPage);
  BridgeDetailsMemo.Parent := BridgeProgressPage.Surface;
  BridgeDetailsMemo.Left := 0;
  BridgeDetailsMemo.Top := BridgeDetailsButton.Top + BridgeDetailsButton.Height + ScaleY(6);
  BridgeDetailsMemo.Width := BridgeProgressPage.SurfaceWidth;
  BridgeDetailsMemo.Height := BridgeProgressPage.SurfaceHeight - BridgeDetailsMemo.Top - ScaleY(4);
  BridgeDetailsMemo.ScrollBars := ssVertical;
  BridgeDetailsMemo.WordWrap := True;
  BridgeDetailsMemo.ReadOnly := True;
  BridgeDetailsMemo.Visible := False;
  AudacityPage := CreateInputFilePage(wpSelectDir, 'Audacity 4 location',
    'Select the existing Audacity 4 executable.',
    'The bridge installs into your Audacity 4 user profile. The executable may be on any drive.');
  AudacityPage.Add('Audacity4.exe:', 'Executables (*.exe)|*.exe', '.exe');
  AudacityPage.Values[0] := DetectedAudacity;
  if CommandLineValue('AUDACITYEXE') <> '' then
    AudacityPage.Values[0] := CommandLineValue('AUDACITYEXE');
  ExtensionsPage := CreateInputDirPage(AudacityPage.ID, 'Select Destination Location',
    'Where should the Audacity 4 bridge extensions be installed?',
    'Keep the default unless Audacity 4 uses a different user data directory.', False, '');
  ExtensionsPage.Add('Extensions directory:');
  ExtensionsPage.Values[0] := ExpandConstant('{localappdata}\Audacity\Audacity4\extensions');
  if CommandLineValue('EXTENSIONROOT') <> '' then
    ExtensionsPage.Values[0] := CommandLineValue('EXTENSIONROOT');
  ModelsPage := CreateInputDirPage(ExtensionsPage.ID, 'Select Model Location',
    'Where should the selected OpenVINO models be stored?',
    'Existing model files in this folder are reused. Missing selected models are downloaded and verified.',
    False, '');
  ModelsPage.Add('OpenVINO model directory:');
  ModelsPage.Values[0] := ExpandConstant('{localappdata}\OpenVINO-Bridge\models');
  if CommandLineValue('MODELROOT') <> '' then
    ModelsPage.Values[0] := CommandLineValue('MODELROOT');
  WizardForm.ComponentsDiskSpaceLabel.Visible := False;
  SizeNote := TNewStaticText.Create(WizardForm);
  SizeNote.Parent := WizardForm.SelectComponentsPage;
  SizeNote.Left := WizardForm.ComponentsDiskSpaceLabel.Left;
  SizeNote.Top := WizardForm.ComponentsDiskSpaceLabel.Top - 8;
  SizeNote.Width := WizardForm.ComponentsDiskSpaceLabel.Width;
  SizeNote.Height := 34;
  SizeNote.WordWrap := True;
  for I := 0 to WizardForm.ComponentsList.Items.Count - 1 do begin
    if WizardForm.ComponentsList.ItemCaption[I] = 'Audio super resolution models (shared)' then
      WizardForm.ComponentsList.ItemSubItem[I] := '1.01 GB'
    else if WizardForm.ComponentsList.ItemCaption[I] = 'Basic (General) model' then
      WizardForm.ComponentsList.ItemSubItem[I] := '520.89 MB'
    else if WizardForm.ComponentsList.ItemCaption[I] = 'Speech model' then
      WizardForm.ComponentsList.ItemSubItem[I] := '520.89 MB'
    else if WizardForm.ComponentsList.ItemCaption[I] = 'FP32 DirectML diffusion model (AMD GPU)' then
      WizardForm.ComponentsList.ItemSubItem[I] := '1.04 GB'
    else if WizardForm.ComponentsList.ItemCaption[I] = 'FP16 DirectML diffusion model (AMD GPU)' then
      WizardForm.ComponentsList.ItemSubItem[I] := '521.09 MB'
    else if WizardForm.ComponentsList.ItemCaption[I] = 'DeepFilterNet3' then
      WizardForm.ComponentsList.ItemSubItem[I] := '9.05 MB'
    else if WizardForm.ComponentsList.ItemCaption[I] = 'DeepFilterNet2' then
      WizardForm.ComponentsList.ItemSubItem[I] := '9.70 MB'
    else if WizardForm.ComponentsList.ItemCaption[I] = 'DenseUNet (legacy)' then
      WizardForm.ComponentsList.ItemSubItem[I] := '9.32 MB'
    else if WizardForm.ComponentsList.ItemCaption[I] = 'Music separation (HTDemucs)' then
      WizardForm.ComponentsList.ItemSubItem[I] := '170.75 MB'
    else if WizardForm.ComponentsList.ItemCaption[I] = 'Base' then
      WizardForm.ComponentsList.ItemSubItem[I] := '147.95 MB'
    else if WizardForm.ComponentsList.ItemCaption[I] = 'Small' then
      WizardForm.ComponentsList.ItemSubItem[I] := '488.00 MB'
    else if WizardForm.ComponentsList.ItemCaption[I] = 'Small English (tinydiarize)' then
      WizardForm.ComponentsList.ItemSubItem[I] := '487.61 MB'
    else if WizardForm.ComponentsList.ItemCaption[I] = 'Medium' then
      WizardForm.ComponentsList.ItemSubItem[I] := '2.76 GB'
    else if WizardForm.ComponentsList.ItemCaption[I] = 'Large v1' then
      WizardForm.ComponentsList.ItemSubItem[I] := '5.64 GB'
    else if WizardForm.ComponentsList.ItemCaption[I] = 'Large v2' then
      WizardForm.ComponentsList.ItemSubItem[I] := '5.64 GB'
    else if WizardForm.ComponentsList.ItemCaption[I] = 'Large v3' then
      WizardForm.ComponentsList.ItemSubItem[I] := '5.64 GB'
    else if WizardForm.ComponentsList.ItemCaption[I] = 'Speaker turns (small English only)' then
      WizardForm.ComponentsList.ItemSubItem[I] := '26.50 MB'
    else if WizardForm.ComponentsList.ItemCaption[I] = 'Music generation (shared)' then
      WizardForm.ComponentsList.ItemSubItem[I] := '342.50 MB'
    else if WizardForm.ComponentsList.ItemCaption[I] = 'Small mono' then
      WizardForm.ComponentsList.ItemSubItem[I] := '1.22 GB'
    else if WizardForm.ComponentsList.ItemCaption[I] = 'Small stereo' then
      WizardForm.ComponentsList.ItemSubItem[I] := '1.36 GB';
  end;
  WizardForm.ComponentsList.OnClickCheck := @ComponentsClicked;
  OriginalTypesChanged := WizardForm.TypesCombo.OnChange;
  WizardForm.TypesCombo.OnChange := @TypesChanged;
  if WizardSetupType(False) = 'custom' then
    WizardForm.SelectComponentsLabel.Caption :=
      'Selected OpenVINO models will be downloaded if missing. AMD DirectML assets are separate.'
  else
    WizardForm.SelectComponentsLabel.Caption :=
      'Review this preset. Choose Custom installation to change effects.';
  UpdateSizeNote(nil);
end;

procedure ToggleBridgeDetails(Sender: TObject);
begin
  BridgeDetailsMemo.Visible := not BridgeDetailsMemo.Visible;
  if BridgeDetailsMemo.Visible then begin
    BridgeDetailsMemo.Text := BridgeDetailsText;
    BridgeDetailsMemo.SelStart := Length(BridgeDetailsText);
    BridgeDetailsButton.Caption := 'Hide details';
  end else
    BridgeDetailsButton.Caption := 'Show details';
end;

procedure RequestBridgeCancel(Sender: TObject);
begin
  if not BridgeRunning or BridgeCancelRequested then Exit;
  BridgeCancelRequested := True;
  BridgeCancelButton.Enabled := False;
  BridgeProgressPage.SetText('Canceling installation',
    'Stopping setup and restoring previously installed bridge extensions...');
  if not SaveStringToFile(BridgeCancelFile, 'cancel', False) then
    Log('Could not write bridge cancellation request: ' + BridgeCancelFile);
end;

procedure CancelButtonClick(CurPageID: Integer; var Cancel, Confirm: Boolean);
begin
  if BridgeRunning then begin
    Cancel := False;
    Confirm := False;
    RequestBridgeCancel(nil);
  end;
end;

procedure PumpBridgeMessages;
var
  Msg: TBridgeMessage;
begin
  while PeekMessage(Msg, 0, 0, 0, 1) do begin
    TranslateMessage(Msg);
    DispatchMessage(Msg);
  end;
end;

procedure ReadBridgeProgress(const ProgressFile: String);
var
  Lines: TArrayOfString;
  I: Integer;
begin
  if not FileExists(ProgressFile) then Exit;
  if not LoadStringsFromLockedFile(ProgressFile, Lines) then Exit;
  if GetArrayLength(Lines) < BridgeProgressLines then BridgeProgressLines := 0;
  for I := BridgeProgressLines to GetArrayLength(Lines) - 1 do
    OnBridgeOutput(Lines[I], False, I = 0);
  BridgeProgressLines := GetArrayLength(Lines);
end;

procedure OnBridgeOutput(const S: String; const Error, FirstLine: Boolean);
var
  Value: String;
  Detail: String;
begin
  Log('Bridge setup: ' + S);
  Detail := S;
  if Pos('bridge_total_tasks=', S) = 1 then
    Detail := 'Installation plan: ' + Copy(S, 20, MaxInt) + ' steps'
  else if Pos('bridge_task_done=', S) = 1 then
    Detail := 'Completed: ' + Copy(S, 18, MaxInt)
  else if Pos('bridge_stage=', S) = 1 then
    Detail := 'Working on: ' + Copy(S, 14, MaxInt);
  BridgeDetailsText := BridgeDetailsText + GetDateTimeString('hh:nn:ss', '/', ':') +
    '  ' + Detail + #13#10;
  if Length(BridgeDetailsText) > 40000 then
    Delete(BridgeDetailsText, 1, Length(BridgeDetailsText) - 30000);
  if BridgeDetailsMemo.Visible then begin
    BridgeDetailsMemo.Text := BridgeDetailsText;
    BridgeDetailsMemo.SelStart := Length(BridgeDetailsText);
  end;
  if Pos('bridge_total_tasks=', S) = 1 then begin
    BridgeTasksTotal := StrToIntDef(Copy(S, 20, MaxInt), 1);
    if BridgeTasksTotal < 1 then BridgeTasksTotal := 1;
    BridgeProgressPage.SetProgress(BridgeTasksDone, BridgeTasksTotal);
  end else if Pos('bridge_task_done=', S) = 1 then begin
    BridgeTasksDone := BridgeTasksDone + 1;
    Value := Copy(S, 18, MaxInt);
    if BridgeTasksDone > BridgeTasksTotal then BridgeTasksTotal := BridgeTasksDone;
    BridgeProgressPage.SetProgress(BridgeTasksDone, BridgeTasksTotal);
    BridgeProgressPage.SetText('Completed: ' + Value,
      IntToStr(BridgeTasksDone) + ' of ' + IntToStr(BridgeTasksTotal) + ' steps');
  end else if Pos('bridge_stage=', S) = 1 then begin
    Value := Copy(S, 14, MaxInt);
    BridgeProgressPage.SetText(Value,
      IntToStr(BridgeTasksDone) + ' of ' + IntToStr(BridgeTasksTotal) + ' steps');
  end else if Pos('Fetching ', S) = 1 then
    BridgeProgressPage.SetText('Downloading selected model', S)
  else if Pos('Checking ', S) = 1 then
    BridgeProgressPage.SetText('Configuring selected effect', S);
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if CurPageID = wpSelectComponents then begin
    SelectInstalledComponents;
    UpdateSizeNote(nil);
  end;
  if (CurPageID = wpFinished) and (BridgeSetupExitCode <> 0) then begin
    if BridgeSetupExitCode = 21 then begin
      WizardForm.FinishedHeadingLabel.Caption := 'OpenVINO Bridge setup was canceled';
      WizardForm.FinishedLabel.Caption :=
        'The selected Audacity bridge extensions were restored to their prior state.';
    end else begin
      WizardForm.FinishedHeadingLabel.Caption := 'OpenVINO Bridge setup did not complete';
      WizardForm.FinishedLabel.Caption :=
        'The selected Audacity bridge extensions were restored to their prior state.' + #13#10 +
        'Open the setup log for the error details, then run Setup again.';
    end;
  end;
end;

function GetCustomSetupExitCode: Integer;
begin
  Result := BridgeSetupExitCode;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if CurPageID = AudacityPage.ID then begin
    Result := (CompareText(ExtractFileName(AudacityPage.Values[0]), 'Audacity4.exe') = 0) and FileExists(AudacityPage.Values[0]);
    if not Result then MsgBox('Select an existing Audacity4.exe.', mbError, MB_OK);
  end;
  if CurPageID = ExtensionsPage.ID then begin
    Result := CompareText(ExtractFileName(RemoveBackslashUnlessRoot(ExtensionsPage.Values[0])), 'extensions') = 0;
    if not Result then MsgBox('Select the Audacity 4 extensions directory (ending in extensions).', mbError, MB_OK);
  end;
  if CurPageID = ModelsPage.ID then begin
    Result := ModelsPage.Values[0] <> '';
    if not Result then MsgBox('Select a directory for OpenVINO models.', mbError, MB_OK);
  end;
  if CurPageID = wpSelectComponents then begin
    Result := HasSelectedEffects;
    if not Result then MsgBox('Select at least one effect.', mbError, MB_OK);
    if Result and WizardIsComponentSelected('audiosr') and
       not (WizardIsComponentSelected('audiosr\basic') or
            WizardIsComponentSelected('audiosr\speech')) then begin
      Result := False;
      MsgBox('Select at least one AudioSR model.', mbError, MB_OK);
    end;
    if Result and not WizardIsComponentSelected('audiosr\basic') and
       (WizardIsComponentSelected('audiosr\fp32') or
        WizardIsComponentSelected('audiosr\fp16')) then begin
      Result := False;
      MsgBox('DirectML FP32/FP16 diffusion requires the Basic AudioSR model.', mbError, MB_OK);
    end;
    if Result and WizardIsComponentSelected('noise') and
       not (WizardIsComponentSelected('noise\deepfilternet2') or
            WizardIsComponentSelected('noise\deepfilternet3') or
            WizardIsComponentSelected('noise\denseunet')) then begin
      Result := False;
      MsgBox('Select at least one noise suppression model.', mbError, MB_OK);
    end;
    if Result and WizardIsComponentSelected('transcription') and
       not (WizardIsComponentSelected('transcription\base') or
            WizardIsComponentSelected('transcription\small') or
            WizardIsComponentSelected('transcription\small_standard') or
            WizardIsComponentSelected('transcription\medium') or
            WizardIsComponentSelected('transcription\large_v1') or
            WizardIsComponentSelected('transcription\large_v2') or
            WizardIsComponentSelected('transcription\large_v3')) then begin
      Result := False;
      MsgBox('Select a Whisper transcription model.', mbError, MB_OK);
    end;
    if Result and WizardIsComponentSelected('transcription\speaker') and
       not WizardIsComponentSelected('transcription\small') then begin
      Result := False;
      MsgBox('Speaker turns require Small English (tinydiarize).', mbError, MB_OK);
    end;
    if Result and WizardIsComponentSelected('musicgen') and
       not WizardIsComponentSelected('musicgen\mono') then begin
      Result := False;
      MsgBox('Music generation currently requires Small mono, including when Small stereo is selected.', mbError, MB_OK);
    end;
  end;
end;

function SelectedAudacity(Param: String): String;
begin
  Result := AudacityPage.Values[0];
end;

function SelectedExtensions(Param: String): String;
begin
  Result := ExtensionsPage.Values[0];
end;

function SelectedModels(Param: String): String;
begin
  Result := ModelsPage.Values[0];
end;

function SelectedEffects(Param: String): String;
begin
  Result := '';
  if WizardIsComponentSelected('audiosr') then Result := Result + 'AudioSR,';
  if WizardIsComponentSelected('noise') then Result := Result + 'NoiseSuppression,';
  if WizardIsComponentSelected('music') then Result := Result + 'MusicSeparation,';
  if WizardIsComponentSelected('transcription') then Result := Result + 'Transcription,';
  if WizardIsComponentSelected('musicgen') then Result := Result + 'MusicGeneration,';
  if Length(Result) > 0 then Delete(Result, Length(Result), 1);
end;

function HasSelectedEffects: Boolean;
begin
  Result := SelectedEffects('') <> '';
end;

function AudioSrPrecisionChoice(Param: String): String;
begin
  Result := '';
  if WizardIsComponentSelected('audiosr\fp32') then Result := Result + 'fp32,';
  if WizardIsComponentSelected('audiosr\fp16') then Result := Result + 'fp16,';
  if Length(Result) > 0 then Delete(Result, Length(Result), 1);
end;

function AudioSrModelChoice(Param: String): String;
begin
  Result := '';
  if WizardIsComponentSelected('audiosr\basic') then Result := Result + 'basic,';
  if WizardIsComponentSelected('audiosr\speech') then Result := Result + 'speech,';
  if Length(Result) > 0 then Delete(Result, Length(Result), 1);
end;

function StereoChoice(Param: String): String;
begin
  if WizardIsComponentSelected('musicgen\stereo') then Result := 'Enable'
  else Result := 'Disable';
end;

function SpeakerChoice(Param: String): String;
begin
  if WizardIsComponentSelected('transcription\speaker') then Result := 'Enable'
  else Result := 'Disable';
end;

function WhisperChoice(Param: String): String;
begin
  Result := '';
  if WizardIsComponentSelected('transcription\base') then Result := Result + 'Base,';
  if WizardIsComponentSelected('transcription\small_standard') then Result := Result + 'Small,';
  if WizardIsComponentSelected('transcription\small') then Result := Result + 'SmallEnglish,';
  if WizardIsComponentSelected('transcription\medium') then Result := Result + 'Medium,';
  if WizardIsComponentSelected('transcription\large_v1') then Result := Result + 'LargeV1,';
  if WizardIsComponentSelected('transcription\large_v2') then Result := Result + 'LargeV2,';
  if WizardIsComponentSelected('transcription\large_v3') then Result := Result + 'LargeV3,';
  if Length(Result) > 0 then Delete(Result, Length(Result), 1);
end;

function NoiseChoice(Param: String): String;
begin
  Result := '';
  if WizardIsComponentSelected('noise\deepfilternet3') then Result := Result + 'deepfilternet3,';
  if WizardIsComponentSelected('noise\deepfilternet2') then Result := Result + 'deepfilternet2,';
  if WizardIsComponentSelected('noise\denseunet') then Result := Result + 'denseunet,';
  if Length(Result) > 0 then Delete(Result, Length(Result), 1);
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Params: String;
  ResultCode: Integer;
  BridgeLogDir: String;
  ProgressFile: String;
  StatusFile: String;
  StatusLines: TArrayOfString;
  RunID: String;
begin
  if (CurStep <> ssPostInstall) or (not HasSelectedEffects) then Exit;
  BridgeLogDir := ExpandConstant('{localappdata}\OpenVINO-Bridge\setup-logs');
  if not ForceDirectories(BridgeLogDir) then begin
    SuppressibleMsgBox('Could not create bridge log directory: ' + BridgeLogDir, mbError, MB_OK, IDOK);
    BridgeSetupExitCode := 20;
    Exit;
  end;
  RunID := GetDateTimeString('yyyymmdd-hhnnss', '/', ':');
  Log('Bridge setup run ID: ' + RunID);
  ProgressFile := AddBackslash(BridgeLogDir) + 'progress-' + RunID + '.log';
  StatusFile := AddBackslash(BridgeLogDir) + 'status-' + RunID + '.txt';
  BridgeCancelFile := AddBackslash(BridgeLogDir) + 'cancel-' + RunID + '.flag';
  Params := '-NoProfile -ExecutionPolicy Bypass -File ' +
    AddQuotes(ExpandConstant('{app}\audacity4-native\package\windows_setup_launcher.ps1')) +
    ' -AudacityExe ' + AddQuotes(SelectedAudacity('')) +
    ' -ExtensionRoot ' + AddQuotes(SelectedExtensions('')) +
    ' -ModelRoot ' + AddQuotes(SelectedModels('')) +
    ' -EffectList ' + AddQuotes(SelectedEffects('')) +
    ' -MusicGenStereo ' + AddQuotes(StereoChoice('')) +
    ' -WhisperSpeakerTurns ' + AddQuotes(SpeakerChoice('')) +
    ' -ProgressFile ' + AddQuotes(ProgressFile) +
    ' -StatusFile ' + AddQuotes(StatusFile) +
    ' -CancelFile ' + AddQuotes(BridgeCancelFile);
  if AudioSrModelChoice('') <> '' then
    Params := Params + ' -AudioSrModelList ' + AddQuotes(AudioSrModelChoice(''));
  if AudioSrPrecisionChoice('') <> '' then
    Params := Params + ' -AudioSrPrecisionList ' + AddQuotes(AudioSrPrecisionChoice(''));
  if NoiseChoice('') <> '' then
    Params := Params + ' -NoiseModelList ' + AddQuotes(NoiseChoice(''));
  if WhisperChoice('') <> '' then
    Params := Params + ' -WhisperModelList ' + AddQuotes(WhisperChoice(''));
  SaveStringToFile(AddBackslash(BridgeLogDir) + 'installer-launch.txt',
    'Bridge setup command:' + #13#10 + Params + #13#10, False);
  Log('Starting bridge setup with parameters: ' + Params);
  BridgeTasksDone := 0;
  BridgeTasksTotal := 1;
  BridgeDetailsText := '';
  BridgeDetailsMemo.Text := '';
  BridgeProgressLines := 0;
  BridgeRunning := True;
  BridgeCancelRequested := False;
  BridgeCancelButton.Enabled := True;
  BridgeProgressPage.SetText('Starting bridge setup', 'Preparing selected effects');
  BridgeProgressPage.SetProgress(0, 0);
  BridgeProgressPage.Show;
  try
  if not Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
    Params, ExpandConstant('{app}'), SW_HIDE, ewNoWait, ResultCode) then begin
    SuppressibleMsgBox('Bridge setup could not start: ' + SysErrorMessage(ResultCode) + #13#10 +
      'Installer log: ' + ExpandConstant('{log}'), mbError, MB_OK, IDOK);
    BridgeSetupExitCode := 20;
    Exit;
  end;
  ResultCode := -1;
  while ResultCode = -1 do begin
    PumpBridgeMessages;
    ReadBridgeProgress(ProgressFile);
    if FileExists(StatusFile) and LoadStringsFromLockedFile(StatusFile, StatusLines) then
      if GetArrayLength(StatusLines) > 0 then
        ResultCode := StrToIntDef(Trim(StatusLines[0]), -1);
    Sleep(150);
  end;
  ReadBridgeProgress(ProgressFile);
  finally
    BridgeRunning := False;
    BridgeProgressPage.Hide;
  end;
  if ResultCode <> 0 then begin
    if BridgeCancelRequested then
      BridgeSetupExitCode := 21
    else begin
      BridgeSetupExitCode := 20;
      SuppressibleMsgBox('Bridge setup failed (exit ' + IntToStr(ResultCode) + ').' + #13#10 +
        'Bridge log: ' + BridgeLogDir + #13#10 +
        'Installer log: ' + ExpandConstant('{log}'), mbError, MB_OK, IDOK);
    end;
    Exit;
  end;
  RegWriteStringValue(HKCU, 'Software\OpenVINOBridgeAudacity4', 'ExtensionsRoot', SelectedExtensions(''));
end;

function InitializeUninstall: Boolean;
var
  Name: String;
  Candidate: String;
  I: Integer;
  Found: Boolean;
begin
  Result := True;
  RemoveBridgeExtensions := False;
  if not RegQueryStringValue(HKCU, 'Software\OpenVINOBridgeAudacity4',
    'ExtensionsRoot', UninstallExtensionsRoot) then
    UninstallExtensionsRoot := ExpandConstant('{localappdata}\Audacity\Audacity4\extensions');
  if CompareText(ExtractFileName(RemoveBackslashUnlessRoot(UninstallExtensionsRoot)),
    'extensions') <> 0 then Exit;
  Found := False;
  for I := 0 to 4 do begin
    case I of
      0: Name := 'openvino-bridge';
      1: Name := 'openvino-bridge-noise-suppression';
      2: Name := 'openvino-bridge-music-separation';
      3: Name := 'openvino-bridge-transcription';
      4: Name := 'openvino-bridge-music-generation';
    end;
    Candidate := AddBackslash(UninstallExtensionsRoot) + Name;
    if FileExists(AddBackslash(Candidate) + 'bridge_config.json') then Found := True;
  end;
  if Found and (not UninstallSilent) then
    RemoveBridgeExtensions := MsgBox(
      'Also remove the OpenVINO Bridge extensions from Audacity 4?' + #13#10 +
      'Model files, Python environments, generated audio, and job logs will be kept.',
      mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Name: String;
  Candidate: String;
  I: Integer;
begin
  if CurUninstallStep <> usUninstall then Exit;
  RegDeleteKeyIncludingSubkeys(HKCU, 'Software\OpenVINOBridgeAudacity4');
  if not RemoveBridgeExtensions then Exit;
  for I := 0 to 4 do begin
    case I of
      0: Name := 'openvino-bridge';
      1: Name := 'openvino-bridge-noise-suppression';
      2: Name := 'openvino-bridge-music-separation';
      3: Name := 'openvino-bridge-transcription';
      4: Name := 'openvino-bridge-music-generation';
    end;
    Candidate := AddBackslash(UninstallExtensionsRoot) + Name;
    if FileExists(AddBackslash(Candidate) + 'bridge_config.json') then
      if not DelTree(Candidate, True, True, True) then
        Log('Could not remove bridge extension: ' + Candidate);
  end;
end;
