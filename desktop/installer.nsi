Unicode true
!include MUI2.nsh
!include FileFunc.nsh
!include Sections.nsh
!include x64.nsh
!include LogicLib.nsh

!ifndef FOLDER
  !error "Run desktop/stage.py to prepare verified installation files."
!endif
!define WORK "..\build\reforge\packaging\${FOLDER}"
!define EXE "Forge AI Studio.exe"
!define VERSION "0.3.0"
!define APP "Forge AI Studio ${VERSION} Reforge"
Var Options
Var Locale
Var Action
Name "${APP}"
OutFile "${WORK}\Forge-AI-Studio-${VERSION}-windows-x64.exe"
InstallDir "$LOCALAPPDATA\Programs\Forge AI Studio ${VERSION}"
RequestExecutionLevel user
CRCCheck force
SetCompressor zlib
SetDatablockOptimize on
SetDateSave off
ManifestDPIAware true
VIProductVersion "0.3.0.0"
VIAddVersionKey "ProductName" "Forge AI Studio"
VIAddVersionKey "FileDescription" "${APP} Setup"
VIAddVersionKey "LegalCopyright" "Forge AI Studio contributors"
VIAddVersionKey "FileVersion" "${VERSION}"
!define MUI_ICON "forge.ico"
!define MUI_UNICON "forge.ico"
!define MUI_BGCOLOR "0E0E17"
!define MUI_TEXTCOLOR "F9F6FF"
!define MUI_WELCOMEFINISHPAGE_BITMAP "${WORK}\welcome.bmp"
!define MUI_UNWELCOMEFINISHPAGE_BITMAP "${WORK}\welcome.bmp"
!define MUI_HEADERIMAGE
!define MUI_HEADERIMAGE_RIGHT
!define MUI_HEADERIMAGE_BITMAP "${WORK}\banner.bmp"
!define MUI_HEADERIMAGE_UNBITMAP "${WORK}\banner.bmp"
!define MUI_COMPONENTSPAGE_SMALLDESC
!define MUI_LICENSEPAGE_BGCOLOR "F5F3FF"
!define MUI_WELCOMEPAGE_TITLE "Forge AI Studio$\r$\n0.3.0 Reforge"
!define MUI_WELCOMEPAGE_TEXT "$(intro)"
!define MUI_FINISHPAGE_TEXT "$(finished)"
!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN "$INSTDIR\${EXE}"
!define MUI_FINISHPAGE_RUN_PARAMETERS "--forge-language=$Locale"
!define MUI_FINISHPAGE_SHOWREADME "$INSTDIR\FORGE-GUIDE.md"
!define MUI_FINISHPAGE_SHOWREADME_NOTCHECKED
!define MUI_LANGDLL_ALLLANGUAGES
!define MUI_LANGDLL_WINDOWTITLE "Forge AI Studio · Reforge"
!define MUI_LANGDLL_INFO "$(selectLanguage)"
!insertmacro MUI_RESERVEFILE_LANGDLL
BrandingText "Forge AI Studio    /    0.3.0"
SetFont "Segoe UI" 9
InstallColors F9F6FF 171729
ShowInstDetails nevershow
ShowUninstDetails nevershow

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "$(terms)"
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_UNPAGE_FINISH
!insertmacro MUI_LANGUAGE "English"
!insertmacro MUI_LANGUAGE "Russian"

LicenseLangString terms ${LANG_ENGLISH} "${WORK}\license-ui-en.txt"
LicenseLangString terms ${LANG_RUSSIAN} "${WORK}\license-ui-ru.txt"
LangString selectLanguage ${LANG_ENGLISH} "Choose your language."
LangString selectLanguage ${LANG_RUSSIAN} "Выберите язык."
LangString gpuDescription ${LANG_ENGLISH} "NVIDIA CUDA 13.2 · PyTorch / PyPI · 10 GiB · docs.nvidia.com/cuda/eula"
LangString gpuDescription ${LANG_RUSSIAN} "NVIDIA CUDA 13.2 · PyTorch / PyPI · 10 ГиБ · docs.nvidia.com/cuda/eula"
LangString installing ${LANG_ENGLISH} "Preparing and verifying components…"
LangString installing ${LANG_RUSSIAN} "Подготовка и проверка компонентов…"
LangString removing ${LANG_ENGLISH} "Checking and removing application files…"
LangString removing ${LANG_RUSSIAN} "Проверка и удаление файлов программы…"
LangString intro ${LANG_ENGLISH} "Train local language and image models.$\r$\n$\r$\nSetup verifies 342 MB from GitHub, PyTorch and PyPI or the local Forge-Packages folder. NVIDIA acceleration is optional.$\r$\n$\r$\nChoose a new folder. Your 0.2 installation and library remain available."
LangString intro ${LANG_RUSSIAN} "Обучайте языковые модели и модели для работы с изображениями.$\r$\n$\r$\nМастер проверит 342 МБ файлов из GitHub, PyTorch и PyPI или локальной папки Forge-Packages. CUDA для NVIDIA можно добавить отдельно.$\r$\n$\r$\nВыберите новую папку. Версия 0.2 и её библиотека сохранятся."
LangString finished ${LANG_ENGLISH} "Installed to $INSTDIR.$\r$\n$\r$\nOpen Forge AI Studio.exe there to start the application. Uninstall.exe removes the application and keeps your projects."
LangString finished ${LANG_RUSSIAN} "Программа установлена в $INSTDIR.$\r$\n$\r$\nДля запуска откройте Forge AI Studio.exe в этой папке. Uninstall.exe удалит программу и сохранит ваши проекты."
LangString occupied ${LANG_ENGLISH} "Choose a new local folder with a short path (up to 88 characters). Existing installations are preserved."
LangString occupied ${LANG_RUSSIAN} "Выберите новую папку на локальном диске с путём до 88 символов. Старые установки сохраняются."
LangString busy ${LANG_ENGLISH} "Close the studio and wait for all jobs to finish before removal. Your library stays in place."
LangString busy ${LANG_RUSSIAN} "Перед удалением закройте студию и дождитесь завершения задач. Библиотека сохранится."
LangString gpu ${LANG_ENGLISH} "NVIDIA CUDA 13.2 (2.26 GB, optional)"
LangString gpu ${LANG_RUSSIAN} "NVIDIA CUDA 13.2 (2,26 ГБ, по желанию)"
LangString addGPU ${LANG_ENGLISH} "An existing Reforge installation was found. Verify it and add only NVIDIA CUDA (2.26 GB)? The CPU runtime will stay intact."
LangString addGPU ${LANG_RUSSIAN} "Обнаружена версия Reforge. Проверить её и добавить только NVIDIA CUDA (2,26 ГБ)? Базовая среда CPU сохранится."
LangString fallback ${LANG_ENGLISH} "CUDA could not be activated. The CPU installation is ready. Check the NVIDIA driver, internet access and free space."
LangString fallback ${LANG_RUSSIAN} "CUDA не удалось подключить. Установка для CPU готова. Проверьте драйвер NVIDIA, интернет и свободное место."
LangString runtime ${LANG_ENGLISH} "The runtime check failed. Windows x64 and the Microsoft Visual C++ x64 runtime are required. See the installation guide."
LangString runtime ${LANG_RUSSIAN} "Проверка среды не прошла. Требуются Windows x64 и библиотеки Microsoft Visual C++ x64. См. инструкцию по установке."
LangString space ${LANG_ENGLISH} "Setup requires 3 GiB free on the destination drive plus 10 GiB for optional CUDA. Choose another drive."
LangString space ${LANG_RUSSIAN} "Для установки нужно 3 ГиБ свободного места и ещё 10 ГиБ для CUDA. Выберите другой диск."
LangString offline ${LANG_ENGLISH} "A required archive is missing in Forge-Packages. Add the originals from the release manifests and retry."
LangString offline ${LANG_RUSSIAN} "В Forge-Packages не хватает архива. Добавьте оригинальные файлы из перечня релиза и повторите установку."
LangString integrity ${LANG_ENGLISH} "An archive or file path could not be verified. Check SHA-256, local disk paths and original archives. Setup has stopped."
LangString integrity ${LANG_RUSSIAN} "Не удалось проверить архив или путь к файлу. Сверьте SHA-256, локальные пути и исходные архивы. Установка остановлена."
LangString network ${LANG_ENGLISH} "Download failed. Check HTTPS access to GitHub, PyTorch and PyPI. You can also use the verified offline archives."
LangString network ${LANG_RUSSIAN} "Загрузка прервалась. Проверьте доступ по HTTPS к GitHub, PyTorch и PyPI или используйте заранее проверенные архивы."
LangString failure ${LANG_ENGLISH} "Could not finish the operation. Check write access, available space and the file location. Existing projects are preserved."
LangString failure ${LANG_RUSSIAN} "Не удалось завершить операцию. Проверьте права на запись, свободное место и расположение папки. Существующие проекты сохранены."
LangString cancelled ${LANG_ENGLISH} "Cancelled. Existing installations and projects were left in place."
LangString cancelled ${LANG_RUSSIAN} "Операция отменена. Существующие установки и проекты сохранены."

Function .onInit
  !insertmacro MUI_LANGDLL_DISPLAY
  ${IfNot} ${RunningX64}
    MessageBox MB_ICONSTOP|MB_OK "$(runtime)" /SD IDOK
    Abort
  ${EndIf}
  ; Silent installs are always offline and confined to a fresh sibling of the
  ; installer. They cannot inadvertently upgrade an existing program or profile.
  ${If} ${Silent}
    StrCpy $INSTDIR "$EXEDIR\local"
  ${EndIf}
FunctionEnd

Function un.onInit
  !insertmacro MUI_UNGETLANGUAGE
FunctionEnd

!macro Bootstrap
  InitPluginsDir
  SetOutPath "$PLUGINSDIR\bootstrap"
  File /r "${WORK}\bootstrap\*.*"
  SetOutPath "$PLUGINSDIR"
  File "${WORK}\runtime_setup.pyc"
  File "${WORK}\release.json"
  StrCpy $Options ""
  StrCpy $Locale "en"
  ${If} $LANGUAGE == ${LANG_RUSSIAN}
    StrCpy $Locale "ru"
  ${EndIf}
  ${If} ${Silent}
    StrCpy $Options "--silent"
  ${EndIf}
!macroend

!macro CheckResult
  Pop $0
  ${If} $0 == 20
    MessageBox MB_ICONEXCLAMATION|MB_OK "$(fallback)" /SD IDOK
    SetErrorLevel 20
  ${ElseIf} $0 != 0
    StrCpy $1 "$(failure)"
    ${Switch} $0
      ${Case} 10
        StrCpy $1 "$(occupied)"
        ${Break}
      ${Case} 11
        StrCpy $1 "$(integrity)"
        ${Break}
      ${Case} 12
        StrCpy $1 "$(space)"
        ${Break}
      ${Case} 13
        StrCpy $1 "$(integrity)"
        ${Break}
      ${Case} 14
        StrCpy $1 "$(offline)"
        ${Break}
      ${Case} 15
        StrCpy $1 "$(network)"
        ${Break}
      ${Case} 16
        StrCpy $1 "$(runtime)"
        ${Break}
      ${Case} 17
        StrCpy $1 "$(cancelled)"
        ${Break}
      ${Case} 19
        StrCpy $1 "$(busy)"
        ${Break}
    ${EndSwitch}
    MessageBox MB_ICONEXCLAMATION|MB_OK "$1" /SD IDOK
    SetErrorLevel 1
    ${If} $0 >= 10
    ${AndIf} $0 <= 19
      SetErrorLevel $0
    ${EndIf}
    Abort
  ${EndIf}
!macroend

Section "Forge AI Studio 0.3.0 (CPU)" Core
  SectionIn RO
  AddSize 3145728
  StrLen $1 "$INSTDIR"
  StrCpy $2 "$INSTDIR" 3
  System::Call 'kernel32::GetDriveTypeW(w r2)i.r3'
  ${If} $1 > 88
  ${OrIf} $3 != 3
    MessageBox MB_ICONSTOP|MB_OK "$(occupied)" /SD IDOK
    SetErrorLevel 10
    Abort
  ${EndIf}
  ${DisableX64FSRedirection}
  IfFileExists "$WINDIR\System32\vcruntime140.dll" 0 missing
  IfFileExists "$WINDIR\System32\vcruntime140_1.dll" ready
  missing:
  ${EnableX64FSRedirection}
  MessageBox MB_ICONSTOP|MB_OK "$(runtime)" /SD IDOK
  SetErrorLevel 16
  Abort
  ready:
  ${EnableX64FSRedirection}
SectionEnd

Section /o "$(gpu)" GPU
  AddSize 10485760
SectionEnd

Section "-Setup"
  DetailPrint "$(installing)"
  SetDetailsPrint none
  StrCpy $Action "install"
  ${If} ${FileExists} "$INSTDIR\*.*"
    ${If} ${SectionIsSelected} ${GPU}
    ${AndIf} ${FileExists} "$INSTDIR\.forge-build"
    ${AndIf} ${FileExists} "$INSTDIR\resources\studio\cuda.json"
    ${AndIfNot} ${FileExists} "$INSTDIR\resources\runtime-cuda\*.*"
      MessageBox MB_YESNO|MB_ICONQUESTION "$(addGPU)" /SD IDNO IDYES addSelected
      SetErrorLevel 17
      Abort
      addSelected:
      StrCpy $Action "add-cuda"
    ${Else}
      MessageBox MB_ICONSTOP|MB_OK "$(occupied)" /SD IDOK
      SetErrorLevel 10
      Abort
    ${EndIf}
  ${EndIf}
  !insertmacro Bootstrap
  ${If} $Action == "install"
  SetCompress off
  File "${WORK}\core.zip"
  SetCompress auto
  WriteUninstaller "$PLUGINSDIR\Uninstall.exe"
  ${EndIf}
  ${GetParameters} $R0
  ClearErrors
  ${GetOptions} $R0 "/OFFLINE" $R1
  ${IfNot} ${Errors}
  ${OrIf} ${Silent}
    StrCpy $Options "$Options --offline"
  ${EndIf}
  ${If} ${SectionIsSelected} ${GPU}
    StrCpy $Options "$Options --gpu"
  ${EndIf}
  nsExec::ExecToLog '"$PLUGINSDIR\bootstrap\python.exe" -I -B -X utf8 "$PLUGINSDIR\runtime_setup.pyc" $Action --language $Locale --target "$INSTDIR" --index ${INDEX} --packages "$EXEDIR\Forge-Packages" $Options'
  !insertmacro CheckResult
SectionEnd

!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
  !insertmacro MUI_DESCRIPTION_TEXT ${Core} "Forge AI Studio + Python + PyTorch CPU"
  !insertmacro MUI_DESCRIPTION_TEXT ${GPU} "$(gpuDescription)"
!insertmacro MUI_FUNCTION_DESCRIPTION_END

Section "Uninstall"
  DetailPrint "$(removing)"
  SetDetailsPrint none
  !insertmacro Bootstrap
  nsExec::ExecToLog '"$PLUGINSDIR\bootstrap\python.exe" -I -B -X utf8 "$PLUGINSDIR\runtime_setup.pyc" remove --language $Locale --target "$INSTDIR" --index ${INDEX} $Options'
  !insertmacro CheckResult
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
SectionEnd
