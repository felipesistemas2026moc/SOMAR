/* Unicode, per-user Windows launcher. No shell or network on startup. */
#define UNICODE
#define _UNICODE
#include <windows.h>
#include <wchar.h>
int WINAPI wWinMain(HINSTANCE a,HINSTANCE b,PWSTR args,int show) {
    WCHAR root[2048],cmd[8192],python[2300];
    DWORD len=GetModuleFileNameW(NULL,root,2048);
    if(!len||len>=2048)return 2;
    WCHAR *slash=wcsrchr(root,L'\\');
    if(!slash)return 2;
    *slash=0;
    const WCHAR *module=L"chat_desktop";
    if(!wcscmp(args,L"--studio"))module=L"mesh_studio";
    else if(!wcscmp(args,L"--config"))module=L"mesh_config";
    else if(*args)return 2;
    swprintf(python,2300,L"%ls\\runtime\\pythonw.exe",root);
    swprintf(cmd,8192,L"\"%ls\" -B -E -s \"%ls\\research\\%ls.py\"",python,root,module);
    STARTUPINFOW info={0}; info.cb=sizeof(info);
    PROCESS_INFORMATION proc={0};
    if(!CreateProcessW(python,cmd,NULL,NULL,FALSE,CREATE_NO_WINDOW,NULL,root,&info,&proc)){
        MessageBoxW(NULL,L"Falha ao iniciar. Reinstale o SOMAR Matrix.",L"SOMAR",MB_ICONERROR);
        return 1;
    }
    CloseHandle(proc.hThread);
    CloseHandle(proc.hProcess);
    return 0;
}
