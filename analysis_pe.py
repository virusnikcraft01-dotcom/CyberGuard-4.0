"""Ограниченный разбор PE без загрузки проверяемого файла как программы."""
import math
import os
import subprocess
from collections import Counter
from pathlib import Path
from struct import unpack_from

def entropy(data):
    n = len(data)
    return -sum((k/n)*math.log2(k/n) for k in Counter(data).values()) if n else 0.0

def describe(data):
    if not data.startswith(b'MZ') or len(data)<64:
        return None
    pos = unpack_from('<I',data,60)[0]
    if pos<64 or pos+26>len(data) or data[pos:pos+4]!=b'PE\x00\x00':
        return None
    machine, count = unpack_from('<HH',data,pos+4)
    size, flags, kind = unpack_from('<HHH',data,pos+20)
    start = pos+24+size
    if not 1<=count<=96 or kind not in (267,523) or size< (96 if kind==267 else 112) or start+40*count>len(data):
        return None
    arch = {332:'x86',34404:'x64',43620:'ARM64'}.get(machine,'другая архитектура')
    rwx = broken = 0
    for i in range(count):
        off = start+40*i
        length,ptr = unpack_from('<II',data,off+16)
        attr = unpack_from('<I',data,off+36)[0]
        rwx += int((attr & 0xa0000000)==0xa0000000)
        broken += int(length>0 and ptr+length>len(data))
    return ('DLL' if flags & 8192 else 'PE', arch, count, rwx, broken)

# Возвращаем только известные статусы, без имён, путей и текста ошибок.
STATUS = {
    'ModuleError':'Ошибка загрузки модуля Security',
    'Valid':'Действительна (Valid)', 'NotSigned':'Не подписан',
    'HashMismatch':'Хеш не совпадает', 'NotTrusted':'Нет доверия',
    'UnknownError':'Ошибка проверки Windows (UnknownError)',
    'NotSupportedFileFormat':'Формат не поддерживается',
    'Incompatible':'Несовместимый формат',
    'AccessDenied':'Доступ запрещён','NoCommand':'Команда недоступна',
    'ReadError':'Не удалось прочитать файл','Failed':'Ошибка команды PowerShell'
}
SCRIPT = r"""
$ErrorActionPreference = 'Stop'
try {
    $manifest = "$PSHOME\Modules\Microsoft.PowerShell.Security\Microsoft.PowerShell.Security.psd1"
    if ([System.IO.File]::Exists($manifest)) {
        try { Import-Module -Name $manifest -ErrorAction Stop }
        catch { 'CG:ModuleError'; return }
    }
    $s = Get-AuthenticodeSignature -LiteralPath $env:CG_LOCAL_FILE -ErrorAction Stop
    if ($null -eq $s) { 'CG:ReadError' } else { 'CG:' + [string]$s.Status }
} catch [System.UnauthorizedAccessException] { 'CG:AccessDenied' }
catch [System.Management.Automation.CommandNotFoundException] { 'CG:NoCommand' }
catch [System.IO.IOException] { 'CG:ReadError' }
catch { 'CG:Failed' }
"""

def decoded(result):
    if result.returncode:
        return f'Ошибка запуска команды (код {result.returncode})'
    raw = result.stdout
    if raw.startswith((b'\xff\xfe',b'\xfe\xff')):
        text = raw.decode('utf-16','replace')
    else:
        text = raw.replace(b'\x00',b'').decode('utf-8-sig','replace')
    lines = [v.strip()[3:].strip() for v in text.splitlines() if v.strip().startswith('CG:')]
    if len(lines)!=1:
        return 'Нет однозначного ответа PowerShell'
    return STATUS.get(lines[0],'Неизвестный ответ PowerShell')

def signature(path,info=None):
    if os.name!='nt':
        return 'Только Windows'
    base = os.environ.get('ProgramW6432') or os.environ.get('ProgramFiles')
    options = []
    import psutil
    try:
        for parent in psutil.Process().parents():
            if parent.name().lower() == 'pwsh.exe':
                item = Path(parent.exe())
                if item.is_absolute() and item.name.lower()=='pwsh.exe':
                    options.append(('pwsh из терминала',item))
                break
    except (OSError,psutil.Error):
        pass
    if base and Path(base).is_absolute():
        options.append(('PowerShell 7',Path(base)/'PowerShell/7/pwsh.exe'))
    options.append(('Windows PowerShell', Path(os.environ['SystemRoot'])/'System32/WindowsPowerShell/v1.0/powershell.exe'))
    if base:
        options.extend(('PowerShell 7',f) for f in Path(base).glob('PowerShell/7*/pwsh.exe') if f.is_absolute())
    seen = set()
    answer = 'PowerShell не найден'
    for name,exe in options:
        if exe in seen:
            continue
        seen.add(exe)
        if not exe.is_file():
            continue
        if info is not None:
            info['Среда проверки'] = name
        try:
            result = subprocess.run([str(exe),'-NoLogo','-NoProfile','-NonInteractive','-Command',SCRIPT],
                env=dict(os.environ,CG_LOCAL_FILE=str(path.absolute()),PSModulePath=str(exe.parent/'Modules')),capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW,timeout=12, cwd=str(exe.parent))
            answer = decoded(result)
            if answer not in (STATUS['ModuleError'],STATUS['NoCommand'],STATUS['Failed']) and result.returncode==0:
                return answer
        except subprocess.TimeoutExpired:
            return 'Превышено время ожидания (12 с)'
        except OSError as err:
            answer = f'Сбой запуска PowerShell (код {err.errno})'
    return answer
