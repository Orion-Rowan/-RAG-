# =====================================================================
# 修复 conda 根目录的写权限（Windows + Anaconda 常见坑）
# 需要以【管理员身份】运行本脚本（右键 PowerShell -> 以管理员身份运行）
# 用法： powershell -ExecutionPolicy Bypass -File .\01-fix-permissions.ps1
#        powershell ... -File .\01-fix-permissions.ps1 -Anaconda "C:\path\to\anaconda3"
# =====================================================================

param([string]$Anaconda = '')

$ErrorActionPreference = 'Stop'

# conda 根目录：优先用参数，其次从 conda 命令反推，最后用 CONDA_PREFIX
if (-not $Anaconda) {
    $condaExe = Get-Command conda -ErrorAction SilentlyContinue
    if ($condaExe) {
        $Anaconda = Split-Path (Split-Path $condaExe.Source -Parent) -Parent
    } elseif ($env:CONDA_PREFIX) {
        $Anaconda = Split-Path $env:CONDA_PREFIX -Parent
    } else {
        Write-Host '找不到 conda，请用 -Anaconda 指定，例如：' -ForegroundColor Red
        Write-Host '  -Anaconda "C:\path\to\anaconda3"' -ForegroundColor Red
        exit 1
    }
}

$User    = "$env:USERDOMAIN\$env:USERNAME"

# ---- 0. 确认管理员权限 -----------------------------------------------
$principal = New-Object Security.Principal.WindowsPrincipal(
    [Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Host "[X] 未以管理员身份运行。" -ForegroundColor Red
    Write-Host "    请右键 PowerShell -> '以管理员身份运行'，再执行本脚本。" -ForegroundColor Yellow
    exit 1
}

Write-Host "当前用户 : $User" -ForegroundColor Cyan
Write-Host "Anaconda : $Anaconda`n" -ForegroundColor Cyan

# ---- 1. 确认目录存在 --------------------------------------------------
if (-not (Test-Path $Anaconda)) {
    Write-Host "[X] 找不到 $Anaconda" -ForegroundColor Red
    exit 1
}

# ---- 2. 授权：只给当前用户，仅在这两个目录上 ---------------------------
# 范围刻意收窄到 envs 和 pkgs：
#   envs  —— pip install 需要写入各环境的 site-packages / Scripts
#   pkgs  —— conda install 的包缓存
# 不碰 C:\path\to\anaconda3 根目录（base 环境保持只读，降低误操作风险）
$targets = @(
    "$Anaconda\envs",
    "$Anaconda\pkgs"
)

foreach ($t in $targets) {
    if (-not (Test-Path $t)) {
        Write-Host "[!] 跳过（不存在）: $t" -ForegroundColor Yellow
        continue
    }
    Write-Host "授权 $t ..." -NoNewline
    # /grant:r 替换已有 ACE；OI 对象继承(文件) CI 容器继承(子目录) F 完全控制
    $out = icacls $t /grant "${User}:(OI)(CI)F" /T /C /Q 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host " OK" -ForegroundColor Green
    } else {
        Write-Host " 失败" -ForegroundColor Red
        Write-Host ($out | Out-String) -ForegroundColor DarkGray
    }
}

# ---- 3. 验证 ----------------------------------------------------------
Write-Host "`n---- 验证 ----" -ForegroundColor Cyan
$checks = @(
    "$Anaconda\envs\ragkb\Lib\site-packages",
    "$Anaconda\envs\ragkb\Scripts",
    "$Anaconda\pkgs"
)
$allOk = $true
foreach ($c in $checks) {
    $probe = Join-Path $c ".write_probe_$PID"
    try {
        New-Item -ItemType File -Path $probe -Force | Out-Null
        Remove-Item $probe -Force
        Write-Host ("  [OK]   {0}" -f $c) -ForegroundColor Green
    } catch {
        Write-Host ("  [FAIL] {0}" -f $c) -ForegroundColor Red
        $allOk = $false
    }
}

if ($allOk) {
    Write-Host "`n[√] 权限修复完成。现在可以关闭此窗口，回到普通终端继续。" -ForegroundColor Green
} else {
    Write-Host "`n[X] 仍有目录不可写，请把上面的输出发给我。" -ForegroundColor Red
    exit 1
}
