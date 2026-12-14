# =====================================================================
# 第二步：修复 conda 激活 + 正确安装 PyTorch (cu126)
# 普通权限运行即可（前提：已用管理员跑过 01-fix-permissions.ps1）
# 用法： powershell -ExecutionPolicy Bypass -File .\02-install-torch.ps1
#        powershell ... -File .\02-install-torch.ps1 -CondaBase "C:\path\to\anaconda3"
# =====================================================================

param([string]$CondaBase = '')

$ErrorActionPreference = 'Stop'

# conda 根目录：优先用参数，其次从 conda 命令反推，最后用 CONDA_PREFIX
if (-not $CondaBase) {
    $condaExe = Get-Command conda -ErrorAction SilentlyContinue
    if ($condaExe) {
        $CondaBase = Split-Path (Split-Path $condaExe.Source -Parent) -Parent
    } elseif ($env:CONDA_PREFIX) {
        $CondaBase = Split-Path $env:CONDA_PREFIX -Parent
    } else {
        Write-Host '找不到 conda，请用 -CondaBase 指定，例如：' -ForegroundColor Red
        Write-Host '  -CondaBase "C:\path\to\anaconda3"' -ForegroundColor Red
        exit 1
    }
}
Write-Host "conda 根目录: $CondaBase" -ForegroundColor DarkGray

$EnvName   = 'ragkb'
$EnvPython = "$CondaBase\envs\$EnvName\python.exe"

function Step($msg) { Write-Host "`n==== $msg ====" -ForegroundColor Cyan }

# ---- 1. 校验前置条件 --------------------------------------------------
Step "检查环境"
if (-not (Test-Path $EnvPython)) {
    Write-Host "[X] 找不到 $EnvPython" -ForegroundColor Red
    exit 1
}
$ver = & $EnvPython -c "import sys;print(sys.version.split()[0])"
Write-Host "ragkb Python : $ver"
if ($ver -notlike '3.11*') {
    Write-Host "[X] ragkb 应该是 3.11，实际 $ver。请重建环境。" -ForegroundColor Red
    exit 1
}

# 检查 site-packages 可写
$sp = "$CondaBase\envs\$EnvName\Lib\site-packages"
$probe = Join-Path $sp ".wprobe_$PID"
try {
    New-Item -ItemType File -Path $probe -Force | Out-Null
    Remove-Item $probe -Force
    Write-Host "site-packages 可写 : OK" -ForegroundColor Green
} catch {
    Write-Host "[X] site-packages 不可写。" -ForegroundColor Red
    Write-Host "    请先用【管理员】运行 01-fix-permissions.ps1" -ForegroundColor Yellow
    exit 1
}

# ---- 2. 永久修复 conda activate --------------------------------------
Step "配置 conda 到 PowerShell profile"
# 注意：本机是 PowerShell 5.1，profile 在 Documents\WindowsPowerShell\
$profileDir = Split-Path -Parent $PROFILE.CurrentUserCurrentHost
if (-not (Test-Path $profileDir)) {
    New-Item -ItemType Directory -Path $profileDir -Force | Out-Null
}

$hookLine = ". `"$CondaBase\shell\condabin\conda-hook.ps1`""
$activateLine = "conda activate $EnvName"

if (Test-Path $PROFILE.CurrentUserCurrentHost) {
    $content = Get-Content $PROFILE.CurrentUserCurrentHost -Raw
} else {
    $content = ''
}

if ($content -notmatch [regex]::Escape('conda-hook.ps1')) {
    Add-Content -Path $PROFILE.CurrentUserCurrentHost -Value "`n# ---- Anaconda (added for ragkb) ----`n$hookLine"
    Write-Host "已写入 conda hook 到 profile" -ForegroundColor Green
} else {
    Write-Host "conda hook 已存在，跳过" -ForegroundColor Yellow
}

Write-Host "profile 路径: $($PROFILE.CurrentUserCurrentHost)"

# ---- 3. 安装 PyTorch -------------------------------------------------
Step "安装 PyTorch 2.14.1 + CUDA 12.6"
Write-Host "这需要下载约 2.5GB，请耐心等待（10-30 分钟，取决于网速）`n" -ForegroundColor Yellow

# 用绝对路径的 python -m pip，避免 PATH 里抓到 base 的 pip
& $EnvPython -m pip install torch torchvision torchaudio `
    --index-url https://download.pytorch.org/whl/cu126 `
    --no-cache-dir

if ($LASTEXITCODE -ne 0) {
    Write-Host "[X] torch 安装失败。" -ForegroundColor Red
    Write-Host "    如果卡在下载，试国内镜像（见 README 的备用方案）" -ForegroundColor Yellow
    exit 1
}

# ---- 4. 验证 ---------------------------------------------------------
Step "验证 GPU"
& $EnvPython -c @"
import torch
print('torch      :', torch.__version__)
print('CUDA 可用  :', torch.cuda.is_available())
print('CUDA 版本  :', torch.version.cuda)
if torch.cuda.is_available():
    print('显卡       :', torch.cuda.get_device_name(0))
    free, total = torch.cuda.mem_get_info()
    print('显存       : %.1f GB 可用 / %.1f GB 总' % (free/1024**3, total/1024**3))
    x = torch.randn(2000, 2000, device='cuda')
    y = x @ x
    torch.cuda.synchronize()
    print('矩阵乘测试 : OK', tuple(y.shape))
"@

if ($LASTEXITCODE -ne 0) {
    Write-Host "[X] 验证失败，请把上面的输出发给我。" -ForegroundColor Red
    exit 1
}

Write-Host "`n[√] 完成。请【开一个新终端】，执行 conda activate ragkb 验证。" -ForegroundColor Green
