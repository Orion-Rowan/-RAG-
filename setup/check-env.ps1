# =====================================================================
# 环境自检：一次性检查 ragkb 环境的全部健康项
# 普通权限运行即可
# 用法： powershell -ExecutionPolicy Bypass -File .\check-env.ps1
#        powershell ... -File .\check-env.ps1 -CondaBase "C:\path\to\anaconda3"
# =====================================================================

param([string]$CondaBase = '')

$ErrorActionPreference = 'Continue'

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

$EnvName   = 'ragkb'
$EnvPython = "$CondaBase\envs\$EnvName\python.exe"
$EnvSp     = "$CondaBase\envs\$EnvName\Lib\site-packages"

$script:pass = 0
$script:fail = 0

function Check($name, $ok, $detail) {
    if ($ok) {
        Write-Host ("  [OK]   {0,-28} {1}" -f $name, $detail) -ForegroundColor Green
        $script:pass++
    } else {
        Write-Host ("  [FAIL] {0,-28} {1}" -f $name, $detail) -ForegroundColor Red
        $script:fail++
    }
}

Write-Host "`n===== ragkb 环境自检 =====" -ForegroundColor Cyan
Write-Host "用户 : $env:USERNAME"
Write-Host "时间 : $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"

# ---- 1. 解释器 -------------------------------------------------------
Write-Host "`n[1] Python 解释器" -ForegroundColor Cyan
Check "python.exe 存在" (Test-Path $EnvPython) $EnvPython

if (Test-Path $EnvPython) {
    $ver = & $EnvPython -c "import sys;print(sys.version.split()[0])" 2>&1
    Check "版本为 3.11" ($ver -like '3.11*') $ver
}

# ---- 2. 写权限 -------------------------------------------------------
Write-Host "`n[2] 写权限（问题 2）" -ForegroundColor Cyan
$probe = Join-Path $EnvSp ".probe_$PID"
$writable = $false
try {
    New-Item -ItemType File -Path $probe -Force -ErrorAction Stop | Out-Null
    Remove-Item $probe -Force
    $writable = $true
} catch { }
Check "site-packages 可写" $writable $EnvSp
if (-not $writable) {
    Write-Host "         -> 用管理员运行 01-fix-permissions.ps1" -ForegroundColor Yellow
}

# ---- 3. conda 激活 ---------------------------------------------------
Write-Host "`n[3] conda 激活（问题 1）" -ForegroundColor Cyan
$hookExists = Test-Path "$CondaBase\shell\condabin\conda-hook.ps1"
Check "conda-hook.ps1 存在" $hookExists "$CondaBase\shell\condabin"

$profilePath = $PROFILE.CurrentUserCurrentHost
$profileConfigured = $false
if (Test-Path $profilePath) {
    $c = Get-Content $profilePath -Raw
    $profileConfigured = ($c -match [regex]::Escape('conda-hook.ps1'))
}
Check "profile 已配置 hook" $profileConfigured $profilePath
if (-not $profileConfigured) {
    Write-Host "         -> 运行 02-install-torch.ps1 自动配置" -ForegroundColor Yellow
}

# 当前会话是否真的在 ragkb
$curExe = & python -c "import sys;print(sys.executable)" 2>&1
Check "当前 shell 在 ragkb" ($curExe -like "*envs\$EnvName*") $curExe

# ---- 4. PyTorch ------------------------------------------------------
Write-Host "`n[4] PyTorch / CUDA" -ForegroundColor Cyan
$torchInfo = & $EnvPython -c @"
import sys
try:
    import torch
    print('VERSION=' + torch.__version__)
    print('CUDA=' + str(torch.cuda.is_available()))
    if torch.cuda.is_available():
        print('DEV=' + torch.cuda.get_device_name(0))
        free, total = torch.cuda.mem_get_info()
        print('VRAM=%.1f/%.1f' % (free/1024**3, total/1024**3))
        x = torch.randn(1000, 1000, device='cuda'); y = x @ x
        torch.cuda.synchronize()
        print('MATMUL=OK')
except ImportError:
    print('VERSION=NONE')
"@ 2>&1

# 从输出里取 KEY=VALUE；找不到时返回空串（torch 未装时不会报 null 方法错误）
function Get-Info($text, $key) {
    $line = $text | Where-Object { $_ -match "^$key=" } | Select-Object -First 1
    if ($line) { return ($line -replace "^$key=", '').Trim() }
    return ''
}

$tVer  = Get-Info $torchInfo 'VERSION'
$tCuda = Get-Info $torchInfo 'CUDA'
$tDev  = Get-Info $torchInfo 'DEV'
$tVram = Get-Info $torchInfo 'VRAM'
$tMm   = Get-Info $torchInfo 'MATMUL'

Check "torch 已安装" ($tVer -and $tVer -ne 'NONE') $tVer
Check "CUDA 可用" ($tCuda -eq 'True') $tCuda
Check "显卡识别" ([bool]$tDev) $tDev
Check "显存可用" ([bool]$tVram) $tVram
Check "GPU 算力测试" ($tMm -eq 'OK') $tMm

if ($tVer -match '\+cu(\d+)') {
    Write-Host ("         构建: cu{0}" -f $Matches[1]) -ForegroundColor DarkGray
}

# ---- 5. 关键依赖 -----------------------------------------------------
Write-Host "`n[5] 项目依赖（未装属正常，按需安装）" -ForegroundColor Cyan
$deps = @{
    'fastapi'             = 'fastapi'
    'pydantic'            = 'pydantic'
    'sentence-transformers' = 'sentence_transformers'
    'qdrant-client'       = 'qdrant_client'
    'jieba'               = 'jieba'
    'rank-bm25'           = 'rank_bm25'
    'docling'             = 'docling'
    'streamlit'           = 'streamlit'
    'psycopg'             = 'psycopg'
}
foreach ($k in $deps.Keys | Sort-Object) {
    $mod = $deps[$k]
    $r = & $EnvPython -c "import importlib.util,sys;sys.exit(0 if importlib.util.find_spec('$mod') else 1)" 2>&1
    $has = ($LASTEXITCODE -eq 0)
    if ($has) {
        Write-Host ("  [ OK ] {0}" -f $k) -ForegroundColor Green
    } else {
        Write-Host ("  [ -- ] {0}" -f $k) -ForegroundColor DarkGray
    }
}

# ---- 6. 汇总 ---------------------------------------------------------
Write-Host "`n===== 汇总 =====" -ForegroundColor Cyan
Write-Host ("通过 {0} 项 / 失败 {1} 项" -f $script:pass, $script:fail) -ForegroundColor $(if ($script:fail -eq 0) { 'Green' } else { 'Yellow' })

if ($script:fail -eq 0) {
    Write-Host "`n[√] 环境健康，可以开始 Week 1 的数据解析工作了。" -ForegroundColor Green
} else {
    Write-Host "`n[!] 有未通过项，请对照 环境修复记录.md 处理。" -ForegroundColor Yellow
}

exit $(if ($script:fail -eq 0) { 0 } else { 1 })
