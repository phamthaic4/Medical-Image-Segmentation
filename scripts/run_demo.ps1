# Chạy demo web local: FastAPI backend (cổng 7860) + frontend Next.js (cổng 3000).
#
#   .\run_demo.bat                 # bản production (nhanh, ổn định — dùng khi thuyết trình)
#   .\run_demo.bat -Dev            # bản dev (tự tải lại khi sửa code)
#   .\run_demo.bat -SkipBuild      # bỏ bước build nếu đã build từ trước
#
# Backend mở trong một cửa sổ PowerShell riêng để xem log; đóng cửa sổ đó là tắt backend.
param(
    [switch]$Dev,
    [switch]$SkipBuild,
    [switch]$Public
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

# 1) Python: ưu tiên venv của dự án
$py = @("$root\medical_venv\Scripts\python.exe", "$root\venv\Scripts\python.exe") |
    Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $py) { $py = "python" }

# 2) Checkpoint: thiếu file nào thì mô hình đó chạy trọng số ngẫu nhiên (web sẽ cảnh báo)
$ckptDir = Join-Path $root "server\checkpoints"
$missing = @("unet_best.pth", "unet_r34_best.pth", "segformer_best.pth") |
    Where-Object { -not (Test-Path (Join-Path $ckptDir $_)) }
if ($missing) {
    Write-Host "[!] Thiếu checkpoint trong server\checkpoints\: $($missing -join ', ')" -ForegroundColor Yellow
    Write-Host "    Các mô hình này sẽ chạy với trọng số ngẫu nhiên." -ForegroundColor Yellow
}

# 3) Node.js
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    $nodeDir = "$env:ProgramFiles\nodejs"
    if (Test-Path "$nodeDir\npm.cmd") { $env:Path = "$nodeDir;$env:Path" }
    else { throw "Chưa cài Node.js. Cài bằng: winget install OpenJS.NodeJS.LTS" }
}

# 4) Backend trong cửa sổ riêng
Write-Host "[1/2] Khởi động backend FastAPI ở http://localhost:7860 (cửa sổ riêng)..." -ForegroundColor Cyan
Start-Process -FilePath "powershell" -WorkingDirectory $root -ArgumentList @(
    "-NoExit", "-Command",
    "`$host.UI.RawUI.WindowTitle = 'PolypSeg backend'; & '$py' -m uvicorn server.app:app --port 7860"
)

# 5) Frontend ở cửa sổ hiện tại
Set-Location (Join-Path $root "web")
$env:NEXT_TELEMETRY_DISABLED = "1"
if (-not (Test-Path "node_modules")) { npm install }
if (-not (Test-Path ".env.local")) { Copy-Item ".env.example" ".env.local" }

if (-not $Dev -and (-not $SkipBuild -or -not (Test-Path ".next\BUILD_ID"))) {
    npm run build
    if ($LASTEXITCODE -ne 0) { throw "npm run build thất bại." }
}

# 6) Link công khai qua Cloudflare Tunnel (tuỳ chọn). Chỉ cổng 3000 được mở ra ngoài;
#    web chuyển tiếp /api/* sang backend 127.0.0.1:7860 (web/next.config.ts).
$tunnel = $null
if ($Public) {
    $cf = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
    if (-not $cf) {
        $cf = @("${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe", "$env:ProgramFiles\cloudflared\cloudflared.exe") |
            Where-Object { Test-Path $_ } | Select-Object -First 1
    }
    if (-not $cf) { throw "Chưa cài cloudflared. Cài bằng: winget install Cloudflare.cloudflared" }

    $log = Join-Path $env:TEMP "polypseg-tunnel.log"
    Remove-Item $log, "$log.out" -ErrorAction SilentlyContinue
    $tunnel = Start-Process -FilePath $cf -PassThru -WindowStyle Hidden `
        -ArgumentList @("tunnel", "--no-autoupdate", "--url", "http://localhost:3000") `
        -RedirectStandardError $log -RedirectStandardOutput "$log.out"

    $url = $null
    for ($i = 0; $i -lt 60 -and -not $url; $i++) {
        Start-Sleep -Milliseconds 500
        if (Test-Path $log) {
            $m = Select-String -Path $log -Pattern "https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com" | Select-Object -First 1
            if ($m) { $url = $m.Matches[0].Value }
        }
        if ($tunnel.HasExited) { break }
    }
    if ($url) {
        Write-Host ""
        Write-Host "  LINK CÔNG KHAI: $url" -ForegroundColor Green
        Write-Host "  Gửi link này cho người khác. Link sống khi cửa sổ này còn chạy; chạy lại sẽ ra link mới." -ForegroundColor Green
        Write-Host ""
    } else {
        Write-Warning "Chưa lấy được link Cloudflare (xem $log). Web vẫn chạy ở http://localhost:3000."
    }
}

Write-Host "[2/2] Khởi động web ở http://localhost:3000 — mở trình duyệt vào địa chỉ này. Ctrl+C để dừng." -ForegroundColor Cyan
try {
    if ($Dev) { npm run dev } else { npm run start }
} finally {
    if ($tunnel -and -not $tunnel.HasExited) { Stop-Process -Id $tunnel.Id -Force -ErrorAction SilentlyContinue }
}
