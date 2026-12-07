# Deploy frontend web/ lên Vercel, trỏ tới backend trên Hugging Face Space (§8.4–§8.5).
#
# Cần đăng nhập Vercel một lần (mở trình duyệt để xác nhận):
#   cd web; npx vercel login
#
# Dùng:
#   scripts\deploy_web.ps1 -ApiUrl https://<user>-polyp-seg-api.hf.space
#   scripts\deploy_web.ps1 -ApiUrl ... -Preview      # bản thử, không ghi đè bản production
param(
  [Parameter(Mandatory = $true)][string]$ApiUrl,
  [string]$Project = "polyp-seg",
  [switch]$Preview
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$web = Join-Path $root "web"
$ApiUrl = $ApiUrl.TrimEnd("/")

if (-not (Get-Command npx -ErrorAction SilentlyContinue)) {
  $node = "C:\Program Files\nodejs"
  if (Test-Path $node) { $env:Path = "$node;$env:Path" } else { throw "Chưa cài Node.js (winget install OpenJS.NodeJS.LTS)." }
}

Write-Host "Kiểm tra backend $ApiUrl/health ..." -ForegroundColor Cyan
try {
  $h = Invoke-RestMethod "$ApiUrl/health" -TimeoutSec 120
  Write-Host ("  OK: " + ($h.models_loaded -join ", ")) -ForegroundColor Green
} catch {
  Write-Warning "Chưa gọi được $ApiUrl/health (Space có thể đang build hoặc ngủ). Vẫn deploy frontend."
}

Push-Location $web
try {
  npx --yes vercel@latest whoami *> $null
  if ($LASTEXITCODE -ne 0) { throw "Chưa đăng nhập Vercel. Chạy:  cd web; npx vercel login" }

  if (-not (Test-Path ".vercel\project.json")) {
    npx --yes vercel@latest link --yes --project $Project
    if ($LASTEXITCODE -ne 0) { throw "vercel link thất bại." }
  }

  # NEXT_PUBLIC_* được nhúng lúc build, nên truyền qua --build-env.
  $vArgs = @("--yes", "vercel@latest", "deploy", "--yes", "--build-env", "NEXT_PUBLIC_API_URL=$ApiUrl")
  if (-not $Preview) { $vArgs += "--prod" }
  npx @vArgs
  if ($LASTEXITCODE -ne 0) { throw "vercel deploy thất bại." }
} finally {
  Pop-Location
}

Write-Host ""
Write-Host "Xong. Mở link Vercel ở trên; badge góc phải phải chuyển 'Máy chủ sẵn sàng'." -ForegroundColor Green
Write-Host "Backend chỉ nhận CORS từ *.vercel.app và localhost (ALLOWED_ORIGIN_REGEX trong server/app.py)."
