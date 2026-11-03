Set-Location -LiteralPath $PSScriptRoot\backend
$env:MYSQL_USER = "root"
$env:MYSQL_PASSWORD = "15211206"
$env:MYSQL_DATABASE = "agent_studio"
$env:QDRANT_HOST = "127.0.0.1"
$env:QDRANT_PORT = "6333"
Remove-Item Env:HTTP_PROXY -ErrorAction SilentlyContinue
Remove-Item Env:HTTPS_PROXY -ErrorAction SilentlyContinue
Remove-Item Env:ALL_PROXY -ErrorAction SilentlyContinue
Remove-Item Env:http_proxy -ErrorAction SilentlyContinue
Remove-Item Env:https_proxy -ErrorAction SilentlyContinue
Remove-Item Env:all_proxy -ErrorAction SilentlyContinue
$env:NO_PROXY = "localhost,127.0.0.1,::1"
python -m uvicorn app.main:app --host 0.0.0.0 --port 8001
