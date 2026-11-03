$container = "researchAgent2-qdrant"
$existing = docker ps -a --filter "name=^/$container$" --format "{{.Names}}"

if ($existing -eq $container) {
  docker start $container | Out-Null
} else {
  docker run -d --name $container `
    -p 6333:6333 `
    -p 6334:6334 `
    -v ${PSScriptRoot}\qdrant_data:/qdrant/storage `
    qdrant/qdrant:latest | Out-Null
}

for ($i = 0; $i -lt 30; $i++) {
  try {
    $response = Invoke-WebRequest -UseBasicParsing http://127.0.0.1:6333/ -TimeoutSec 2
    if ($response.StatusCode -eq 200) {
      Write-Host "Qdrant is ready at http://127.0.0.1:6333"
      exit 0
    }
  } catch {
    Start-Sleep -Seconds 1
  }
}

Write-Error "Qdrant did not become ready on http://127.0.0.1:6333"
exit 1
