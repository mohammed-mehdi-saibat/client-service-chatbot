param(
    [Parameter(Mandatory)][string]$SshHost,
    [Parameter(Mandatory)][int]$Port,
    [Parameter(Mandatory)][string]$Commit,
    [string]$SshUser = 'root',
    [string]$IdentityFile = "$env:USERPROFILE\.ssh\vastai_ed25519",
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
if ($Commit -cnotmatch '^[0-9a-f]{40}$') { throw 'Expected a full evaluation Git commit SHA' }
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $name = "comparative-$Commit"
    $remote = '/workspace/client-service-chatbot/runs'
    New-Item -ItemType Directory -Force -Path artifacts | Out-Null
    $batch = "artifacts/sync-$name.sftp"
    @("get $remote/$name.json artifacts/$name.json", "reget $remote/$name.tar artifacts/$name.tar") |
        Set-Content -LiteralPath $batch -Encoding ascii
    sftp -b $batch -i $IdentityFile -o BatchMode=yes -o StrictHostKeyChecking=yes -o ServerAliveInterval=15 -P $Port "$SshUser@$SshHost"
    if ($LASTEXITCODE -ne 0) { throw 'Transfer interrupted or archive unavailable. Rerun to resume.' }
    & $Python scripts/archive_training.py "artifacts/$name.tar"
    if ($LASTEXITCODE -ne 0) { throw 'Archive or member verification failed.' }
} finally {
    Pop-Location
}
