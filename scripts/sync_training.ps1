param(
    [Parameter(Mandatory)][string]$SshHost,
    [Parameter(Mandatory)][int]$Port,
    [Parameter(Mandatory)][string]$Commit,
    [Parameter(Mandatory)][ValidateSet('lora', 'qlora')][string]$Method,
    [string]$SshUser = 'root',
    [string]$IdentityFile = "$env:USERPROFILE\.ssh\vastai_ed25519",
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
if ($Commit -cnotmatch '^[0-9a-f]{40}$') { throw 'Expected a full Git commit SHA' }
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $local = "artifacts/full-$Commit"
    $remote = "/workspace/client-service-chatbot/runs/full-$Commit"
    New-Item -ItemType Directory -Force -Path $local | Out-Null
    $batch = Join-Path $local "sync-$Method.sftp"
    @("get $remote/$Method.json $local/$Method.json", "reget $remote/$Method.tar $local/$Method.tar") |
        Set-Content -LiteralPath $batch -Encoding ascii
    sftp -b $batch -i $IdentityFile -o BatchMode=yes -o StrictHostKeyChecking=yes -o ServerAliveInterval=15 -P $Port "$SshUser@$SshHost"
    if ($LASTEXITCODE -ne 0) { throw 'Transfer interrupted or archive unavailable. Rerun to resume.' }
    & $Python scripts/archive_training.py "$local/$Method.tar"
    if ($LASTEXITCODE -ne 0) { throw 'Archive verification failed.' }
} finally {
    Pop-Location
}
