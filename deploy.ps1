param(
    [Parameter(Mandatory = $true)][string]$Package,
    [string]$RemoteHost = 'root@72.60.80.201',
    [switch]$ConfigureClientCredentials
)
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
$archive = (Resolve-Path -LiteralPath $Package).Path
& $python (Join-Path $PSScriptRoot 'deployment/package_check.py') $archive
if ($LASTEXITCODE -ne 0) { throw 'Package validation failed.' }
$remote = '/opt/binance_quant_ai/releases/quant-wf-r1'
ssh -o BatchMode=yes -o ConnectTimeout=10 $RemoteHost "mkdir -p $remote"
if ($LASTEXITCODE -ne 0) { throw 'Remote staging failed.' }
scp -o BatchMode=yes -o ConnectTimeout=10 $archive "${RemoteHost}:$remote/package.tar.gz"
if ($LASTEXITCODE -ne 0) { throw 'Upload failed.' }
ssh -o BatchMode=yes -o ConnectTimeout=10 $RemoteHost "tar -xzf $remote/package.tar.gz -C $remote"
if ($LASTEXITCODE -ne 0) { throw 'Remote extraction failed.' }
ssh -o BatchMode=yes -o ConnectTimeout=10 $RemoteHost "cd $remote/payload/backend; /opt/binance_quant_ai/.venv/bin/python -B -m unittest discover -s tests -q"
if ($LASTEXITCODE -ne 0) { throw 'Remote staging tests failed; the active service was not changed.' }
ssh -o BatchMode=yes -o ConnectTimeout=10 $RemoteHost "/opt/binance_quant_ai/.venv/bin/python $remote/payload/backend/deployment/apply_release.py $remote"
if ($LASTEXITCODE -ne 0) { throw 'Deployment failed or rolled back; inspect the server verification log.' }
if ($ConfigureClientCredentials) {
$credentialJson = ssh -o BatchMode=yes -o ConnectTimeout=10 $RemoteHost '/opt/binance_quant_ai/.venv/bin/python /opt/binance_quant_ai/deployment/client_credentials.py'
if ($LASTEXITCODE -ne 0) { throw 'Deployment passed, but secure client setup needs to be retried.' }
$secure = ConvertTo-SecureString -String ($credentialJson -join "`n") -AsPlainText -Force
try {
    $client = Join-Path (Split-Path $PSScriptRoot -Parent) 'binance_quant_ui'
    $encrypted = ConvertFrom-SecureString -SecureString $secure
    Set-Content -LiteralPath (Join-Path $client '.quant-client-token.dpapi') -Value $encrypted -NoNewline
    Write-Output 'Client credentials saved with per-user encryption.'
}
finally {
    $credentialJson = $null
    $secure.Dispose()
}
}
else {
    Write-Output 'Deployment verified; client credential transfer was not requested.'
}
