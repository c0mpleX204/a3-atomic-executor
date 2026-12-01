param([ValidateSet('Bailian','SiliconFlow')][string]$Provider = 'Bailian')

$ErrorActionPreference = 'Stop'
Import-Module Microsoft.PowerShell.Security -ErrorAction Stop
$taskSecretDir = Join-Path $env:USERPROFILE '.codex\secrets'
$taskSecretPath = Join-Path $taskSecretDir "vulcan-$($Provider.ToLowerInvariant())-key.dpapi"
$taskSecret = Read-Host "Personal $Provider API Key (hidden input, Windows user encrypted)" -AsSecureString
try {
    if ($taskSecret.Length -eq 0) { throw 'API Key is empty.' }
    New-Item -ItemType Directory -Path $taskSecretDir -Force | Out-Null
    ConvertFrom-SecureString -SecureString $taskSecret | Set-Content -LiteralPath $taskSecretPath -Encoding UTF8
    Write-Output "Configured encrypted local $Provider key for Vulcan."
}
finally {
    $taskSecret.Dispose()
}
