param([ValidateSet('setup','start')][string]$Action='start')
$ErrorActionPreference='Stop'
try {
    $toolFolder = $PSScriptRoot.Replace('\','/')
    if ($toolFolder -notmatch '^[A-Za-z]:/') { throw 'Unzip to a local drive (not a network path).' }
    $linuxFolder = '/mnt/' + $toolFolder.Substring(0,1).ToLower() + $toolFolder.Substring(2)
    & wsl.exe -d Ubuntu -- bash ($linuxFolder + '/' + $Action + '.sh')
    if ($LASTEXITCODE -ne 0) { throw "Task exited with code $LASTEXITCODE. Check the message above." }
} catch { Write-Host $_ -ForegroundColor Red; exit 1 }
