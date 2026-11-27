param([switch]$Restore)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$directory = Join-Path $root 'artifacts\conservative_power'
$statePath = Join-Path $directory 'state.json'
$scheme = 'ea60644a-9894-4f7c-a570-7794ce84fc28'
function Invoke-Power([string[]]$Arguments) {
    $result = & powercfg.exe @Arguments 2>&1
    if ($LASTEXITCODE -ne 0) { throw "powercfg $Arguments failed: $result" }
    return ($result -join "`n")
}
function Active-Scheme {
    $value = Invoke-Power @('/getactivescheme')
    if ($value -notmatch '[a-fA-F0-9]{8}(-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}') { throw 'Cannot identify active power scheme.' }
    return $Matches[0]
}
New-Item -ItemType Directory -Force -Path $directory | Out-Null
if ($Restore) {
    if (!(Test-Path -LiteralPath $statePath)) { throw 'No saved original scheme.' }
    $state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
    if ($state.original -notmatch '^[a-fA-F0-9]{8}(-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}$') { throw 'Invalid original scheme.' }
    Invoke-Power @('/setactive', $state.original) | Out-Null
    if ((Active-Scheme) -ne $state.original) { throw 'Restore verification failed.' }
    $state.active = $false
    $state | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8
    Write-Output 'Original power scheme restored.'
    exit
}
$original = Active-Scheme
if ($original -eq $scheme) {
    if (!(Test-Path -LiteralPath $statePath)) { throw 'Conservative scheme active but original scheme record missing.' }
    Write-Output 'Conservative scheme already active.'
    exit
}
# Save the original identity and settings before creating or changing anything.
Invoke-Power @('/query', $original) | Set-Content (Join-Path $directory 'original_settings.txt') -Encoding UTF8
$state = [ordered]@{original=$original; conservative=$scheme; active=$false; created_at=(Get-Date).ToString('o'); boost=0; maximum_processor_state=80}
$state | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8
$plans = Invoke-Power @('/list')
if ($plans -notmatch $scheme) { Invoke-Power @('/duplicatescheme', $original, $scheme) | Out-Null }
try {
    Invoke-Power @('/changename', $scheme, 'AutoHelper Conservative') | Out-Null
    foreach ($source in @('/setacvalueindex', '/setdcvalueindex')) {
        Invoke-Power @($source, $scheme, 'SUB_PROCESSOR', 'PERFBOOSTMODE', '0') | Out-Null
        Invoke-Power @($source, $scheme, 'SUB_PROCESSOR', 'PROCTHROTTLEMAX', '80') | Out-Null
    }
    Invoke-Power @('/setactive', $scheme) | Out-Null
    if ((Active-Scheme) -ne $scheme) { throw 'Activation verification failed.' }
    Invoke-Power @('/qh', $scheme, 'SUB_PROCESSOR') | Set-Content (Join-Path $directory 'applied_settings.txt') -Encoding UTF8
    $state.active = $true
    $state | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8
    Write-Output 'Conservative scheme active: CPU boost disabled, maximum processor state 80 percent.'
} catch {
    Invoke-Power @('/setactive', $original) | Out-Null
    throw
}
