param(
    [switch]$Apply
)

$ErrorActionPreference = 'Stop'
$root = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..')).TrimEnd('\')
$archive = Join-Path $root 'archive'
$excludedDirs = @('.git', '.venv', 'venv', 'archive', 'automation_debug', 'runtime_data', 'fixtures', 'baseline-v26')
$excludedPrefixes = $excludedDirs | ForEach-Object { (Join-Path $root $_) + '\' }
$excludedNames = @(
    'execution_engine.py',
    'start_agent.cmd',
    'requirements.txt'
)

$files = @(
    Get-ChildItem -LiteralPath $root -Force -Recurse -File -Attributes !ReparsePoint |
        Where-Object {
            $full = $_.FullName
            $inExcluded = $false
            foreach ($prefix in $excludedPrefixes) {
                if ($full.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)) {
                    $inExcluded = $true
                    break
                }
            }
            $matchesPattern = $_.Name -like '*.bak' -or
                $_.Name -like '*backup*'

            -not $inExcluded -and
                $_.Name -notin $excludedNames -and
                $matchesPattern
        } |
        Sort-Object FullName
)

Write-Output "Files matching cleanup patterns: $($files.Count)"
foreach ($file in $files) {
    $relativePath = $file.FullName.Substring($root.Length).TrimStart('\')
    Write-Output "$relativePath -> archive\$relativePath"
}

if (-not $Apply) {
    Write-Output 'Preview only. Re-run with -Apply to move these files.'
    return
}

$moves = @(
    foreach ($file in $files) {
        $relativePath = $file.FullName.Substring($root.Length).TrimStart('\')
        $destination = Join-Path $archive $relativePath
        if (Test-Path -LiteralPath $destination) {
            throw "Destination already exists; no files were moved: $destination"
        }
        [PSCustomObject]@{
            Source = $file.FullName
            Destination = $destination
        }
    }
)

foreach ($move in $moves) {
    $destinationDirectory = Split-Path -Parent $move.Destination
    New-Item -ItemType Directory -Path $destinationDirectory -Force | Out-Null
    Move-Item -LiteralPath $move.Source -Destination $move.Destination
}

Write-Output "Moved $($moves.Count) files into archive."
