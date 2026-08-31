param(
    [string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot)
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$config = Join-Path $ProjectRoot "configs\setloss_confirm5.yaml"
$resultRoot = Join-Path $ProjectRoot "results\setloss_confirm5"
$logRoot = Join-Path $resultRoot "logs"
$runScript = Join-Path $ProjectRoot "scripts\run.py"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Python executable not found: $python"
}
if (-not (Test-Path -LiteralPath $config)) {
    throw "Confirmation config not found: $config"
}

New-Item -ItemType Directory -Force -Path $resultRoot, $logRoot | Out-Null

function Test-CompleteRun {
    param(
        [string]$Method,
        [int]$Seed
    )

    $methodLower = $Method.ToLowerInvariant()
    $runDir = Join-Path $resultRoot "${methodLower}_seed${Seed}"
    $stem = "${methodLower}_seed${Seed}"
    $jsonPath = Join-Path $runDir "$stem.json"
    $csvPath = Join-Path $runDir "${stem}_curve.csv"
    $checkpointPath = Join-Path $runDir "$stem.pt"
    if (-not ((Test-Path -LiteralPath $jsonPath) -and
              (Test-Path -LiteralPath $csvPath) -and
              (Test-Path -LiteralPath $checkpointPath))) {
        return $false
    }

    try {
        $result = Get-Content -Raw -LiteralPath $jsonPath | ConvertFrom-Json
        return (
            $result.method -eq $Method -and
            [int]$result.seed -eq $Seed -and
            @($result.curve).Count -eq 50 -and
            @($result.curve | Where-Object {
                $_.PSObject.Properties.Name -contains "evaluation"
            }).Count -eq 10 -and
            @($result.final_evaluation.episodes).Count -eq 60
        )
    } catch {
        return $false
    }
}

$methods = @("MAPPO", "EG", "SETLOSS")
$seeds = @(21, 22, 23, 24, 25)

foreach ($seed in $seeds) {
    foreach ($method in $methods) {
        $methodLower = $method.ToLowerInvariant()
        $outputDir = Join-Path $resultRoot "${methodLower}_seed${seed}"
        $logPath = Join-Path $logRoot "${methodLower}_seed${seed}.log"
        if (Test-CompleteRun -Method $method -Seed $seed) {
            Add-Content -LiteralPath $logPath -Value "SKIP complete $(Get-Date -Format o)"
            continue
        }

        & $python $runScript `
            --method $method `
            --seed $seed `
            --device cuda `
            --config $config `
            --output-dir $outputDir *> $logPath
        if ($LASTEXITCODE -ne 0) {
            throw "$method seed $seed failed with exit code $LASTEXITCODE; see $logPath"
        }
    }
}

Add-Content -LiteralPath (Join-Path $logRoot "launcher.log") -Value "CONFIRM5 launcher complete $(Get-Date -Format o)"
