param(
    [string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot)
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$config = Join-Path $ProjectRoot "configs\setloss_full20.yaml"
$resultRoot = Join-Path $ProjectRoot "results\setloss_full20"
$hardOutput = Join-Path $resultRoot "hard_eval"
$logRoot = Join-Path $resultRoot "logs"
$hardEvalScript = Join-Path $ProjectRoot "scripts\hard_eval_confirm5.py"
$analysisScript = Join-Path $ProjectRoot "scripts\analyze_setloss_full20.py"

New-Item -ItemType Directory -Force -Path $resultRoot, $hardOutput, $logRoot | Out-Null

$pythonCode = "import sys; from pathlib import Path; sys.path.insert(0, str(Path.cwd())); from egmappo.train.runner import run_experiment; result = run_experiment(method=sys.argv[1], seed=int(sys.argv[2]), config_path=Path(sys.argv[3]), output_dir=Path(sys.argv[4]), device=sys.argv[5]); print(result['metrics'])"
$methods = @("MAPPO", "EG", "SETLOSS")

Add-Content -LiteralPath (Join-Path $logRoot "launcher.log") -Value "START detached SETLOSS-full20 MAPPO/EG/SETLOSS $(Get-Date -Format o)"
foreach ($seed in 0..20) {
    foreach ($method in $methods) {
        $lower = $method.ToLowerInvariant()
        $outputDir = Join-Path $resultRoot "${lower}_seed${seed}"
        $logPath = Join-Path $logRoot "${lower}_seed${seed}.log"
        $jsonPath = Join-Path $outputDir "${lower}_seed${seed}.json"
        $csvPath = Join-Path $outputDir "${lower}_seed${seed}_curve.csv"
        $checkpointPath = Join-Path $outputDir "${lower}_seed${seed}.pt"
        if ((Test-Path -LiteralPath $jsonPath) -and (Test-Path -LiteralPath $csvPath) -and (Test-Path -LiteralPath $checkpointPath)) {
            Add-Content -LiteralPath $logPath -Value "SKIP complete $(Get-Date -Format o)"
            continue
        }
        Add-Content -LiteralPath (Join-Path $logRoot "launcher.log") -Value "START $method seed=$seed $(Get-Date -Format o)"
        & $python -c $pythonCode $method $seed $config $outputDir "cuda" *> $logPath
        if ($LASTEXITCODE -ne 0) {
            Add-Content -LiteralPath (Join-Path $logRoot "launcher.log") -Value "FAIL $method seed=$seed exit=$LASTEXITCODE $(Get-Date -Format o)"
            exit $LASTEXITCODE
        }
        Add-Content -LiteralPath (Join-Path $logRoot "launcher.log") -Value "DONE $method seed=$seed $(Get-Date -Format o)"
    }
}
Add-Content -LiteralPath (Join-Path $logRoot "launcher.log") -Value "START hard_eval MAPPO/EG/SETLOSS seeds=0..20 $(Get-Date -Format o)"
& $python $hardEvalScript --result-root $resultRoot --config $config --output $hardOutput --methods MAPPO EG SETLOSS --seeds (0..20) *> (Join-Path $logRoot "hard_eval.log")
if ($LASTEXITCODE -ne 0) {
    Add-Content -LiteralPath (Join-Path $logRoot "launcher.log") -Value "FAIL hard_eval exit=$LASTEXITCODE $(Get-Date -Format o)"
    exit $LASTEXITCODE
}
Add-Content -LiteralPath (Join-Path $logRoot "launcher.log") -Value "DONE hard_eval MAPPO/EG/SETLOSS seeds=0..20 $(Get-Date -Format o)"
Add-Content -LiteralPath (Join-Path $logRoot "launcher.log") -Value "START analysis seed0..20 $(Get-Date -Format o)"
& $python $analysisScript --result-root $resultRoot --output (Join-Path $resultRoot "analysis") *> (Join-Path $logRoot "analysis.log")
if ($LASTEXITCODE -ne 0) {
    Add-Content -LiteralPath (Join-Path $logRoot "launcher.log") -Value "FAIL analysis exit=$LASTEXITCODE $(Get-Date -Format o)"
    exit $LASTEXITCODE
}
Add-Content -LiteralPath (Join-Path $logRoot "launcher.log") -Value "DONE analysis seed0..20 $(Get-Date -Format o)"
Add-Content -LiteralPath (Join-Path $logRoot "launcher.log") -Value "DONE detached SETLOSS-full20 MAPPO/EG/SETLOSS $(Get-Date -Format o)"
