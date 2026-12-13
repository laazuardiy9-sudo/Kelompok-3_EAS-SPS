param(
    [string]$OutExe = "EAS_PINN_Studio.exe"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $Root
try {
    $csc = @(
        "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe",
        "C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe"
    ) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1

    if (-not $csc) {
        throw "Windows C# compiler (csc.exe) tidak ditemukan di .NET Framework v4.0.30319."
    }

    $iconArg = ""
    if (Test-Path -LiteralPath "desktop\app.ico") {
        $iconArg = "/win32icon:desktop\app.ico"
    }

    & $csc /nologo /target:winexe /optimize+ $iconArg "/out:$OutExe" `
        /r:System.dll /r:System.Drawing.dll /r:System.Windows.Forms.dll `
        desktop\EAS_PINN_Studio.cs

    if ($LASTEXITCODE -ne 0) {
        throw "Kompilasi EAS_PINN_Studio.exe gagal dengan kode $LASTEXITCODE"
    }
    Write-Host "[OK] Built $OutExe cleanly using $csc"
}
finally {
    Pop-Location
}
