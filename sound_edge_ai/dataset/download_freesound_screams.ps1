# Downloads the Freesound scream previews listed in freesound_screams.tsv
# (HQ MP3 previews, no login needed) into the folder this script sits in.
# Run:  powershell -ExecutionPolicy Bypass -File download_freesound_screams.ps1
$ErrorActionPreference = "Continue"
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$rows = Import-Csv -Path (Join-Path $dir "freesound_screams.tsv") -Delimiter "`t"
$ok = 0; $fail = 0
foreach ($r in $rows) {
  $out = Join-Path $dir ("scream_fs{0}.mp3" -f $r.id)
  if (Test-Path $out) { $ok++; continue }
  try {
    Invoke-WebRequest -Uri $r.preview_url -OutFile $out -UseBasicParsing -TimeoutSec 60
    $ok++
  } catch {
    Write-Host ("FAIL {0}: {1}" -f $r.id, $_.Exception.Message); $fail++
  }
}
Write-Host ("done: {0} ok, {1} failed, folder: {2}" -f $ok, $fail, $dir)
