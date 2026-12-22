# Finalize GCP Stage 1 (no local file downloads): stop VM and create GCP disk snapshot.
param(
    [string]$Instance = "gaussian-stfa-l4",
    [string]$Zone = "us-west1-a"
)

$ErrorActionPreference = "Stop"

$status = (gcloud compute instances describe $Instance --zone=$Zone --format="value(status)").Trim()
Write-Host "VM $Instance status: $status"

if ($status -eq "RUNNING") {
    Write-Host "Stopping VM $Instance ..."
    gcloud compute instances stop $Instance --zone=$Zone
}

$snapName = "gaussian-stfa-l4-stage1-" + (Get-Date -Format "yyyyMMdd-HHmm")
Write-Host "Creating snapshot $snapName from disk $Instance ..."
gcloud compute disks snapshot $Instance `
    --zone=$Zone `
    --snapshot-names=$snapName `
    --storage-location=us-west1 `
    --description="Gaussian-STFA stage1 results (baseline, offset_only, gaussian + interventions)"

Write-Host "Done! Snapshot=$snapName (VM stopped, zero local files saved)"
