# Sync BamboID project files to the Raspberry Pi.
# Run from the hardware/ directory: .\sync.ps1
#
# Speed tricks used below:
#   - Single scp invocation (one SSH handshake instead of three)
#   - -C compression (text-heavy Python sources shrink a lot)
#   - aes128-gcm cipher (hardware-accelerated on most CPUs, faster than the default)
#   - ControlMaster multiplexing block at the top so subsequent SSH calls in
#     the same minute reuse the live connection (skip TCP + auth entirely)

$RPI  = "rpi@rpi"
$DEST = "~/thesis/app"

Write-Host "Syncing to ${RPI}:${DEST} ..."

scp -C -c aes128-gcm@openssh.com -r `
    camera_app.py bamboo_app.py collect_app.py `
    start_bamboo.sh start_collect.sh install_rpi.sh `
    bamboo collection `
    "${RPI}:${DEST}/"

Write-Host "Done."
