#!/bin/bash
# Sync BamboID project files to the Raspberry Pi.
# Run from the hardware/ directory: bash sync.sh

HOST="rpi@rpi"
DEST="~/thesis/app"

echo "Syncing to $HOST:$DEST ..."

# camera_app.py is excluded — it already lives on the RPi and is not modified
scp bamboo_app.py start_bamboo.sh install_rpi.sh "$HOST:$DEST/"
scp -r bamboo "$HOST:$DEST/"

echo "Done."
