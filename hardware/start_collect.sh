#!/bin/bash
# Launch the BamboID Data Collection app on the Raspberry Pi display
cd "$(dirname "$0")"
DISPLAY=:0 python3 collect_app.py "$@"
