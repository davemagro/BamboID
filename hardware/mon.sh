#!/bin/bash

trap 'echo -e "\nMonitoring stopped."; exit 0' INT

echo "Raspberry Pi Monitor — Press Ctrl+C to stop"
echo "--------------------------------------------"

while true; do
    TEMP=$(vcgencmd measure_temp | sed 's/temp=//')
    VOLT_CORE=$(vcgencmd measure_volts core | sed 's/volt=//')
    VOLT_SDRAM=$(vcgencmd measure_volts sdram_c | sed 's/volt=//')
    THROTTLED=$(vcgencmd get_throttled | sed 's/throttled=//')
    TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')

    printf "[%s]  Temp: %-10s  Core: %-10s  SDRAM: %-10s  Throttled: %s\n" \
        "$TIMESTAMP" "$TEMP" "$VOLT_CORE" "$VOLT_SDRAM" "$THROTTLED"

    sleep 1
done
