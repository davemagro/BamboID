rclone copy -P --s3-no-check-bucket --s3-upload-concurrency 8 --s3-chunk-size 64M C:\Users\user\Desktop\data\organized_backup_May-19-2026.zip r2:bamboo-dataset-2

rclone link r2:bamboo-dataset-2/organized_backup_May-19-2026.zip --expire 12h

