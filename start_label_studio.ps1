# make sure to activate label-studio/.venv/Scripts/Activate.ps1
$env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED="true"
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="C:\\Users\\user\\Desktop\\data\\organized"
label-studio start --port 8002
