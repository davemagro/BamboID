
# WSL
rsync -avz --progress \
      -e "ssh -p 43706" \
      --include='results/annotated.json' \
      --exclude='results/*' \
      --exclude='.venv/' \
      --exclude='__pycache__/' \
      --exclude='*.pyc' \
      --exclude='checkpoints/' \
      --exclude='logs/' \
      --exclude='organized_backup.zip' \
      --exclude='.git/' \
      "/mnt/c/Users/user/Desktop/School/4TH YEAR - 1ST SEM/RESEARCH/research_ai/baseline/" \
      root@95.253.220.115:/workspace/baseline/

rsync -avz --progress \
      --exclude='.venv/' \
      --exclude='__pycache__/' \
      --exclude='*.pyc' \
      --exclude='checkpoints/' \
      --exclude='logs/' \
      --exclude='results/' \
      --exclude='organized_backup.zip' \
      --exclude='.git/' \
      "/mnt/c/Users/user/Desktop/School/4TH YEAR - 1ST SEM/RESEARCH/research_ai/baseline/" \
      rpi@rpi:/home/rpi/thesis/


rsync -avz -e "ssh -p 43706" root@95.253.220.115:/workspace/baseline/bamboo-fsl/logs/ logs/
rsync -avz -e "ssh -p 43706" root@95.253.220.115:/workspace/baseline/bamboo-fsl/results/ results/
rsync -avz -e "ssh -p 40008" root@195.189.61.56:/workspace/baseline/bamboo-fsl/checkpoints/ checkpoints/
cd baseline/bamboo-fsl

echo "set -g mouse on" >> ~/.tmux.conf
tmux source-file ~/.tmux.conf

wget -c -O organized_backup.zip "https://8f21e3bbdb263bd8925758a473a635ef.r2.cloudflarestorage.com/bamboo-dataset-2/organized_backup_May-19-2026.zip?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=0197026384395b3d91735c3622bba951%2F20260520%2Fus-east-1%2Fs3%2Faws4_request&X-Amz-Date=20260520T121527Z&X-Amz-Expires=43200&X-Amz-SignedHeaders=host&x-id=GetObject&X-Amz-Signature=c4834a41a3e313850028302b9fd7f0e7b85d9a939125c51865bf4564223cdd05"


python - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    sys.exit("[run.sh] CUDA not available to torch. Check NVIDIA driver "
             "(cu128 needs a recent driver) and that the cu128 wheels installed.")
print(f"[run.sh] torch={torch.__version__} cuda_runtime={torch.version.cuda} "
      f"device={torch.cuda.get_device_name(0)} count={torch.cuda.device_count()}")
PY
pip install -r requirements.txt


mkdir -p data results
unzip -q organized_backup.zip -d data/
mv data/organized data/bamboo


python scripts/validate_data.py \
    --root data/bamboo \
    --out results/dataset_manifest.json


# on linux: set num_workers to roughly the same number of cores you have
# on windows: set num_workers: 0
python scripts/train.py \
    dataset.root=data/bamboo \
    dataset.num_workers=24 \
    experiment_name=baseline


python scripts/train.py \
    dataset.root=data/bamboo \
    training.resume_from=checkpoints/baseline/checkpoint_last.pt \
    dataset.num_workers=10 \
    experiment_name=baseline


# Tmux:
# New window: Ctrl + b  c
# New panel: Ctrl + b  %
# Delete panel: Ctrl + b  x
# New panel bottom: Ctrl + b  "

sudo apt install nvtop -y