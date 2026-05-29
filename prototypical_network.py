# train.py
import os
import time
import random
import warnings
from collections import defaultdict
from datetime import timedelta

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Sampler
from torchvision import transforms
from torchvision.models import resnet18
from PIL import Image

# ─────────────────────────────────────────
# Config
# ─────────────────────────────────────────
DATASET_PATH = r"C:\Users\user\Desktop\data\organized"
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

N_WAY        = 5
N_SUPPORT    = 5
N_QUERY      = 10
N_EPISODES   = 200
N_EPOCHS     = 20
LR           = 1e-3

# ─────────────────────────────────────────
# Logging helpers
# ─────────────────────────────────────────
SEP  = "=" * 65
SEP2 = "-" * 65

def section(title):
    print(f"\n{SEP}")
    print(f"  {title}")
    print(f"{SEP}")

def step(msg):
    print(f"  ▸ {msg}")

def ok(msg):
    print(f"  ✓ {msg}")

def warn(msg):
    print(f"  ⚠ {msg}")

def info(msg):
    print(f"    {msg}")

# ─────────────────────────────────────────
# Dataset validation
# ─────────────────────────────────────────
def validate_dataset(samples):
    section("Dataset Validation")
    total      = len(samples)
    flagged    = []
    start_time = time.time()
    last_print = start_time

    step(f"Scanning {total:,} images for corruption / decompression bombs...\n")

    for idx, (path, label) in enumerate(samples):
        now = time.time()
        if idx % 50 == 0 or (now - last_print) >= 5:
            elapsed   = now - start_time
            pct       = (idx / total) * 100 if total else 0
            rate      = idx / elapsed if elapsed > 0 else 0
            remaining = (total - idx) / rate if rate > 0 else 0
            print(
                f"  [{idx:>5}/{total}] {pct:5.1f}%  |  "
                f"{rate:5.1f} img/s  |  "
                f"ETA {str(timedelta(seconds=int(remaining)))}  |  "
                f"Flagged: {len(flagged)}"
            )
            last_print = now

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                img    = Image.open(path)
                w, h   = img.size
                pixels = w * h
                fmt    = img.format
                mode   = img.mode

                if pixels > 89_478_485:
                    warn(f"BOMB     {path}")
                    info(f"Format={fmt}, Mode={mode}, Size={w}x{h}, Pixels={pixels:,}")
                    flagged.append({"path": path, "reason": "decompression_bomb",
                                    "detail": f"{w}x{h}"})

                img.verify()

            except Exception as e:
                warn(f"CORRUPT  {path}")
                info(f"Error: {e}")
                flagged.append({"path": path, "reason": "corrupt", "detail": str(e)})

            for w in caught:
                warn(f"WARNING  {path}")
                info(f"{w.category.__name__}: {w.message}")
                if not any(f["path"] == path for f in flagged):
                    flagged.append({"path": path, "reason": "warning",
                                    "detail": str(w.message)})

    elapsed_total = time.time() - start_time
    print(f"\n{SEP2}")
    print(f"  Scan complete in {str(timedelta(seconds=int(elapsed_total)))}")
    print(f"  Total scanned      : {total:,}")
    print(f"  Problematic images : {len(flagged)}")
    print(f"{SEP2}")

    if flagged:
        print("\n  Flagged files:")
        for i, f in enumerate(flagged, 1):
            print(f"  {i:>3}. [{f['reason'].upper():<18}] {f['path']}")
            info(f"Detail: {f['detail']}")
        log_path = "flagged_images.txt"
        with open(log_path, "w") as lf:
            for f in flagged:
                lf.write(f"{f['reason']}\t{f['detail']}\t{f['path']}\n")
        ok(f"Flagged image log saved → {log_path}")
    else:
        ok("All images passed validation.")

    return flagged


# ─────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────
class FewShotDataset(Dataset):
    def __init__(self, root, transform=None, flagged_paths=None):
        section("Building Dataset Index")
        self.transform = transform
        self.samples   = []
        self.class_to_indices = defaultdict(list)
        flagged_paths  = set(flagged_paths or [])

        step(f"Root: {root}")
        step("Indexing locations and species...")

        label_set = sorted({
            species
            for loc in os.listdir(root)
            for species in os.listdir(os.path.join(root, loc))
            if os.path.isdir(os.path.join(root, loc, species))
        })
        self.classes   = label_set
        self.n_classes = len(label_set)
        label_map      = {c: i for i, c in enumerate(label_set)}

        skipped_flagged  = 0
        skipped_nonflag  = 0
        location_counts  = defaultdict(int)
        species_counts   = defaultdict(int)

        for loc in sorted(os.listdir(root)):
            loc_path = os.path.join(root, loc)
            if not os.path.isdir(loc_path):
                continue
            for species in sorted(os.listdir(loc_path)):
                sp_path = os.path.join(loc_path, species)
                if not os.path.isdir(sp_path):
                    continue
                lbl = label_map[species]
                for fname in os.listdir(sp_path):
                    if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                        continue
                    fpath = os.path.join(sp_path, fname)
                    if fpath in flagged_paths:
                        skipped_flagged += 1
                        continue
                    idx = len(self.samples)
                    self.samples.append((fpath, lbl))
                    self.class_to_indices[lbl].append(idx)
                    location_counts[loc]     += 1
                    species_counts[species]  += 1

        print(f"\n  {'Species':<30} {'Images':>7}")
        print(f"  {SEP2}")
        for sp, cnt in sorted(species_counts.items()):
            print(f"  {sp:<30} {cnt:>7,}")
        print(f"  {SEP2}")
        print(f"  {'TOTAL':<30} {len(self.samples):>7,}\n")

        ok(f"Species (classes) : {self.n_classes}")
        ok(f"Total images      : {len(self.samples):,}")
        if skipped_flagged:
            warn(f"Skipped (flagged) : {skipped_flagged}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
            if self.transform:
                img = self.transform(img)
            return img, label
        except Exception as e:
            print(f"\n  [LOAD ERROR] {path}\n  {e}")
            raise


# ─────────────────────────────────────────
# Episodic Sampler
# ─────────────────────────────────────────
class EpisodicSampler(Sampler):
    def __init__(self, class_to_indices, n_way, n_support, n_query, n_episodes):
        self.class_to_indices = class_to_indices
        self.n_way      = n_way
        self.n_support  = n_support
        self.n_query    = n_query
        self.n_episodes = n_episodes

    def __len__(self):
        return self.n_episodes

    def __iter__(self):
        for _ in range(self.n_episodes):
            chosen_classes = random.sample(
                list(self.class_to_indices.keys()), self.n_way
            )
            episode_indices = []
            for cls in chosen_classes:
                picks = random.sample(
                    self.class_to_indices[cls],
                    self.n_support + self.n_query
                )
                episode_indices.extend(picks)
            yield episode_indices


# ─────────────────────────────────────────
# Model
# ─────────────────────────────────────────
class PrototypicalNetworks(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def _forward(self, support_images, support_labels, query_images):
        z_support = self.backbone(support_images)
        z_query   = self.backbone(query_images)
        n_way     = len(torch.unique(support_labels))
        z_proto   = torch.stack([
            z_support[support_labels == label].mean(0)
            for label in torch.unique(support_labels)
        ])
        dists  = torch.cdist(z_query, z_proto)
        scores = -dists
        return scores
        
    def forward(self, support_images, support_labels, query_images):
        # query_images: [K, Q, C, H, W]
        K, Q, C, H, W = query_images.shape
    
        z_support = self.backbone(support_images)
    
        # flatten K and Q to pass through backbone, then average over Q
        z_query = self.backbone(query_images.view(K * Q, C, H, W))  # [K*Q, dim]
        z_query = z_query.view(K, Q, -1).mean(dim=1)                # [K, dim]
    
        z_proto = torch.stack([
            z_support[support_labels == label].mean(0)
            for label in torch.unique(support_labels)
        ])
        dists  = torch.cdist(z_query, z_proto)
        scores = -dists
        return scores        

# ─────────────────────────────────────────
# Episode unpacker
# ─────────────────────────────────────────
def unpack_episode(batch, n_way, n_support, n_query, device):
    images, labels = batch
    images, labels = images.to(device), labels.to(device)

    unique_classes = labels.unique()
    support_imgs, support_lbls = [], []
    query_imgs,   query_lbls   = [], []

    for local_lbl, cls in enumerate(unique_classes):
        mask     = labels == cls
        cls_imgs = images[mask]
        support_imgs.append(cls_imgs[:n_support])
        query_imgs  .append(cls_imgs[n_support:])
        support_lbls.append(torch.full((n_support,), local_lbl, device=device))
        query_lbls  .append(torch.full((n_query,),   local_lbl, device=device))

    return (torch.cat(support_imgs), torch.cat(support_lbls),
            torch.cat(query_imgs),   torch.cat(query_lbls))


# ─────────────────────────────────────────
# Train / eval one epoch
# ─────────────────────────────────────────
def run_epoch(model, loader, optimizer, criterion,
              n_way, n_support, n_query, device, train=True, epoch=0, n_epochs=0):

    model.train() if train else model.eval()
    total_loss, total_acc = 0., 0.
    n_episodes = len(loader)
    start_time = time.time()
    last_print = start_time
    tag        = "Train" if train else "Val  "

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for ep_idx, batch in enumerate(loader):
            sup_img, sup_lbl, qry_img, qry_lbl = unpack_episode(
                batch, n_way, n_support, n_query, device
            )
            scores = model(sup_img, sup_lbl, qry_img)
            loss   = criterion(scores, qry_lbl)
            acc    = (scores.argmax(1) == qry_lbl).float().mean().item()

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            total_acc  += acc

            # ── Per-episode progress ──────────────────────────────────
            now = time.time()
            if ep_idx % 20 == 0 or (now - last_print) >= 5:
                elapsed   = now - start_time
                rate      = (ep_idx + 1) / elapsed if elapsed > 0 else 0
                remaining = (n_episodes - ep_idx - 1) / rate if rate > 0 else 0
                avg_loss  = total_loss / (ep_idx + 1)
                avg_acc   = total_acc  / (ep_idx + 1)
                print(
                    f"    [{tag}] Ep {ep_idx+1:>4}/{n_episodes}  |  "
                    f"loss {avg_loss:.4f}  acc {avg_acc:.3f}  |  "
                    f"{rate:.1f} ep/s  ETA {str(timedelta(seconds=int(remaining)))}"
                )
                last_print = now

    return total_loss / n_episodes, total_acc / n_episodes


# ─────────────────────────────────────────
# Main
# ─────────────────────────────────────────
def main():
    print(f"\n{SEP}")
    print(f"  Prototypical Network Training")
    print(f"{SEP}")
    step(f"Device : {DEVICE}")
    if DEVICE.type == "cuda":
        info(f"GPU    : {torch.cuda.get_device_name(0)}")
        info(f"VRAM   : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    step(f"Config : {N_WAY}-way  {N_SUPPORT}-support  {N_QUERY}-query  "
         f"{N_EPISODES} ep/epoch  {N_EPOCHS} epochs  LR={LR}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    # ── 1. Build index (no pixel loading yet) ───────────────────────
    dataset = FewShotDataset(DATASET_PATH, transform=transform)

    # ── 2. Validate every image on disk ─────────────────────────────
    flagged      = validate_dataset(dataset.samples)
    flagged_paths = {f["path"] for f in flagged}

    # ── 3. Rebuild dataset excluding bad images ──────────────────────
    if flagged_paths:
        warn(f"Rebuilding index without {len(flagged_paths)} flagged image(s)...")
        dataset = FewShotDataset(DATASET_PATH, transform=transform,
                                 flagged_paths=flagged_paths)

    # ── 4. Train / val class split ───────────────────────────────────
    section("Train / Val Split")
    all_classes = list(dataset.class_to_indices.keys())
    random.shuffle(all_classes)
    split     = int(0.8 * len(all_classes))
    train_cls = all_classes[:split]
    val_cls   = all_classes[split:]

    step(f"Train classes : {len(train_cls)}  |  Val classes : {len(val_cls)}")
    info(f"Val species   : {[dataset.classes[c] for c in val_cls]}")

    train_c2i = {c: dataset.class_to_indices[c] for c in train_cls}
    val_c2i   = {c: dataset.class_to_indices[c] for c in val_cls}

    def make_loader(c2i, n_episodes):
        sampler = EpisodicSampler(c2i, N_WAY, N_SUPPORT, N_QUERY, n_episodes)
        return DataLoader(dataset, batch_sampler=sampler,
                          num_workers=0, pin_memory=True)

    train_loader = make_loader(train_c2i, N_EPISODES)
    val_loader   = make_loader(val_c2i,   N_EPISODES // 4)

    ok(f"Train loader : {len(train_loader)} episodes/epoch")
    ok(f"Val loader   : {len(val_loader)} episodes/epoch")

    # ── 5. Model ─────────────────────────────────────────────────────
    section("Model")
    backbone  = resnet18(weights="DEFAULT")
    backbone.fc = nn.Flatten()
    model     = PrototypicalNetworks(backbone).to(DEVICE)
    n_params  = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ok(f"Backbone     : ResNet-18")
    ok(f"Parameters   : {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    # ── 6. Training loop ─────────────────────────────────────────────
    section("Training")
    best_val_acc   = 0.
    train_start    = time.time()

    for epoch in range(1, N_EPOCHS + 1):
        print(f"\n{SEP2}")
        print(f"  Epoch {epoch}/{N_EPOCHS}  |  LR: {scheduler.get_last_lr()[0]:.2e}")
        print(f"{SEP2}")

        epoch_start = time.time()
        tr_loss, tr_acc = run_epoch(
            model, train_loader, optimizer, criterion,
            N_WAY, N_SUPPORT, N_QUERY, DEVICE,
            train=True, epoch=epoch, n_epochs=N_EPOCHS
        )
        vl_loss, vl_acc = run_epoch(
            model, val_loader, optimizer, criterion,
            N_WAY, N_SUPPORT, N_QUERY, DEVICE,
            train=False, epoch=epoch, n_epochs=N_EPOCHS
        )
        scheduler.step()
        epoch_time = time.time() - epoch_start

        print(f"\n  Epoch {epoch:02d} summary  ({str(timedelta(seconds=int(epoch_time)))})")
        print(f"    Train → loss: {tr_loss:.4f}   acc: {tr_acc:.3f}")
        print(f"    Val   → loss: {vl_loss:.4f}   acc: {vl_acc:.3f}")

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), "best_model.pth")
            ok(f"New best val acc {vl_acc:.3f} — checkpoint saved → best_model.pth")

    total_time = time.time() - train_start
    section("Done")
    ok(f"Total training time : {str(timedelta(seconds=int(total_time)))}")
    ok(f"Best val accuracy   : {best_val_acc:.3f}")
    ok(f"Checkpoint saved at : best_model.pth")


if __name__ == "__main__":
    main()