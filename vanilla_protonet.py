# This is just vanilla prototypical network uses pre-trained CNN model as backbone/feature extractor.
# This basically just shows how to use basic protonet
import os
import logging
import torchvision.models as models
from torchvision import transforms
from torch import nn, optim
import torch
import numpy as np
from PIL import Image
from collections import defaultdict

import prototypical_network

np.random.seed(42)
torch.manual_seed(42)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                            [0.229, 0.224, 0.225]),
])

samples = None
classes_to_idx = None
cls_ids = None
idx_to_cls = None

__images_idx_to_cache = {}

def load_dataset():
    global samples, classes_to_idx, cls_ids, idx_to_cls

    samples = []
    classes_to_idx = {}
    cls_ids = {}

    root = r"C:\Users\user\Desktop\data\organized"
    logging.info(f"Scanning dataset root: {root}")
    for location in os.listdir(root):
        for species in os.listdir(os.path.join(root, location)):
            if not species in classes_to_idx:
                classes_to_idx[species] = []
                cls_ids[species] = len(cls_ids)
            for image in os.listdir(os.path.join(root, location, species)):
                if not image.endswith("jpg"): continue

                fpath = os.path.join(root, location, species, image)

                idx = len(samples)
                samples.append(fpath)

                classes_to_idx[species].append(idx)

    idx_to_cls = {v: k for k, v in cls_ids.items()}
    logging.info(f"Found {len(cls_ids)} classes, {len(samples)} total images")


def random_sample(N, Q, seed):
    rng = np.random.default_rng(seed)

    # Select support images: exclude query images first
    support_images_classes_to_idx = {}
    for cls, idxs in classes_to_idx.items():
        support_images_classes_to_idx[cls] = rng.choice(idxs, size=N, replace=False)

    # Select query images: up to 5 complete groups of Q per class
    query_images_classes_to_idx = {}
    for cls, idxs in classes_to_idx.items():
        if cls not in support_images_classes_to_idx:
            continue
        selection_idxs = [i for i in idxs if i not in support_images_classes_to_idx[cls]]
        
        n_groups = min(len(selection_idxs) // Q, 30)  # as many complete groups as possible, capped at 5
        if n_groups == 0:
            continue                        # can't form even 1 group, skip class
        selected = rng.choice(selection_idxs, size=n_groups * Q, replace=False)
        query_images_classes_to_idx[cls] = selected


    total_support = sum(len(v) for v in support_images_classes_to_idx.values())
    total_query   = sum(len(v) for v in query_images_classes_to_idx.values())
    logging.info(f"Support images: {total_support}  |  Query images: {total_query}")

    support_images, support_labels = [], []
    query_images,   query_labels   = [], []

    logging.info("Loading query images...")
    for cls, idxs in query_images_classes_to_idx.items():
        for idx in idxs:
            if idx in __images_idx_to_cache:
                img = __images_idx_to_cache[idx]
            else:
                img = Image.open(samples[idx]).convert("RGB")
                img = transform(img)
                __images_idx_to_cache[idx] = img
            query_images.append(img)
            query_labels.append(cls_ids[cls])

    logging.info("Loading support images...")
    for cls, idxs in support_images_classes_to_idx.items():
        for idx in idxs:
            if idx in __images_idx_to_cache:
                img = __images_idx_to_cache[idx]
            else:
                img = Image.open(samples[idx]).convert("RGB")
                img = transform(img)
                __images_idx_to_cache[idx] = img
            support_images.append(img)
            support_labels.append(cls_ids[cls])

    query_tensor = torch.stack(query_images)                          # [K*Q, C, H, W]
    query_tensor = query_tensor.view(-1, Q, *query_tensor.shape[1:])  # [K, Q, C, H, W]

    logging.info(f"Done loading. support={len(support_images)}, query={len(query_images)}, groups={query_tensor.shape[0]}")
    return torch.stack(support_images).to(DEVICE), \
        torch.stack([torch.tensor(i) for i in support_labels]).to(DEVICE), \
        query_tensor.to(DEVICE), \
        torch.stack([torch.tensor(i) for i in query_labels])[::Q].to(DEVICE)

def get_backbone(name="resnet18"):
    if name == "resnet18":
        model = models.resnet18(weights="DEFAULT")
        model.fc = nn.Identity()
        out_dim = 512

    elif name == "resnet50":
        model = models.resnet50(weights="DEFAULT")
        model.fc = nn.Identity()
        out_dim = 2048

    elif name == "mobilenet_v3":
        model = models.mobilenet_v3_small(weights="DEFAULT")
        model.classifier = nn.Identity()
        out_dim = 576

    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(weights="DEFAULT")
        model.classifier = nn.Identity()
        out_dim = 1280

    elif name == "vit_b_16":
        model = models.vit_b_16(weights="DEFAULT")
        model.heads = nn.Identity()
        out_dim = 768

    elif name == "densenet121":
        model = models.densenet121(weights="DEFAULT")
        model.classifier = nn.Identity()
        out_dim = 1024

    elif name == "densenet169":
        model = models.densenet169(weights="DEFAULT")
        model.classifier = nn.Identity()
        out_dim = 1664

    else:
        raise ValueError(f"Unknown backbone: {name}")

    return model.to(DEVICE), out_dim

def _forward_in_batches(model, sup_imgs, sup_labels, qry_imgs, batch_size=32):
    # return model(
    #     support_images=sup_imgs,
    #     support_labels=sup_labels,
    #     query_images=qry_imgs,
    # )

    outputs = []
    for i in range(0, len(qry_imgs), batch_size):
        batch = qry_imgs[i:i+batch_size]
        scores = model(
            support_images=sup_imgs,
            support_labels=sup_labels,
            query_images=batch,
        )
        outputs.append(scores)
    return torch.cat(outputs, dim=0)

def run_eval(model, N, Q, seed):
    sup_imgs, sup_labels, qry_imgs, qry_labels = random_sample(N=N, Q=Q, seed=seed)

    # logging.info(f"support tensor: {len(sup_imgs)} images  |  query tensor: {len(qry_imgs)} images")
    logging.info(f"Running model... seed: {seed}")
    with torch.no_grad():
        scores = _forward_in_batches(model, sup_imgs, sup_labels, qry_imgs)
    # logging.info(f"Scores shape: {list(scores.shape)}")
    # logging.info(scores)

    _, predicted_labels = torch.max(scores, 1)

    per_class_correct = defaultdict(int)
    per_class_total = defaultdict(int)

    for true, pred in zip(qry_labels, predicted_labels):
        true = int(true.item())
        pred = int(pred.item())

        per_class_total[true] += 1
        if true == pred:
            per_class_correct[true] += 1

    per_class_acc = {}
    for cls in per_class_total:
        acc = per_class_correct[cls] / per_class_total[cls]
        per_class_acc[cls] = acc

    logging.info("Per-class accuracy:")
    for cls, acc in per_class_acc.items():
        logging.info(f"Class {idx_to_cls[cls]}: {acc * 100:.2f}% (n={per_class_total[cls]})")

    acc_values = np.array(list(per_class_acc.values()))

    mean = np.mean(acc_values)
    std = np.std(acc_values)
    var = np.var(acc_values)
    min_ = np.min(acc_values)
    max_ = np.max(acc_values)
    p5, p50, p95 = np.percentile(acc_values, [5, 50, 95])

    logging.info(
        "Per-class Accuracy Stats → "
        f"mean: {mean*100:.2f}% | "
        f"std: {std*100:.2f}% | "
        f"var: {var:.6f} | "
        f"min: {min_*100:.2f}% | "
        f"p5: {p5*100:.2f}% | "
        f"median: {p50*100:.2f}% | "
        f"p95: {p95*100:.2f}% | "
        f"max: {max_*100:.2f}%"
    )

    return per_class_acc, mean

def main():

    logging.info(f"Device: {DEVICE}")
    load_dataset()

    backbones = [
        "resnet18",
        # "resnet50",
        "mobilenet_v3",
        "efficientnet_b0",
        # "vit_b_16",
        "densenet121",
        # "densenet169"
    ]

    I = 5

    for backbone_name in backbones:

        backbone, out_dim = get_backbone(backbone_name)
        model = prototypical_network.PrototypicalNetworks(backbone).to(DEVICE)
        model.eval()

        n_params  = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logging.info(f"\n=== Testing {backbone_name} params: {n_params} ===")

        for N in [10]: #[3, 5, 10]:
            for Q in [5]: #[1, 3, 5]:
                per_class_history = defaultdict(list)   # key = class, value = list of accuracies
                macro_accuracies = []
    
                for i in range(I):
                    seed = hash((backbone_name, N, Q, i)) % (2**31)
                    per_class_acc, macro_acc = run_eval(model=model, N=N, Q=Q, seed=seed)
    
                    macro_accuracies.append(macro_acc)
    
                    for cls, acc in per_class_acc.items():
                        per_class_history[cls].append(acc)
    
                logging.info(f"Backbone: {backbone_name}  I: {I}  N: {N}  Q: {Q}")
    
                for cls in sorted(per_class_history.keys()):
                    values = np.array(per_class_history[cls])
    
                    mean = np.mean(values)
                    std = np.std(values)
                    min_ = np.min(values)
                    max_ = np.max(values)
                    p5, p50, p95 = np.percentile(values, [5, 50, 95])
    
                    logging.info(
                        f"Class {idx_to_cls[cls]} → "
                        f"mean: {mean*100:.2f}% | "
                        f"std: {std*100:.2f}% | "
                        f"min: {min_*100:.2f}% | "
                        f"p5: {p5*100:.2f}% | "
                        f"median: {p50*100:.2f}% | "
                        f"p95: {p95*100:.2f}% | "
                        f"max: {max_*100:.2f}%"
                    )

if __name__ == "__main__":
    main()

# - need to add memory (ram & VRAM)
# - need like estimated time to finish
# - episodic sampling without reusing data, the argument was we were measuring model's
#   memorization instead of generalization
# - accuracy per class, instead of accuracy per run, since different classes
#   have different number of queries, a class with 1 query achieving 100% accuracy
#   will have great effects to other class with 50 query images but only 20% accuracy.
#   use f1_score too
# - location split
