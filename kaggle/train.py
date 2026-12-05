"""Fine-tune ResNet-50 on Food-101 with DDP (Kaggle script kernel, GPU T4 x2)."""
import csv
import glob
import json
import math
import os
import random
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torchvision
from PIL import Image, ImageFile
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms as T

ImageFile.LOAD_TRUNCATED_IMAGES = True

MODE = "auto"              # "auto" | "smoke" | "bench"
STUDENT_ID = "FA23-BCS-108"
FIRST_EPOCHS = 16
RETRAIN_EPOCHS = 5
RETRAIN_SAMPLE = 30000
SEED = 7600817
IMG_SIZE = 224
EVAL_RESIZE = 256
BATCH_PER_GPU = 128
FIRST_LR = 0.05            # peak LR, global batch 256
RETRAIN_LR = 0.002         # gentle: keep the converged model in its basin
RETRAIN_WARMUP_ITERS = 50
OUT = "/kaggle/working"
MEAN = [0.485, 0.456, 0.406]; STD = [0.229, 0.224, 0.225]

# ===========================================================================
# !!! THE SERVING APP MUST USE EXACTLY THIS PREPROCESSING (PIL RGB image):
#     Resize(EVAL_RESIZE) -> CenterCrop(IMG_SIZE) -> ToTensor -> Normalize(MEAN, STD)
# ===========================================================================


def eval_transform():
    return T.Compose([T.Resize(EVAL_RESIZE), T.CenterCrop(IMG_SIZE), T.ToTensor(),
                      T.Normalize(MEAN, STD)])


def train_transform():
    return T.Compose([T.RandomResizedCrop(IMG_SIZE, scale=(0.35, 1.0)),
                      T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(MEAN, STD)])


class ImgDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        with Image.open(path) as im:
            img = im.convert("RGB")
        return self.transform(img), label


# ---------------------------------------------------------------- inputs
def print_tree(root, max_depth=4, max_entries=15):
    print(f"--- tree of {root} ---")

    def rec(path, depth):
        try:
            names = sorted(n for n in os.listdir(path) if n != "__MACOSX")
        except OSError:
            return
        for n in names[:max_entries]:
            print("  " * depth + n)
            full = os.path.join(path, n)
            if os.path.isdir(full) and depth + 1 < max_depth:
                rec(full, depth + 1)
        if len(names) > max_entries:
            print("  " * depth + f"... ({len(names) - max_entries} more)")

    rec(root, 0)


def walk_input(root="/kaggle/input"):
    for r, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != "__MACOSX")
        yield r, dirs, files


def locate_inputs():
    images_dir = ckpt_dir = batch_dir = None
    batch_fallback = None
    for r, dirs, files in walk_input():
        if os.path.basename(r) == "images" and "apple_pie" in dirs:
            images_dir = images_dir or r
            dirs.clear()  # don't enumerate 101k image files
            continue
        if ckpt_dir is None and "pdc-a2-checkpoint" in r and "train.txt" in files and "test.txt" in files:
            ckpt_dir = r
        if "pdc-a2-batches" in r:
            if batch_fallback is None:
                batch_fallback = r
            if batch_dir is None and glob.glob(os.path.join(r, "*.csv")):
                batch_dir = r
    batch_dir = batch_dir or batch_fallback
    print(f"images_dir: {images_dir}\nckpt_dir:   {ckpt_dir}\nbatch_dir:  {batch_dir}")
    if images_dir is None:
        raise RuntimeError("Could not find Food-101 'images' dir (with apple_pie/) under /kaggle/input")
    if ckpt_dir is None:
        raise RuntimeError("Could not find pdc-a2-checkpoint dir with train.txt and test.txt")
    return images_dir, ckpt_dir, batch_dir


def read_ids(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def make_samples(ids, images_dir, class_idx):
    return [(os.path.join(images_dir, i + ".jpg"), class_idx[i.split("/")[0]]) for i in ids]


def per_class_subset(ids, classes, n):
    rng = random.Random(SEED)
    by_cls = {c: [] for c in classes}
    for i in ids:
        by_cls[i.split("/")[0]].append(i)
    out = []
    for c in classes:
        out += rng.sample(by_cls[c], min(n, len(by_cls[c])))
    return out


def natural_key(path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(path))]


def read_batch_csv(path, images_dir, class_idx, test_set):
    samples, skipped, in_test = [], 0, 0
    with open(path, newline="", encoding="utf-8-sig") as f:  # tolerate a BOM
        for row in csv.DictReader(f):
            row = {(k or "").strip().lower(): v for k, v in row.items()}
            image_id = (row.get("image_id") or "").strip().lstrip("/")
            if image_id.startswith("images/"):
                image_id = image_id[len("images/"):]
            if image_id.lower().endswith(".jpg"):
                image_id = image_id[:-4]
            label = (row.get("label") or "").strip()
            fpath = os.path.join(images_dir, image_id + ".jpg")
            if image_id in test_set:  # never train on test images
                in_test += 1
                continue
            if label not in class_idx or not image_id or not os.path.isfile(fpath):
                skipped += 1
                continue
            samples.append((fpath, class_idx[label]))
    print(f"batch rows used: {len(samples)}, skipped (bad label/missing file): {skipped}, "
          f"skipped (in test.txt): {in_test}")
    if not samples:
        print("WARNING: no usable rows in the batch file; retraining on the replay sample only")
    return samples, skipped + in_test


def prewarm(samples, threads=32):
    """Read every image once with many threads so later epochs hit the page cache.
    Kaggle's /kaggle/input is network storage: a cold first epoch is latency-bound
    (~64 img/s measured), parallel reads hide that latency."""
    paths = sorted({p for p, _ in samples})
    t0, failed = time.time(), 0

    def read(path):
        try:
            with open(path, "rb") as f:
                while f.read(1 << 20):
                    pass
            return 0
        except OSError:
            return 1

    with ThreadPoolExecutor(threads) as ex:
        failed = sum(ex.map(read, paths, chunksize=64))
    print(f"prewarm: read {len(paths)} files in {time.time() - t0:.0f}s ({failed} failed)", flush=True)


# ---------------------------------------------------------------- model
def build_model(num_classes, pretrained):
    weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = torchvision.models.resnet50(weights=weights)
    model.fc = nn.Linear(2048, num_classes)
    return model


def lr_at(it, total, warm, peak):
    if it < warm:
        return peak * (it + 1) / warm
    progress = (it - warm) / max(1, total - warm)
    return 0.5 * peak * (1 + math.cos(math.pi * progress))


def query_gpus():
    """GPU names via nvidia-smi, so the parent process never initialises CUDA (required for fork)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    return [l.strip() for l in out.splitlines() if l.strip()]


# ---------------------------------------------------------------- worker
def worker(rank, world_size, cfg, train_samples, test_samples, classes):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(cfg["port"])
    torch.cuda.set_device(rank)  # bind the GPU before NCCL init
    torch.set_num_threads(1)     # leave the 4 vCPUs to the DataLoader workers
    try:
        dist.init_process_group("nccl", rank=rank, world_size=world_size,
                                device_id=torch.device("cuda", rank))
    except TypeError:  # older torch without device_id
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.backends.cudnn.benchmark = True
    nw = max(2, (os.cpu_count() or 4) // world_size)
    if rank == 0:
        print(f"DDP: world_size={world_size}, torch sees {torch.cuda.device_count()} GPU(s)", flush=True)

    model = build_model(len(classes), pretrained=cfg["init_ckpt"] is None)
    if cfg["init_ckpt"] is not None:
        ckpt = torch.load(cfg["init_ckpt"], map_location="cpu", weights_only=True)
        assert ckpt["classes"] == classes, "checkpoint classes differ from dataset classes"
        model.load_state_dict(ckpt["state_dict"])
    model = model.cuda().to(memory_format=torch.channels_last)
    model = DDP(model, device_ids=[rank])

    ds = ImgDataset(train_samples, train_transform())
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True,
                                 seed=SEED, drop_last=True)
    loader = DataLoader(ds, batch_size=BATCH_PER_GPU, sampler=sampler, num_workers=nw,
                        pin_memory=True, persistent_workers=True, prefetch_factor=4,
                        drop_last=True)
    iters = len(loader)
    epochs = cfg["epochs"]
    total = epochs * iters
    warm = iters if cfg["warmup_cap"] is None else min(iters, cfg["warmup_cap"])

    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9, nesterov=True,
                          weight_decay=5e-5)
    scaler = torch.amp.GradScaler("cuda")

    epoch_secs, epoch_ips = [], []
    it = 0
    for e in range(epochs):
        sampler.set_epoch(e)
        model.train()
        loss_sum = torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        t0 = time.time()
        for x, y in loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(it, total, warm, cfg["lr"])
            x = x.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last)
            y = y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.detach()
            it += 1
        torch.cuda.synchronize()
        secs = time.time() - t0
        dist.all_reduce(loss_sum)
        mean_loss = loss_sum.item() / (iters * world_size)
        ips = iters * BATCH_PER_GPU * world_size / secs
        epoch_secs.append(secs)
        epoch_ips.append(ips)
        if rank == 0:
            print(f"epoch {e + 1}/{epochs} loss {mean_loss:.4f} time {secs:.1f}s {ips:.0f} img/s",
                  flush=True)

    result = {"epoch_seconds": epoch_secs, "epoch_ips": epoch_ips}

    del loader  # free train workers/prefetch before eval
    if cfg["evaluate"]:
        for b in model.module.buffers():  # eval every shard with rank 0's BN stats (= saved model)
            dist.broadcast(b, src=0)
        model = model.module  # plain module: no DDP collectives, so uneven shards can't hang
        model.eval()
        mine = test_samples[rank::world_size]
        tl = DataLoader(ImgDataset(mine, eval_transform()), batch_size=256, shuffle=False,
                        num_workers=nw, pin_memory=True)
        counts = torch.zeros(2, dtype=torch.int64, device="cuda")  # correct, total
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for x, y in tl:
                x = x.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last)
                y = y.cuda(non_blocking=True)
                pred = model(x).argmax(1)
                counts[0] += (pred == y).sum()
                counts[1] += y.numel()
        dist.all_reduce(counts)
        correct, n = int(counts[0].item()), int(counts[1].item())
        result.update(accuracy=correct / n, correct=correct, total=n)
        if rank == 0:
            print(f"TEST top-1 accuracy: {correct / n:.4f} ({correct}/{n})", flush=True)

    if rank == 0:
        if cfg["save"]:
            net = model.module if isinstance(model, DDP) else model
            torch.save({"arch": "resnet50", "classes": classes, "img_size": IMG_SIZE,
                        "eval_resize": EVAL_RESIZE,
                        "state_dict": {k: (v.detach().cpu().float().contiguous()
                                           if v.is_floating_point() else v.detach().cpu())
                                       for k, v in net.state_dict().items()}},
                       os.path.join(OUT, "model.pt"))
        with open(cfg["result_path"], "w") as f:
            json.dump(result, f)
    dist.barrier(device_ids=[rank])
    dist.destroy_process_group()


def run_training(world_size, cfg, train_samples, test_samples, classes):
    """Spawn DDP workers; returns (result dict from rank 0, wall seconds)."""
    cfg = dict(cfg, result_path=f"/tmp/result_{cfg['port']}.json")
    if os.path.exists(cfg["result_path"]):
        os.remove(cfg["result_path"])
    t0 = time.time()
    # Kaggle runs scripts as a notebook (__script__.ipynb), so 'spawn' can't re-import `worker`
    # from __main__. 'fork' works there as long as the parent never initialises CUDA.
    mp.start_processes(worker, args=(world_size, cfg, train_samples, test_samples, classes),
                       nprocs=world_size, start_method="fork")
    wall = time.time() - t0
    with open(cfg["result_path"]) as f:
        return json.load(f), wall


# ---------------------------------------------------------------- main
def main():
    t_start = time.time()
    print("=== INPUTS ===")
    print_tree("/kaggle/input")
    images_dir, ckpt_dir, batch_dir = locate_inputs()
    train_ids = read_ids(os.path.join(ckpt_dir, "train.txt"))
    test_ids = read_ids(os.path.join(ckpt_dir, "test.txt"))
    classes = sorted(d for d in os.listdir(images_dir)
                     if not d.startswith(".") and d != "__MACOSX" and os.path.isdir(os.path.join(images_dir, d)))
    assert len(classes) == 101, f"expected 101 classes, got {len(classes)}"
    class_idx = {c: i for i, c in enumerate(classes)}
    print(f"train ids: {len(train_ids)}, test ids: {len(test_ids)}, classes: {len(classes)}")

    print("=== GPU ===")
    gpu_names = query_gpus()  # no torch.cuda calls in the parent (fork-safe)
    world = len(gpu_names)
    print(f"GPU count: {world}")
    for name in gpu_names:
        print(name)
    assert world >= 1, "no GPU available"
    os.makedirs(OUT, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, "model.pt")
    if MODE in ("bench", "smoke") or not os.path.isfile(ckpt_path):
        # Download pretrained weights once here, so DDP workers don't race on the hub cache.
        torchvision.models.ResNet50_Weights.IMAGENET1K_V2.get_state_dict(progress=False)

    if MODE == "bench":
        print("=== RUN TYPE: BENCH ===")
        assert world >= 2, "bench needs 2 GPUs"
        train_samples = make_samples(train_ids, images_dir, class_idx)
        # 2 epochs per pass; time epoch 2 so page cache and cuDNN autotune are warm in both
        cfg = {"epochs": 2, "lr": FIRST_LR, "warmup_cap": None, "init_ckpt": None,
               "evaluate": False, "save": False}
        r1, _ = run_training(1, dict(cfg, port=29500), train_samples, [], classes)
        r2, _ = run_training(2, dict(cfg, port=29501), train_samples, [], classes)
        t1, t2 = r1["epoch_seconds"][1], r2["epoch_seconds"][1]
        bench = {"one_gpu_epoch_s": t1, "two_gpu_epoch_s": t2, "speedup": t1 / t2,
                 "one_gpu_img_per_s": r1["epoch_ips"][1], "two_gpu_img_per_s": r2["epoch_ips"][1],
                 "one_gpu_all_epochs_s": r1["epoch_seconds"], "two_gpu_all_epochs_s": r2["epoch_seconds"]}
        with open(os.path.join(OUT, "bench.json"), "w") as f:
            json.dump(bench, f, indent=2)
        print(json.dumps(bench, indent=2))
        return

    batch_name, n_used, n_skipped = None, 0, 0
    if MODE == "smoke":
        run_type = "SMOKE"
        train_samples = make_samples(per_class_subset(train_ids, classes, 30), images_dir, class_idx)
        test_samples = make_samples(per_class_subset(test_ids, classes, 20), images_dir, class_idx)
        cfg = {"epochs": 1, "lr": FIRST_LR, "warmup_cap": None, "init_ckpt": None}
    elif os.path.isfile(ckpt_path):
        run_type = "RETRAIN"
        csvs = sorted(glob.glob(os.path.join(batch_dir or "/nonexistent", "*.csv")), key=natural_key)
        if not csvs:
            raise RuntimeError(f"No batch CSV files found in {batch_dir}")
        batch_name = os.path.splitext(os.path.basename(csvs[-1]))[0]
        print(f"using batch file: {csvs[-1]}")
        batch_samples, n_skipped = read_batch_csv(csvs[-1], images_dir, class_idx, set(test_ids))
        n_used = len(batch_samples)
        sample_ids = random.Random(SEED).sample(train_ids, RETRAIN_SAMPLE)
        train_samples = batch_samples + make_samples(sample_ids, images_dir, class_idx)
        test_samples = make_samples(test_ids, images_dir, class_idx)
        cfg = {"epochs": RETRAIN_EPOCHS, "lr": RETRAIN_LR, "warmup_cap": RETRAIN_WARMUP_ITERS,
               "init_ckpt": ckpt_path}
    else:
        run_type = "FIRST"
        assert world >= 2, f"FIRST run must use GPU T4 x2, but only {world} GPU(s) are visible"
        train_samples = make_samples(train_ids, images_dir, class_idx)
        test_samples = make_samples(test_ids, images_dir, class_idx)
        cfg = {"epochs": FIRST_EPOCHS, "lr": FIRST_LR, "warmup_cap": None, "init_ckpt": None}
    print(f"=== RUN TYPE: {run_type} ===")
    print(f"n_train: {len(train_samples)}, n_test: {len(test_samples)}, epochs: {cfg['epochs']}")

    cfg.update(port=29500, evaluate=True, save=True)
    t_run = time.time()  # train_minutes = data staging + training + evaluation
    prewarm(train_samples + test_samples)
    result, _ = run_training(world, cfg, train_samples, test_samples, classes)
    train_minutes = round((time.time() - t_run) / 60, 1)
    acc = float(result["accuracy"])

    gpus, minutes = int(world), float(train_minutes)
    if run_type == "RETRAIN":
        # gpus/train_minutes must describe the FIRST run: fail loudly rather than overwrite them
        with open(os.path.join(ckpt_dir, "metrics.json")) as f:
            prev = json.load(f)
        gpus, minutes = int(prev["gpus"]), float(prev["train_minutes"])
    version = {"FIRST": "build-0", "RETRAIN": "retrain-pending", "SMOKE": "smoke"}[run_type]
    metrics = {"accuracy": round(acc, 4), "model_version": version,
               "trained_on_batch": batch_name if run_type == "RETRAIN" else "none",
               "gpus": gpus, "train_minutes": minutes, "student_id": STUDENT_ID}
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    ips = result["epoch_ips"]
    log = {"mode": run_type, "world_size": world, "gpu_names": gpu_names, "epochs": cfg["epochs"],
           "epoch_seconds": result["epoch_seconds"], "mean_img_per_s": sum(ips) / len(ips),
           "n_train": len(train_samples), "n_test": len(test_samples), "accuracy": acc,
           "batch_name": batch_name, "n_batch_rows_used": n_used, "n_skipped": n_skipped,
           "total_minutes": round((time.time() - t_start) / 60, 1),
           "torch_version": torch.__version__, "torchvision_version": torchvision.__version__}
    with open(os.path.join(OUT, "train_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print("=== metrics.json ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
