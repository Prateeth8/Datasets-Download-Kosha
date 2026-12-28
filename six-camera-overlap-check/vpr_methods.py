"""Visual place recognition methods behind one interface, for vpr_benchmark.py.

Every method takes a list of image files and returns either
  * one L2-normalised descriptor per image (similarity = dot product), or
  * for Patch-NetVLAD, a full similarity matrix (global retrieval, then patch re-ranking).

  bow           dictionary histogram: RootSIFT words (k-means), tf-idf, cosine
  vlad          VLAD over RootSIFT (k-means centres, intra + power normalisation)
  netvlad       VGG16 + NetVLAD + whitened PCA 4096 (Patch-NetVLAD authors' Mapillary weights)
  patchnetvlad  NetVLAD retrieval, re-ranked by patch descriptors with rapid spatial scoring
  eigenplaces   ResNet50, 2048-d (ICCV 2023)
  salad         DINOv2-B + optimal-transport aggregation, 8448-d (CVPR 2024)
  boq           DINOv2-B + Bag of Queries, 12288-d (CVPR 2024)
  megaloc       DINOv2-B, trained on five datasets, 8448-d (2025)

The two classical methods learn their dictionary from frames of the take itself (no labels).
The learned methods are used with their published weights, nothing is trained here.
NetVLAD and Patch-NetVLAD are re-implemented here in a few lines so the authors' checkpoints
load without their package (which needs faiss); the layer maths follows their code.
"""
from __future__ import annotations

import os
import time

import cv2
import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PNV_URL = "https://huggingface.co/TobiasRobotics/Patch-NetVLAD/resolve/main/mapillary_WPCA{}.pth.tar"


def l2n(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


# --------------------------------------------------------------------------------------
# Classical: RootSIFT local features, shared by bow and vlad
# --------------------------------------------------------------------------------------
def rootsift(path: str, width: int = 640, max_kp: int = 1500) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    scale = width / max(img.shape)
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, desc = cv2.SIFT_create(nfeatures=max_kp).detectAndCompute(img, None)
    if desc is None:
        return np.zeros((0, 128), np.float32)
    desc = desc / np.maximum(desc.sum(axis=1, keepdims=True), 1e-12)
    return np.sqrt(desc).astype(np.float32)


def local_features(paths, ctx):
    """RootSIFT of every image, computed once per run and shared between bow and vlad."""
    if "rootsift" not in ctx.shared:
        t0 = time.time()
        ctx.shared["rootsift"] = [rootsift(p) for p in ctx.progress(paths, "RootSIFT")]
        ctx.shared["rootsift_s"] = time.time() - t0
    return ctx.shared["rootsift"], ctx.shared["rootsift_s"]


def kmeans(feats, k, ctx, per_image=200, max_images=600):
    from sklearn.cluster import MiniBatchKMeans
    rng = np.random.default_rng(0)
    pick = np.linspace(0, len(feats) - 1, min(len(feats), max_images)).astype(int)
    sample = []
    for i in pick:
        f = feats[i]
        sample.append(f[rng.choice(len(f), min(len(f), per_image), replace=False)])
    sample = np.concatenate(sample)
    k = int(min(k, max(2, len(sample) // 20)))
    km = MiniBatchKMeans(n_clusters=k, batch_size=4096, n_init=3, random_state=0).fit(sample)
    return km.cluster_centers_.astype(np.float32)


def nearest(f, centres):
    d = (f * f).sum(1, keepdims=True) - 2 * f @ centres.T + (centres * centres).sum(1)[None]
    return d.argmin(1)


def describe_bow(paths, ctx, k=1024):
    feats, sift_s = local_features(paths, ctx)
    t0 = time.time()
    centres = kmeans(feats, k, ctx)
    hist = np.zeros((len(feats), len(centres)), np.float32)
    for i, f in enumerate(feats):
        if len(f):
            hist[i] = np.bincount(nearest(f, centres), minlength=len(centres))
    idf = np.log(len(feats) / np.maximum((hist > 0).sum(0), 1))
    tf = hist / np.maximum(hist.sum(1, keepdims=True), 1)
    return {"desc": l2n(tf * idf), "seconds": sift_s + time.time() - t0}


def describe_vlad(paths, ctx, k=64):
    feats, sift_s = local_features(paths, ctx)
    t0 = time.time()
    centres = kmeans(feats, k, ctx)
    out = np.zeros((len(feats), len(centres), 128), np.float32)
    for i, f in enumerate(feats):
        if len(f):
            a = nearest(f, centres)
            np.add.at(out[i], a, f - centres[a])
    out /= np.maximum(np.linalg.norm(out, axis=2, keepdims=True), 1e-12)   # intra-normalisation
    out = out.reshape(len(feats), -1)
    out = np.sign(out) * np.sqrt(np.abs(out))                              # power normalisation
    return {"desc": l2n(out), "seconds": sift_s + time.time() - t0}


# --------------------------------------------------------------------------------------
# Learned global descriptors
# --------------------------------------------------------------------------------------
def load_batch(paths, size_hw, device):
    """Image files -> normalised float tensor [B,3,H,W] (RGB, ImageNet mean/std)."""
    import torch
    h, w = size_hw
    arr = np.empty((len(paths), h, w, 3), np.uint8)
    for i, p in enumerate(paths):
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(p)
        shrink = img.shape[0] >= h and img.shape[1] >= w
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)
        arr[i] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(arr).to(device).permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def run_global(paths, ctx, model, size_hw, name, pick=lambda y: y):
    import torch
    import torch.nn.functional as F
    model = model.eval().to(ctx.device)
    out = []
    t0 = time.time()
    with torch.inference_mode():
        for i in ctx.progress(range(0, len(paths), ctx.batch), name):
            y = pick(model(load_batch(paths[i:i + ctx.batch], size_hw, ctx.device)))
            out.append(F.normalize(y.float(), dim=1).cpu().numpy())
    seconds = time.time() - t0
    del model
    if ctx.device.startswith("cuda"):
        torch.cuda.empty_cache()
    return {"desc": np.concatenate(out), "seconds": seconds}


def describe_eigenplaces(paths, ctx):
    import torch
    # EigenPlaces builds its backbone through CosPlace's hub repository; trust it up front,
    # otherwise torch.hub stops to ask on the terminal.
    torch.hub.list("gmberton/cosplace", trust_repo=True)
    model = torch.hub.load("gmberton/eigenplaces", "get_trained_model", backbone="ResNet50",
                           fc_output_dim=2048, trust_repo=True)
    return run_global(paths, ctx, model, (512, 512), "EigenPlaces")


def describe_salad(paths, ctx):
    import torch
    model = torch.hub.load("serizba/salad", "dinov2_salad", trust_repo=True)
    return run_global(paths, ctx, model, (322, 322), "SALAD")


def describe_boq(paths, ctx):
    import torch
    model = torch.hub.load("amaralibey/bag-of-queries", "get_trained_boq", backbone_name="dinov2",
                           output_dim=12288, trust_repo=True)
    return run_global(paths, ctx, model, (322, 322), "BoQ", pick=lambda y: y[0])


def describe_megaloc(paths, ctx):
    import torch
    model = torch.hub.load("gmberton/MegaLoc", "get_trained_model", trust_repo=True)
    return run_global(paths, ctx, model, (322, 322), "MegaLoc")


# --------------------------------------------------------------------------------------
# NetVLAD and Patch-NetVLAD (VGG16 conv5_3 + NetVLAD + WPCA), authors' checkpoints
# --------------------------------------------------------------------------------------
def build_netvlad(num_pcs: int, ctx):
    import torch
    import torch.nn as nn
    import torchvision

    path = os.path.join(ctx.weights_dir, f"mapillary_WPCA{num_pcs}.pth.tar")
    if not os.path.isfile(path):
        os.makedirs(ctx.weights_dir, exist_ok=True)
        print(f"  downloading {os.path.basename(path)}")
        torch.hub.download_url_to_file(PNV_URL.format(num_pcs), path)
    # A 2021 checkpoint holding more than tensors, from the authors' Hugging Face repository.
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = {k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()}
    clusters, dim = state["pool.centroids"].shape

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(*list(torchvision.models.vgg16(weights=None).features.children())[:-2])
            self.pool = nn.Module()
            self.pool.conv = nn.Conv2d(dim, clusters, kernel_size=1, bias="pool.conv.bias" in state)
            self.pool.centroids = nn.Parameter(torch.zeros(clusters, dim))
            self.WPCA = nn.Sequential(nn.Conv2d(clusters * dim, num_pcs, kernel_size=1))

        def residuals(self, images):
            """Per-location VLAD residuals [N, K, C, h, w]."""
            x = nn.functional.normalize(self.encoder(images), dim=1)
            soft = torch.softmax(self.pool.conv(x), dim=1)
            return (x[:, None] - self.pool.centroids[None, :, :, None, None]) * soft[:, :, None]

        def pca(self, v):
            """[M, K*C] -> whitened, L2-normalised [M, num_pcs]."""
            w = self.WPCA[0]
            return nn.functional.normalize(nn.functional.linear(v, w.weight.flatten(1), w.bias), dim=-1)

        def global_desc(self, res):
            v = nn.functional.normalize(res.sum(dim=(3, 4)), dim=2)        # intra-normalisation
            return self.pca(nn.functional.normalize(v.flatten(1), dim=1))

        def patch_desc(self, res, patch):
            """Patch-NetVLAD: residuals averaged over patch x patch windows, stride 1 -> [N, P, num_pcs]."""
            n, k, c, h, w = res.shape
            v = nn.functional.avg_pool2d(res.reshape(n, k * c, h, w), patch, stride=1)
            p = v.shape[2] * v.shape[3]
            v = nn.functional.normalize(v.reshape(n, k, c, p), dim=2)
            v = nn.functional.normalize(v.reshape(n, k * c, p), dim=1)
            return self.pca(v.permute(0, 2, 1).reshape(n * p, k * c)).reshape(n, p, -1)

    net = Net()
    net.load_state_dict(state, strict=True)
    return net.eval().to(ctx.device)


def describe_netvlad(paths, ctx, size_hw=(480, 640)):
    import torch
    net = build_netvlad(4096, ctx)
    out = []
    t0 = time.time()
    batch = max(1, min(ctx.batch, 8))
    with torch.inference_mode():
        for i in ctx.progress(range(0, len(paths), batch), "NetVLAD"):
            out.append(net.global_desc(net.residuals(load_batch(paths[i:i + batch], size_hw, ctx.device))).cpu().numpy())
    seconds = time.time() - t0
    del net
    if ctx.device.startswith("cuda"):
        torch.cuda.empty_cache()
    return {"desc": np.concatenate(out), "seconds": seconds}


def spatial_scores(q, db, xy):
    """Patch-NetVLAD rapid spatial scoring of one query against M candidates.

    q [P, D], db [M, P, D] patch descriptors (L2-normalised), xy [2, P] patch grid positions.
    Mutual nearest patches vote; the score rewards matches that share one common shift.
    Returns [M] in 0..1, larger = better.
    """
    import torch
    sim = torch.einsum("pd,mkd->mpk", q, db)
    fw = sim.argmax(dim=1)                                 # best query patch for each candidate patch
    bw = sim.argmax(dim=2)                                 # best candidate patch for each query patch
    ar = torch.arange(db.shape[1], device=db.device)
    mutual = (bw.gather(1, fw) == ar[None]).float()        # [M, P]
    d = xy[:, None, :].float() - xy[:, fw].float()         # [2, M, P] shift of each match
    n = mutual.sum(1).clamp(min=1)
    res = (d - ((d * mutual).sum(2) / n)[:, :, None]).abs()
    xmax, ymax = xy[0].max().float(), xy[1].max().float()
    score = (((xmax - res[0]) ** 2 + (ymax - res[1]) ** 2) * mutual).sum(1) / q.shape[0]
    return score / (xmax ** 2 + ymax ** 2)


def describe_patchnetvlad(paths, ctx, size_hw=(480, 640), patch=5, num_pcs=512):
    """Returns a full similarity matrix: NetVLAD-512 cosine everywhere, and for each query the
    top candidates in every other camera replaced by 2 + patch score (so they rank first)."""
    import torch
    n = len(paths)
    net = build_netvlad(num_pcs, ctx)
    h, w = size_hw[0] // 16 - patch + 1, size_hw[1] // 16 - patch + 1
    need_gb = n * h * w * num_pcs * 2 / 1e9
    if need_gb > ctx.max_patch_gb:
        raise MemoryError(f"patch descriptors need {need_gb:.1f} GB of RAM (limit --max-patch-gb "
                          f"{ctx.max_patch_gb}); use a larger --every or raise the limit")
    glob = np.empty((n, num_pcs), np.float32)
    local = torch.empty((n, h * w, num_pcs), dtype=torch.float16)
    t0 = time.time()
    batch = max(1, min(ctx.batch, 4))
    with torch.inference_mode():
        for i in ctx.progress(range(0, n, batch), "Patch-NetVLAD features"):
            res = net.residuals(load_batch(paths[i:i + batch], size_hw, ctx.device))
            glob[i:i + batch] = net.global_desc(res).cpu().numpy()
            local[i:i + batch] = net.patch_desc(res, patch).half().cpu()
    del net
    ys, xs = np.divmod(np.arange(h * w), w)
    xy = torch.from_numpy(np.stack([xs, ys])).to(ctx.device)
    sim = glob @ glob.T
    out = sim.copy()
    t_count, same = ctx.n_moments, np.zeros((ctx.n_moments, 6, 6), np.float32)

    def match(q, cand):
        qf = local[q].to(ctx.device).float()
        scores = []
        for s in range(0, len(cand), 16):
            dbf = local[torch.as_tensor(cand[s:s + 16])].to(ctx.device).float()
            scores.append(spatial_scores(qf, dbf, xy).cpu().numpy())
        return np.concatenate(scores)

    with torch.inference_mode():
        for q in ctx.progress(range(n), "Patch-NetVLAD re-ranking"):
            t, i = divmod(q, 6)
            others = [j for j in range(6) if j != i]
            # the five frames of the same moment, for the overlap-agreement measure
            same[t, i, others] = match(q, [t * 6 + j for j in others])
            cand = []
            for j in others:
                col = np.arange(t_count) * 6 + j
                row = np.where(ctx.allowed[t], sim[q, col], -np.inf)
                top = np.argsort(-row)[:ctx.rerank]
                cand.extend(col[top[np.isfinite(row[top])]].tolist())
            if cand:
                out[q, cand] = 2.0 + match(q, cand)
    seconds = time.time() - t0
    if ctx.device.startswith("cuda"):
        torch.cuda.empty_cache()
    return {"sim": out, "same": same, "dim": num_pcs, "seconds": seconds,
            "note": f"NetVLAD-{num_pcs} retrieval, top {ctx.rerank} per camera re-ranked on "
                    f"{h * w} patches ({patch}x{patch}), rapid spatial scoring"}


METHODS = {
    "bow": describe_bow,
    "vlad": describe_vlad,
    "netvlad": describe_netvlad,
    "patchnetvlad": describe_patchnetvlad,
    "eigenplaces": describe_eigenplaces,
    "salad": describe_salad,
    "boq": describe_boq,
    "megaloc": describe_megaloc,
}
LABELS = {
    "bow": "BoW (RootSIFT words, tf-idf)", "vlad": "VLAD (RootSIFT)", "netvlad": "NetVLAD",
    "patchnetvlad": "Patch-NetVLAD", "eigenplaces": "EigenPlaces", "salad": "SALAD",
    "boq": "BoQ", "megaloc": "MegaLoc",
}
