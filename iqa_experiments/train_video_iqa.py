from __future__ import annotations

import argparse
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from iqa.backbones.registry import load_backbone
from iqa.datasets import VideoDecodeConfig, VideoMOSDataset
from iqa.metrics import MetricPack
from iqa.models import MLPRegressor
from iqa.utils import ensure_dir, get_device, set_seed, write_json


@torch.no_grad()
def eval_video(
    *,
    backbone,
    head: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[MetricPack, np.ndarray, np.ndarray]:
    head.eval()
    ys: List[float] = []
    ps: List[float] = []

    for x, y in loader:
        # x: (B,K,C,H,W)
        b, k = x.shape[:2]
        x = x.view(b * k, *x.shape[2:]).to(device, non_blocking=True)
        emb = backbone.model.encode_image(x).view(b, k, -1).mean(dim=1)
        pred = head(emb).detach().cpu().numpy().reshape(-1)
        ys.extend(y.numpy().reshape(-1).tolist())
        ps.extend(pred.tolist())

    pack = MetricPack.from_arrays(ys, ps)
    return pack, np.asarray(ys, dtype=np.float64), np.asarray(ps, dtype=np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Dataset CSV with columns path,mos,split[,prompt]")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=123)

    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)

    ap.add_argument("--num-frames", type=int, default=8)

    ap.add_argument("--backbone", default="openclip", choices=["openclip", "mamba-clip"])
    ap.add_argument("--openclip-model", default="ViT-B-32")
    ap.add_argument("--openclip-pretrained", default="laion2b_s34b_b79k")
    ap.add_argument("--mamba-ckpt", default=None)

    ap.add_argument("--head-hidden", type=int, default=512)
    ap.add_argument("--head-dropout", type=float, default=0.1)

    args = ap.parse_args()

    ensure_dir(args.outdir)
    set_seed(args.seed)
    device = get_device(args.device)

    backbone = load_backbone(
        name=args.backbone,
        device=device,
        openclip_model=args.openclip_model,
        openclip_pretrained=args.openclip_pretrained,
        mamba_ckpt=args.mamba_ckpt,
    )

    decode_cfg = VideoDecodeConfig(num_frames=args.num_frames)
    train_ds = VideoMOSDataset(args.csv, split="train", preprocess_pil=backbone.preprocess_pil, decode_cfg=decode_cfg)
    val_ds = VideoMOSDataset(args.csv, split="val", preprocess_pil=backbone.preprocess_pil, decode_cfg=decode_cfg)
    test_ds = VideoMOSDataset(args.csv, split="test", preprocess_pil=backbone.preprocess_pil, decode_cfg=decode_cfg)

    train_ld = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    val_ld = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_ld = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    head = MLPRegressor(backbone.embed_dim, hidden=args.head_hidden, dropout=args.head_dropout).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val = float("-inf")
    best_state: Dict[str, torch.Tensor] | None = None

    for ep in range(1, args.epochs + 1):
        head.train()
        pbar = tqdm(train_ld, desc=f"train ep {ep}/{args.epochs}", leave=False)
        for x, y in pbar:
            # x: (B,K,C,H,W)
            b, k = x.shape[:2]
            x = x.view(b * k, *x.shape[2:]).to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.no_grad():
                emb = backbone.model.encode_image(x).view(b, k, -1).mean(dim=1)
            pred = head(emb)
            loss = F.mse_loss(pred, y)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            pbar.set_postfix(loss=float(loss.detach().cpu()))

        val_pack, val_y, val_p = eval_video(backbone=backbone, head=head, loader=val_ld, device=device)
        if val_pack.score > best_val:
            best_val = val_pack.score
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

        print(f"[ep {ep}] val SRCC={val_pack.srcc:.4f} PLCC={val_pack.plcc:.4f} score={val_pack.score:.4f}")

    if best_state is None:
        raise RuntimeError("Training did not produce a best_state (unexpected).")

    head.load_state_dict(best_state)
    test_pack, test_y, test_p = eval_video(backbone=backbone, head=head, loader=test_ld, device=device)
    print(f"[BEST] test SRCC={test_pack.srcc:.4f} PLCC={test_pack.plcc:.4f} score={test_pack.score:.4f}")

    torch.save({"head": head.state_dict(), "embed_dim": backbone.embed_dim}, os.path.join(args.outdir, "best_head.pt"))

    metrics = {
        "val": val_pack,
        "test": test_pack,
        "config": vars(args),
    }
    write_json(os.path.join(args.outdir, "metrics.json"), metrics)

    import pandas as pd

    pd.DataFrame({"y_true": val_y, "y_pred": val_p}).to_csv(os.path.join(args.outdir, "predictions_val.csv"), index=False)
    pd.DataFrame({"y_true": test_y, "y_pred": test_p}).to_csv(os.path.join(args.outdir, "predictions_test.csv"), index=False)


if __name__ == "__main__":
    main()

