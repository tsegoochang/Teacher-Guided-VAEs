#!/usr/bin/env python3
"""Prepare datasets in the package-local paths used by the scripts.

Default paths:
  CIFAR-10:          code/cifar10/data
  CIFAR-100:         code/cifar100/data
  Tiny-ImageNet-200: code/tinyimage200/data/tiny-imagenet-200
"""
import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
TINY_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"


def prepare_cifar10(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    from torchvision import datasets
    print(f"[cifar10] checking/downloading at {root}")
    datasets.CIFAR10(root=str(root), train=True, download=True)
    datasets.CIFAR10(root=str(root), train=False, download=True)
    print("[cifar10] done")


def prepare_cifar100(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    from torchvision import datasets
    print(f"[cifar100] checking/downloading at {root}")
    datasets.CIFAR100(root=str(root), train=True, download=True)
    datasets.CIFAR100(root=str(root), train=False, download=True)
    print("[cifar100] done")


def prepare_tiny(root: Path, force: bool = False) -> None:
    if (root / "wnids.txt").exists() and (root / "train").exists() and not force:
        print(f"[tinyimagenet200] already present at {root}")
        return
    data_dir = root.parent
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "tiny-imagenet-200.zip"
    if force and root.exists():
        shutil.rmtree(root)
    if not zip_path.exists():
        print(f"[tinyimagenet200] downloading {TINY_URL}")
        print(f"[tinyimagenet200] to {zip_path}")
        urllib.request.urlretrieve(TINY_URL, zip_path)
    else:
        print(f"[tinyimagenet200] using existing zip {zip_path}")
    print(f"[tinyimagenet200] extracting into {data_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)
    if not (root / "wnids.txt").exists():
        raise RuntimeError(f"Tiny-ImageNet extraction did not create expected folder: {root}")
    print(f"[tinyimagenet200] done at {root}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="all", help="Comma-separated: all,cifar10,cifar100,tinyimagenet200")
    ap.add_argument("--cifar10-root", type=Path, default=PACKAGE_ROOT / "code" / "cifar10" / "data")
    ap.add_argument("--cifar100-root", type=Path, default=PACKAGE_ROOT / "code" / "cifar100" / "data")
    ap.add_argument("--tiny-root", type=Path, default=PACKAGE_ROOT / "code" / "tinyimage200" / "data" / "tiny-imagenet-200")
    ap.add_argument("--force-tiny", action="store_true")
    args = ap.parse_args()

    requested = [x.strip().lower() for x in args.datasets.split(",") if x.strip()]
    if "all" in requested:
        requested = ["cifar10", "cifar100", "tinyimagenet200"]

    for name in requested:
        if name in {"cifar10", "c10"}:
            prepare_cifar10(args.cifar10_root.resolve())
        elif name in {"cifar100", "c100"}:
            prepare_cifar100(args.cifar100_root.resolve())
        elif name in {"tiny", "tinyimagenet", "tinyimagenet200", "tiny-imagenet-200"}:
            prepare_tiny(args.tiny_root.resolve(), force=args.force_tiny)
        else:
            raise SystemExit(f"Unknown dataset: {name}")

    print("[done] dataset preparation complete")
    print(f"  CIFAR-10:          {args.cifar10_root.resolve()}")
    print(f"  CIFAR-100:         {args.cifar100_root.resolve()}")
    print(f"  Tiny-ImageNet-200: {args.tiny_root.resolve()}")


if __name__ == "__main__":
    main()
