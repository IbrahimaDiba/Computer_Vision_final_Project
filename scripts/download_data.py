from __future__ import annotations

import shutil
from pathlib import Path

import kagglehub


DATASETS = {
    "breast_cancer_colorized": "medihunter/breast-cancer-medical-imaging-colorized-dataset",
}


def download_all(target_root: Path) -> None:
    target_root.mkdir(parents=True, exist_ok=True)
    for name, slug in DATASETS.items():
        print(f"Downloading {slug} ...")
        cache_path = Path(kagglehub.dataset_download(slug))
        dest = target_root / name
        if dest.exists() or dest.is_symlink():
            if dest.is_symlink():
                dest.unlink()
            else:
                shutil.rmtree(dest)
        shutil.copytree(cache_path, dest)
        print(f"  -> Copied to {dest}")


if __name__ == "__main__":
    download_all(Path("data/raw"))
