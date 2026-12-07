"""Đẩy backend FastAPI lên Hugging Face Space (Docker) và checkpoint lên HF Hub (§8.3, §8.5).

Cần đăng nhập trước một lần:  hf auth login   (token quyền write, tạo ở huggingface.co/settings/tokens)

Ví dụ:
    # 1. Tải 3 checkpoint lên model repo <user>/polyp-seg-checkpoints, rồi đẩy Space <user>/polyp-seg-api
    python scripts/deploy_space.py --checkpoints server/checkpoints

    # 2. Chỉ cập nhật mã nguồn Space (checkpoint đã có trên Hub)
    python scripts/deploy_space.py

    # 3. Chỉ gom thư mục build để thử Docker local, không cần đăng nhập
    python scripts/deploy_space.py --stage-only build/space
    docker build -t polyp-space build/space
    docker run --rm -p 7860:7860 -v %cd%/server/checkpoints:/home/user/app/checkpoints polyp-space

Tên file checkpoint phải khớp server/registry.py: unet_best.pth (E1), unet_r34_best.pth (E2),
segformer_best.pth (E3).
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ("unet_best.pth", "unet_r34_best.pth", "segformer_best.pth")

# Những file backend cần lúc chạy: server -> src.infer -> src.models / src.transforms -> tracks.long.models
FILES = [
    ("deploy/space/Dockerfile", "Dockerfile"),
    ("deploy/space/README.md", "README.md"),
    ("deploy/space/.dockerignore", ".dockerignore"),
    ("server/__init__.py", None),
    ("server/app.py", None),
    ("server/registry.py", None),
    ("server/requirements.txt", None),
    ("src/infer.py", None),
    ("src/transforms.py", None),
    ("src/models/__init__.py", None),
    ("src/models/unet.py", None),
    ("src/models/unet_r34.py", None),
    ("src/models/segformer.py", None),
    ("tracks/__init__.py", None),
    ("tracks/long/__init__.py", None),
    ("tracks/long/models/__init__.py", None),
    ("tracks/long/models/segformer.py", None),
]


def stage(out: Path) -> Path:
    if out.exists():
        shutil.rmtree(out)
    for src, dst in FILES:
        target = out / (dst or src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / src, target)
    return out


def space_url(space_id: str) -> str:
    return "https://" + re.sub(r"[^a-z0-9-]", "-", space_id.lower().replace("/", "-")) + ".hf.space"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", default="polyp-seg-api", help="tên Space, hoặc <user>/<tên>")
    ap.add_argument("--model-repo", default="polyp-seg-checkpoints", help="tên model repo chứa checkpoint")
    ap.add_argument("--checkpoints", type=Path, help="thư mục có 3 file .pth cần tải lên model repo")
    ap.add_argument("--stage-only", type=Path, metavar="DIR", help="chỉ gom thư mục build Docker rồi dừng")
    args = ap.parse_args()

    if args.stage_only:
        out = stage(args.stage_only.resolve())
        print(f"Đã gom {len(FILES)} file vào {out}")
        return 0

    from huggingface_hub import HfApi
    from huggingface_hub.errors import LocalTokenNotFoundError

    api = HfApi()
    try:
        user = api.whoami()["name"]
    except LocalTokenNotFoundError:
        print("Chưa đăng nhập Hugging Face. Chạy:  hf auth login   rồi chạy lại.")
        return 1

    space_id = args.space if "/" in args.space else f"{user}/{args.space}"
    model_repo = args.model_repo if "/" in args.model_repo else f"{user}/{args.model_repo}"

    if args.checkpoints:
        found = [n for n in CHECKPOINTS if (args.checkpoints / n).is_file()]
        missing = [n for n in CHECKPOINTS if n not in found]
        if not found:
            print(f"Không thấy checkpoint nào trong {args.checkpoints} (cần {', '.join(CHECKPOINTS)}).")
            return 1
        api.create_repo(model_repo, repo_type="model", exist_ok=True)
        for name in found:
            print(f"Tải {name} lên {model_repo} …")
            api.upload_file(
                path_or_fileobj=str(args.checkpoints / name),
                path_in_repo=name,
                repo_id=model_repo,
                repo_type="model",
                commit_message=f"Upload {name}",
            )
        if missing:
            print(f"CẢNH BÁO: thiếu {', '.join(missing)} — mô hình tương ứng sẽ không có trên Space.")

    api.create_repo(space_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.add_space_variable(space_id, "HF_REPO_ID", model_repo)

    with tempfile.TemporaryDirectory() as tmp:
        folder = stage(Path(tmp) / "space")
        print(f"Đẩy mã nguồn lên Space {space_id} …")
        api.upload_folder(
            folder_path=str(folder),
            repo_id=space_id,
            repo_type="space",
            commit_message="Deploy backend từ repo nhóm",
        )

    url = space_url(space_id)
    print()
    print(f"Space:      https://huggingface.co/spaces/{space_id}  (build Docker mất ~5–10 phút)")
    print(f"API URL:    {url}")
    print(f"Kiểm tra:   {url}/health")
    print(f"Frontend:   scripts\\deploy_web.ps1 -ApiUrl {url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
