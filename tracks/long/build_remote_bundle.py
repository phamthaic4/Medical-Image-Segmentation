"""Package the current working files and fixed split for an approved remote GPU runtime.

Includes uncommitted source; excludes Git metadata, credentials, runs and weights.
Use --with-data to include local Kvasir image/mask pairs for offline setup.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def make_notebook():
    cells = []

    def md(source):
        cells.append(dict(cell_type="markdown", metadata={}, source=source.splitlines(True)))

    def code(source):
        cells.append(dict(cell_type="code", metadata={}, execution_count=None,
                          outputs=[], source=source.splitlines(True)))

    md("""# E4 SegFormer scratch — remote GPU

Chạy code hiện tại của nhánh Long trên Colab/Kaggle, không cần thay chính sách Windows.
**Chưa có kết quả train trong notebook này.** Chọn GPU trước khi chạy.

- Colab: mở notebook, bật GPU; cell đầu sẽ cho chọn `long_remote_bundle.zip`.
- Kaggle: thêm bundle vào một dataset riêng, gắn dataset vào notebook; đặt `BUNDLE` đúng đường dẫn file ZIP, bật GPU và Internet để cài dependencies.
- Bundle chứa code chưa commit, split gốc và dữ liệu Kvasir (nếu build với `--with-data`); không chứa checkpoint E3 hay thông tin đăng nhập.
- Colab: có thể đặt `USE_GOOGLE_DRIVE=True` để ghi checkpoint trực tiếp vào Drive.
- Kaggle: kết quả nằm trong `/kaggle/working`; lưu notebook version có output trước khi kết thúc phiên. Không mặc định coi ổ làm việc là lưu trữ bền vững.
- Trainer chưa resume giữa run: run hoàn tất có thể dùng lại, run bị ngắt cần xử lý riêng. Giữ best/last checkpoint; không tự xóa hoặc ghi đè.
""")
    code('''from pathlib import Path
import os, sys, zipfile, hashlib, json

BUNDLE = ""  # Kaggle: ví dụ /kaggle/input/my-medseg/long_remote_bundle.zip
USE_GOOGLE_DRIVE = False  # Chỉ dùng trên Colab nếu muốn lưu checkpoint bền vững
if not BUNDLE:
    from google.colab import files
    uploaded = files.upload()
    candidates = [name for name in uploaded if name.endswith(".zip")]
    if len(candidates) != 1:
        raise ValueError("Chọn đúng một bundle ZIP")
    BUNDLE = candidates[0]

WORK = Path("/kaggle/working" if Path("/kaggle/working").exists() else "/content")
PROJECT = WORK / "Medical-Image-Segmentation"
if PROJECT.exists():
    raise FileExistsError(f"Không ghi đè code cũ: {PROJECT}")
with zipfile.ZipFile(BUNDLE) as archive:
    for name in archive.namelist():
        target = (WORK / name).resolve()
        if not target.is_relative_to(WORK.resolve()):
            raise ValueError(f"Unsafe archive path: {name}")
    archive.extractall(WORK)
os.chdir(PROJECT)
manifest = json.loads((PROJECT / "bundle_manifest.json").read_text())
for name, expected in manifest["sha256"].items():
    actual = hashlib.sha256((PROJECT / name).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch: {name}")
print(f"Verified {len(manifest['sha256'])} files in {PROJECT}")
if USE_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    destination = Path("/content/drive/MyDrive/medical_segmentation_long/runs")
    destination.mkdir(parents=True, exist_ok=True)
    (PROJECT / "runs").symlink_to(destination, target_is_directory=True)
''')
    md("## Cài thư viện và kiểm tra GPU\nGiữ PyTorch/CUDA do runtime cung cấp; ghi lại môi trường thực tế để tái lập.")
    code('''import subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "transformers==5.14.1",
                "albumentations==2.0.8", "numpy", "pandas", "pillow",
                "opencv-python-headless", "matplotlib", "pyyaml"], check=True)
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Chưa có GPU: bật GPU runtime trước khi train")
print(torch.__version__, torch.cuda.get_device_name())
environment = PROJECT / "runs/long/remote_environment.txt"
environment.parent.mkdir(parents=True, exist_ok=True)
with environment.open("w") as stream:
    subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=stream, check=True)
    stream.write(f"\\nGPU: {torch.cuda.get_device_name()}\\nTorch CUDA: {torch.version.cuda}\\n")
''')
    md("## Xác minh dữ liệu và test\nDùng nguyên split gốc; không chia lại, không đánh giá test set.")
    code('''import pandas as pd
split = pd.read_csv("data/splits/splits.csv")
assert split["split"].value_counts().to_dict() == {"train": 800, "val": 100, "test": 100}
assert split["id"].nunique() == 1000
for image_id in split["id"]:
    for folder in ("images", "masks"):
        assert Path(f"data/raw/Kvasir-SEG/{folder}/{image_id}.jpg").is_file(), image_id
for directory, pattern in [("tests", "test_metrics.py"), ("tests", "test_evaluate.py"),
                            ("tests", "test_visualize.py"), ("tracks/long/tests", "test_training.py")]:
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", directory,
                    "-p", pattern, "-v"], check=True)
subprocess.run([sys.executable, "tracks/long/train.py", "--config",
                "tracks/long/configs/e4_segformer_scratch.yaml", "--check"], check=True)
''')
    md("## Chạy E4\nTìm LR 0.001/0.0003/0.0001, seed 0, 40 epoch. Chọn bằng best val Dice, sau đó chạy seed 0/1/2 ở 100 epoch. Có early stopping patience 15. Eval validation và vẽ hình sau từng run chính. Cell có thể chạy nhiều giờ; không chạy hai bản pipeline cùng lúc.")
    code('''subprocess.run([sys.executable, "tracks/long/run_e4.py"], check=True)
''')
    md("## Xem trạng thái và hình\nCó thể chạy cell này sau khi cell train kết thúc hoặc bị ngắt. Chưa có kết quả test cuối.")
    code('''from IPython.display import display, Image
state = Path("runs/long/e4_pipeline.json")
if state.exists():
    print(state.read_text())
for figure in sorted(Path("runs/long/evaluations").glob("E4*/figures/*.png")):
    print(figure)
    display(Image(filename=str(figure)))
''')
    md("## Evaluate E3 tùy chọn\nUpload checkpoint `best.pth` E3 riêng vào runtime, rồi đặt đường dẫn bên dưới. Checkpoint không nằm trong bundle. Chạy trên validation trước; chỉ đổi sang test sau khi đã khóa giao thức cuối.")
    code('''E3_CHECKPOINT = ""  # Đường dẫn checkpoint E3 đã upload; bỏ trống để bỏ qua
if E3_CHECKPOINT:
    subprocess.run([sys.executable, "src/evaluate.py", "--checkpoint", E3_CHECKPOINT,
                    "--output", "runs/long/evaluations/E3_remote_val", "--save-predictions"], check=True)
    subprocess.run([sys.executable, "scripts/visualize.py", "--evaluation",
                    "runs/long/evaluations/E3_remote_val", "--output",
                    "runs/long/evaluations/E3_remote_val/figures"], check=True)
''')
    md("## Đóng gói kết quả để tải về\nZIP chứa checkpoint và log, có thể lớn. Trên Colab dùng Drive thì checkpoint đã được lưu tại đó. Tải ZIP ở file browser của runtime.")
    code('''import shutil
archive_path = WORK / "long_remote_results"
shutil.make_archive(str(archive_path), "zip", root_dir=PROJECT / "runs", base_dir="long")
print(f"Result archive: {archive_path}.zip")
''')
    return dict(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                nbformat=4, nbformat_minor=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-data", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/long/long_remote_bundle.zip")
    args = parser.parse_args()
    notebook_path = ROOT / "tracks/long/notebooks/E4_remote.ipynb"
    notebook_path.parent.mkdir(parents=True, exist_ok=True)
    notebook = make_notebook()
    for index, cell in enumerate(notebook["cells"]):
        cell["id"] = f"long-remote-{index:02d}"
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"cell-{index}", "exec")
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    paths = [ROOT / name for name in ("README.md", "requirements.txt", "KeHoach_BTL_PhanDoanAnhYTe_Final.md",
                                     "data/splits/splits.csv")]
    for folder in ("src", "scripts", "tests", "tracks"):
        paths += [p for p in (ROOT / folder).rglob("*") if p.is_file()
                  and p.suffix in {".py", ".yaml", ".md", ".txt", ".ipynb"}
                  and "__pycache__" not in p.parts]
    if args.with_data:
        for folder in ("images", "masks"):
            images = sorted((ROOT / "data/raw/Kvasir-SEG" / folder).glob("*.jpg"))
            if len(images) != 1000:
                raise ValueError(f"Expected 1000 {folder}; found {len(images)}")
            paths += images
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"with_data": args.with_data, "sha256": {}}
    with zipfile.ZipFile(args.output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(paths)):
            name = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            manifest["sha256"][name] = hashlib.sha256(data).hexdigest()
            archive.writestr(f"Medical-Image-Segmentation/{name}", data)
        archive.writestr("Medical-Image-Segmentation/bundle_manifest.json", json.dumps(manifest, indent=2))
    print(f"Notebook: {notebook_path}")
    print(f"Bundle: {args.output} ({args.output.stat().st_size / 1024**2:.1f} MiB, {len(paths)} files)")


if __name__ == "__main__":
    main()
