
**Project Title**: Finetuning & Benchmark for PP-DocLayout

- **Description**: Repo berisi dua notebook utama untuk benchmarking deteksi layout dokumen dan proses finetuning model PP-DocLayout (PaddleOCR / PaddleX).

**Files**:
- [src/benchmark_layout_det.ipynb](src/benchmark_layout_det.ipynb): Deteksi layout, visualisasi hasil, dan konversi hasil deteksi ke format COCO.
- [src/finetuning.ipynb](src/finetuning.ipynb): Persiapan environment (PaddleX/PaddleDetection), validasi dataset, dan perintah training untuk finetuning model.
- [src/dataset_splits.ipynb](src/dataset_splits.ipynb): Validasi dataset COCO dan pembuatan split (train / test) untuk finetuning.

**Requirements**:
- Python 3.8+ (sesuaikan dengan versi PaddlePaddle yang dipakai)
- CUDA toolkit jika memakai GPU
- Dependensi utama: `paddlepaddle` / `paddlepaddle-gpu`, `paddleocr`, `PaddleX`, OpenCV, Pillow, albumentations

Instalasi singkat (contoh, sesuaikan lingkungan):
```bash
# CPU
pip install paddlepaddle==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
# atau GPU (sesuaikan cu versi)
pip install paddlepaddle-gpu==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
pip install paddleocr paddlex opencv-python Pillow albumentations
```

**Usage — Benchmark (layout detection)**
1. Buka [src/benchmark_layout_det.ipynb](src/benchmark_layout_det.ipynb).
2. Jalankan cell instalasi dependensi (pip install).
3. Set `folder_path` ke folder gambar Anda, lalu jalankan `LayoutDetection(model_name="PP-DocLayout_plus-L")` dan `predict(...)`.
4. Hasil: visualisasi image di `dataset/images`, JSON per gambar di `dataset/layout_json`, dan file COCO di `dataset/annotations/instances.json`.

Contoh snippet (dari notebook):
```python
from paddleocr import LayoutDetection
model_layout_detection = LayoutDetection(model_name="PP-DocLayout_plus-L")
results = model_layout_detection.predict(folder_path, batch_size=8, layout_nms=True)
for res in results:
		res.save_to_img(save_path="./dataset/images")
		res.save_to_json(save_path="./dataset/layout_json")
```



**Dataset structure (recommended)**
- `images/` — semua gambar input
- `annotations/instances.json` — file COCO annotations (dihasilkan oleh `benchmark_layout_det.ipynb` atau disiapkan manual)

**Annotation correction & splitting workflow**
- Setelah menjalankan `benchmark_layout_det.ipynb`, Anda akan mendapatkan visualisasi dan file JSON per gambar serta file COCO (`dataset/annotations/instances.json`).
- Buka CVAT dan import gambar + file COCO (instances.json) untuk memeriksa dan memperbaiki anotasi (label, bounding box, polygon jika perlu).
- Setelah koreksi, export kembali dari CVAT sebagai COCO (Instances) dan letakkan file hasil export (mis. `instances_fixed.json`) di `dataset/annotations/`.
 - Jalankan [src/dataset_splits.ipynb](src/dataset_splits.ipynb) untuk memvalidasi format COCO yang telah diperbaiki dan membagi dataset menjadi `train` / `test`, sehingga dataset siap untuk finetuning.

Contoh cara menjalankan notebook secara non-interaktif (opsional):
```bash
# Menjalankan notebook dan mengeksekusi semua cell (memerlukan nbconvert)
jupyter nbconvert --to notebook --execute src/dataset_splits.ipynb --output executed_dataset_splits.ipynb
```

Hasil yang diharapkan setelah split:
- Folder atau file COCO untuk `train` dan `test` yang disebutkan oleh `finetuning.ipynb` sebagai `Global.dataset_dir`.
- Pastikan `Train.num_classes` dan label mapping cocok dengan file COCO final.

**Usage — Finetuning**
1. Buka [src/finetuning.ipynb](src/finetuning.ipynb).
2. Ikuti langkah: install `paddlex`, install `PaddleDetection`, mount Google Drive (opsional), dan jalankan pengecekan dataset.
3. Contoh perintah check dataset:
```bash
python main.py -c paddlex/configs/modules/layout_detection/PP-DocLayout_plus-L.yaml \
	-o Global.mode=check_dataset \
	-o Global.dataset_dir="/path/to/dataset"
```
4. Training contoh (gunakan dataset hasil split `train` dan `test`):
```bash
python main.py -c paddlex/configs/modules/layout_detection/PP-DocLayout_plus-L.yaml \
	-o Global.mode=train \
	-o Global.device=gpu:0 \
	-o Global.dataset_dir="/path/to/dataset" \
	-o Train.num_classes=13 \
	-o Train.epochs_iters=100 \
	-o Train.batch_size=4 \
	-o Train.learning_rate=0.0001 \
	-o Global.output="/path/to/output"
```

**Outputs**:
- Checkpoints model (.pdparams) dan folder output di lokasi `Global.output`.
- Logs dan hasil evaluasi (jika diaktifkan oleh konfigurasi training).

**Tips**:
- Sesuaikan `Train.num_classes` sesuai label dataset Anda.
- Jika training di Colab, pilih runtime GPU dan pasang versi `paddlepaddle-gpu` sesuai CUDA.
- Untuk melanjutkan training gunakan parameter `-o Train.resume_path="/path/to/checkpoint.pdparams"`.

**Contact / Notes**:
- Jika butuh bantuan menyesuaikan dataset atau konfigurasi, beri tahu folder dataset dan struktur labelnya.

