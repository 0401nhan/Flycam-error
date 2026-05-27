# Flycam Error YOLO Dataset Tool

Tool cuc bo de gan nhan anh loi theo dinh dang YOLO.

## Cai dat

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Chay giao dien gan nhan

```powershell
.\run_label_tool.bat
```

## Cau truc dataset

```text
dataset/
  data.yaml
  images/
    train/
    test/
  labels/
    train/
    test/
  unknown/
```

Bo anh chua phan loai vao `dataset/unknown/`, mo bang giao dien, ve box loi, chon loai loi, roi bam `Training` hoac `Test`.

## Train YOLO

```powershell
yolo detect train model=yolo11n.pt data=dataset/data.yaml epochs=100 imgsz=640
```
