#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Strawberry Disease Detection - YOLO Segmentation Training
草莓病害檢測 - YOLO 分割模型訓練
"""

import os
import sys
import json
import random
import subprocess
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from shapely.geometry import Polygon

# ============================================================================
# 配置參數 Configuration
# ============================================================================

# 修改這些路徑以適應您的環境
ROOT_IN = Path('/kaggle/input/strawberry-disease-detection-dataset')  # 輸入數據集路徑
ROOT_OUT = Path('/kaggle/working/strawberry_seg')  # 輸出目錄
WORKING_DIR = Path('/kaggle/working')

# 訓練參數
IMG_SIZE = 640
BATCH_SIZE = 8
EPOCHS = 50
MODEL = 'yolov8n-seg.pt'

# ============================================================================
# 步驟 1: 安裝依賴 (如果需要)
# ============================================================================

def install_dependencies():
    """安裝必要的 Python 套件"""
    print("=" * 80)
    print("步驟 1: 安裝依賴套件")
    print("=" * 80)
    try:
        subprocess.run([
            sys.executable, '-m', 'pip', 'install', '-q',
            'ultralytics', 'labelme', 'tqdm', 'opencv-python-headless', 'shapely'
        ], check=True)
        print("✓ 依賴套件安裝完成")
    except subprocess.CalledProcessError as e:
        print(f"✗ 套件安裝失敗: {e}")
        sys.exit(1)


# ============================================================================
# 步驟 2: 建立目錄結構
# ============================================================================

def setup_directories():
    """建立輸出目錄結構"""
    print("\n" + "=" * 80)
    print("步驟 2: 建立目錄結構")
    print("=" * 80)
    
    # 切換到工作目錄
    os.chdir(WORKING_DIR)
    
    # 建立必要的目錄
    for split in ['train', 'val', 'test']:
        (ROOT_OUT / f'images/{split}').mkdir(parents=True, exist_ok=True)
        (ROOT_OUT / f'masks/{split}').mkdir(parents=True, exist_ok=True)
    
    print(f"✓ 目錄結構建立完成: {ROOT_OUT}")


# ============================================================================
# 步驟 3: 轉換 JSON 標註為遮罩
# ============================================================================

def convert_json_to_masks():
    """將 LabelMe JSON 格式轉換為遮罩圖像"""
    print("\n" + "=" * 80)
    print("步驟 3: 轉換 JSON 標註為遮罩")
    print("=" * 80)
    
    for split in ['train', 'val', 'test']:
        SRC = ROOT_IN / split
        DST_IMG = ROOT_OUT / f'images/{split}'
        DST_MSK = ROOT_OUT / f'masks/{split}'
        
        json_files = list(SRC.glob('*.json'))
        print(f"\n處理 {split} 集: {len(json_files)} 個標註文件")
        
        for jf in tqdm(json_files, desc=f'{split}'):
            img_f = SRC / f'{jf.stem}.jpg'
            if not img_f.exists():
                continue
                
            img = cv2.imread(str(img_f))
            if img is None:
                continue
            h, w = img.shape[:2]
            
            # 建立遮罩
            mask = np.zeros((h, w), dtype=np.uint8)
            data = json.load(open(jf))
            for shp in data['shapes']:
                pts = np.array(shp['points'], dtype=np.int32)
                cv2.fillPoly(mask, [pts], 255)
            
            # 儲存圖像和遮罩
            cv2.imwrite(str(DST_IMG / img_f.name), img)
            cv2.imwrite(str(DST_MSK / f'{jf.stem}.png'), mask)
    
    print("\n✓ train / val / test 轉檔全部完成")


# ============================================================================
# 步驟 4: 視覺化檢查
# ============================================================================

def visualize_samples(num_samples=4):
    """隨機抽樣並視覺化遮罩"""
    print("\n" + "=" * 80)
    print("步驟 4: 視覺化檢查")
    print("=" * 80)
    
    DST_IMG = ROOT_OUT / 'images/train'
    DST_MSK = ROOT_OUT / 'masks/train'
    
    all_images = list(DST_IMG.glob('*.jpg'))
    if not all_images:
        print("✗ 找不到圖像文件")
        return
        
    samples = random.sample(all_images, min(num_samples, len(all_images)))
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    axes = axes.flatten()
    
    for idx, f in enumerate(samples):
        img = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        msk = cv2.imread(str(DST_MSK / (f.stem + '.png')), 0)
        
        axes[idx].imshow(img)
        axes[idx].imshow(msk, alpha=0.4, cmap='Reds')
        axes[idx].set_title(f.name)
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(ROOT_OUT / 'visualization_samples.png', dpi=150, bbox_inches='tight')
    print(f"✓ 視覺化圖像已儲存: {ROOT_OUT / 'visualization_samples.png'}")
    plt.close()


# ============================================================================
# 步驟 5: 重新命名目錄
# ============================================================================

def rename_masks_to_labels():
    """將 masks 目錄重新命名為 labels"""
    print("\n" + "=" * 80)
    print("步驟 5: 重新命名目錄")
    print("=" * 80)
    
    os.chdir(ROOT_OUT)
    
    labels_dir = ROOT_OUT / 'labels'
    masks_dir = ROOT_OUT / 'masks'
    
    if labels_dir.exists():
        import shutil
        shutil.rmtree(labels_dir)
        print("✓ 刪除舊的 labels 目錄")
    
    if masks_dir.exists():
        masks_dir.rename(labels_dir)
        print("✓ masks 目錄已重新命名為 labels")


# ============================================================================
# 步驟 6: 建立 YAML 配置文件
# ============================================================================

def create_yaml_config():
    """建立 YOLO 訓練用的 YAML 配置文件"""
    print("\n" + "=" * 80)
    print("步驟 6: 建立 YAML 配置文件")
    print("=" * 80)
    
    yaml_content = f"""path: {ROOT_OUT}
train: images/train
val: images/val
test: images/test

names:
  0: lesion  # 病斑 (多病害合併為單類)
"""
    
    yaml_path = ROOT_OUT / 'strawberry_seg.yaml'
    yaml_path.write_text(yaml_content)
    print(f"✓ YAML 配置文件已建立: {yaml_path}")


# ============================================================================
# 步驟 7: 驗證數據集
# ============================================================================

def validate_dataset():
    """驗證數據集的完整性"""
    print("\n" + "=" * 80)
    print("步驟 7: 驗證數據集")
    print("=" * 80)
    
    for split in ['train', 'val']:
        img_dir = ROOT_OUT / f'images/{split}'
        lbl_dir = ROOT_OUT / f'labels/{split}'
        
        imgs = len(list(img_dir.glob('*.jpg')))
        lbls = len(list(lbl_dir.glob('*.png')))
        
        print(f"{split:5s} 圖片: {imgs:4d}, 標註: {lbls:4d}")
        
        # 檢查是否有缺失的標註
        img_stems = {p.stem for p in img_dir.iterdir()}
        lbl_stems = {p.stem for p in lbl_dir.iterdir()}
        missing = img_stems - lbl_stems
        
        if missing:
            print(f"  ⚠ 缺少標註的圖片數: {len(missing)}")
            print(f"  範例: {list(missing)[:5]}")
        else:
            print(f"  ✓ 所有圖片都有對應標註")


# ============================================================================
# 步驟 8: 轉換為 YOLO-Seg 格式
# ============================================================================

def convert_to_yolo_seg_format():
    """將標註轉換為 YOLO-Seg txt 格式"""
    print("\n" + "=" * 80)
    print("步驟 8: 轉換為 YOLO-Seg 格式")
    print("=" * 80)
    
    SRC_JSON = ROOT_IN
    
    for split in ['train', 'val', 'test']:
        lbl_dir = ROOT_OUT / f'labels/{split}'
        lbl_dir.mkdir(parents=True, exist_ok=True)
        
        json_files = list((SRC_JSON / split).glob('*.json'))
        print(f"\n處理 {split} 集: {len(json_files)} 個 JSON 文件")
        
        for jf in tqdm(json_files, desc=split):
            img = ROOT_OUT / f'images/{split}/{jf.stem}.jpg'
            if not img.exists():
                continue
            
            H, W = 419, 419  # 草莓資料集固定解析度
            
            data = json.load(open(jf))
            lines = []
            
            for s in data['shapes']:
                pts = np.array(s['points'], dtype=float)
                
                # 使用 Shapely 確保多邊形有效
                try:
                    poly = Polygon(pts).simplify(0, preserve_topology=True)
                    if not poly.is_valid or poly.area < 10:
                        continue
                    
                    seg = np.array(poly.exterior.coords)[:-1]  # 刪掉最後重複點
                    seg[:, 0] /= W  # x 歸一化
                    seg[:, 1] /= H  # y 歸一化
                    
                    # 計算邊界框
                    minx, miny = seg[:, 0].min(), seg[:, 1].min()
                    maxx, maxy = seg[:, 0].max(), seg[:, 1].max()
                    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
                    bw, bh = maxx - minx, maxy - miny
                    
                    # YOLO-Seg 格式: <class> cx cy w h x1 y1 x2 y2 ...
                    line = [0, cx, cy, bw, bh] + seg.flatten().tolist()
                    lines.append(' '.join(f'{v:.6f}' for v in line))
                except Exception as e:
                    continue
            
            if lines:
                (lbl_dir / f'{jf.stem}.txt').write_text('\n'.join(lines))
    
    print("\n✓ 已為每張影像建立對應的 YOLO-Seg .txt 標註")


# ============================================================================
# 步驟 9: 最終驗證
# ============================================================================

def final_validation():
    """最終驗證轉換後的數據集"""
    print("\n" + "=" * 80)
    print("步驟 9: 最終驗證")
    print("=" * 80)
    
    for split in ['train', 'val']:
        img_count = len(list((ROOT_OUT / f'images/{split}').glob('*.jpg')))
        txt_count = len(list((ROOT_OUT / f'labels/{split}').glob('*.txt')))
        print(f"{split:5s} 圖片: {img_count:4d}, 標註: {txt_count:4d}")


# ============================================================================
# 步驟 10: 訓練模型
# ============================================================================

def train_yolo_model():
    """訓練 YOLO 分割模型"""
    print("\n" + "=" * 80)
    print("步驟 10: 訓練 YOLO 分割模型")
    print("=" * 80)
    
    yaml_path = ROOT_OUT / 'strawberry_seg.yaml'
    
    cmd = [
        'yolo', 'task=segment', 'mode=train',
        f'model={MODEL}',
        f'data={yaml_path}',
        f'imgsz={IMG_SIZE}',
        f'batch={BATCH_SIZE}',
        f'epochs={EPOCHS}'
    ]
    
    print(f"執行指令: {' '.join(cmd)}")
    print("-" * 80)
    
    try:
        subprocess.run(cmd, check=True)
        print("\n✓ 訓練完成")
    except subprocess.CalledProcessError as e:
        print(f"\n✗ 訓練失敗: {e}")
        sys.exit(1)


# ============================================================================
# 主程式
# ============================================================================

def main():
    """主程式流程"""
    print("\n")
    print("=" * 80)
    print("草莓病害檢測 - YOLO 分割模型訓練流程")
    print("Strawberry Disease Detection - YOLO Segmentation Training Pipeline")
    print("=" * 80)
    
    # 執行所有步驟
    steps = [
        ("安裝依賴", install_dependencies),
        ("建立目錄", setup_directories),
        ("轉換標註為遮罩", convert_json_to_masks),
        ("視覺化檢查", visualize_samples),
        ("重新命名目錄", rename_masks_to_labels),
        ("建立 YAML 配置", create_yaml_config),
        ("驗證數據集", validate_dataset),
        ("轉換為 YOLO-Seg 格式", convert_to_yolo_seg_format),
        ("最終驗證", final_validation),
        ("訓練模型", train_yolo_model),
    ]
    
    for step_name, step_func in steps:
        try:
            step_func()
        except Exception as e:
            print(f"\n✗ 錯誤發生在步驟「{step_name}」: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
    
    print("\n" + "=" * 80)
    print("✓ 所有步驟完成！")
    print("=" * 80)
    print(f"\n訓練結果儲存在: {ROOT_OUT / 'runs/segment/train'}")


if __name__ == '__main__':
    main()

