import os
import shutil
from pathlib import Path
import random

# Configuration
KITTI_ROOT = r"Y:\1FYP\Final year project\Squeezedet\training"
DATASET_ROOT = r"Y:\1FYP\Final year project\Squeezedet\dataset"
TRAIN_RATIO = 0.8  # 80% train, 20% validation
RANDOM_SEED = 42

def prepare_kitti_dataset():
    """
    Split KITTI dataset into train/val and organize folder structure
    """
    print("=" * 60)
    print("KITTI Dataset Preparation for SqueezeDet")
    print("=" * 60)
    
    # Get all image files
    image_dir = os.path.join(KITTI_ROOT, "image_2")
    label_dir = os.path.join(KITTI_ROOT, "label_2")
    
    all_images = sorted([f for f in os.listdir(image_dir) if f.endswith('.png')])
    print(f"\n✓ Found {len(all_images)} images in KITTI dataset")
    
    # Shuffle and split
    random.seed(RANDOM_SEED)
    random.shuffle(all_images)
    
    split_idx = int(len(all_images) * TRAIN_RATIO)
    train_images = all_images[:split_idx]
    val_images = all_images[split_idx:]
    
    print(f"✓ Train images: {len(train_images)}")
    print(f"✓ Validation images: {len(val_images)}")
    
    # Copy files
    print("\n" + "=" * 60)
    print("Copying files... (this may take 2-3 minutes)")
    print("=" * 60)
    
    for split_name, image_list in [('train', train_images), ('val', val_images)]:
        print(f"\n[{split_name.upper()}] Copying {len(image_list)} files...")
        
        for idx, img_name in enumerate(image_list):
            # Copy image
            src_img = os.path.join(image_dir, img_name)
            dst_img = os.path.join(DATASET_ROOT, 'images', split_name, img_name)
            shutil.copy2(src_img, dst_img)
            
            # Copy corresponding label
            label_name = img_name.replace('.png', '.txt')
            src_label = os.path.join(label_dir, label_name)
            dst_label = os.path.join(DATASET_ROOT, 'labels', split_name, label_name)
            shutil.copy2(src_label, dst_label)
            
            # Progress indicator
            if (idx + 1) % 500 == 0:
                print(f"  Progress: {idx + 1}/{len(image_list)} files copied")
        
        print(f"  ✓ Completed {split_name} set!")
    
    print("\n" + "=" * 60)
    print("SUCCESS! Dataset organized successfully")
    print("=" * 60)
    
    # Verify
    verify_dataset()

def verify_dataset():
    """
    Verify dataset structure and print statistics
    """
    print("\n📊 Dataset Statistics:")
    print("-" * 60)
    
    for split in ['train', 'val']:
        img_dir = os.path.join(DATASET_ROOT, 'images', split)
        label_dir = os.path.join(DATASET_ROOT, 'labels', split)
        
        num_images = len([f for f in os.listdir(img_dir) if f.endswith('.png')])
        num_labels = len([f for f in os.listdir(label_dir) if f.endswith('.txt')])
        
        print(f"{split.upper():>5} - Images: {num_images:>5} | Labels: {num_labels:>5}")
        
        # Check class distribution
        class_counts = {}
        for label_file in os.listdir(label_dir):
            label_path = os.path.join(label_dir, label_file)
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        class_name = parts[0]
                        class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        print(f"       Class distribution:")
        for cls, count in sorted(class_counts.items(), key=lambda x: -x[1]):
            print(f"         - {cls:<15}: {count:>6}")
        print()

if __name__ == "__main__":
    prepare_kitti_dataset()
