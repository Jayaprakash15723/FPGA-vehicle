import os

DATASET_ROOT = r"Y:\1FYP\Final year project\Squeezedet\dataset"

def create_index_files():
    """
    Create train.txt and val.txt with image paths
    """
    for split in ['train', 'val']:
        img_dir = os.path.join(DATASET_ROOT, 'images', split)
        img_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.png')])
        
        # Create index file
        index_path = os.path.join(DATASET_ROOT, f'{split}.txt')
        with open(index_path, 'w') as f:
            for img_name in img_files:
                # Write relative path
                img_path = f"dataset/images/{split}/{img_name}"
                f.write(f"{img_path}\n")
        
        print(f"✓ Created {split}.txt with {len(img_files)} entries")

if __name__ == "__main__":
    create_index_files()
