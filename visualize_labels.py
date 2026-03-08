import cv2
import os
import random
import time

DATASET_ROOT = r"Y:\1FYP\Final year project\Squeezedet\dataset"

def visualize_sample():
    """
    Visualize random training sample with bounding boxes and measure runtime
    """
    # img_dir = os.path.join(DATASET_ROOT, 'images', 'train')
    # label_dir = os.path.join(DATASET_ROOT, 'labels', 'train')
    
    # Pick random image
    img_files = [f for f in os.listdir(img_dir) if f.endswith('.png')]
    img_name = random.choice(img_files)
    
    # Load image
    img_path = os.path.join(img_dir, img_name)
    
    # Start timing here before loading and processing
    start_time = time.time()
    
    img = cv2.imread(img_path)
    
    # Load labels
    label_path = os.path.join(label_dir, img_name.replace('.png', '.txt'))
    
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            class_name = parts[0]
            
            # Extract bounding box (fields 4-7 in KITTI format)
            x1, y1, x2, y2 = map(float, parts[4:8])
            
            # Draw bounding box
            color = {
                'Car': (0, 255, 0),
                'Pedestrian': (255, 0, 0),
                'Cyclist': (0, 0, 255),
                'Van': (255, 255, 0),
                'Truck': (255, 0, 255),
            }.get(class_name, (128, 128, 128))
            
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(img, class_name, (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    end_time = time.time()
    runtime = end_time - start_time
    
    print(f"Visualizing: {img_name}")
    print(f"Image shape: {img.shape}")
    print(f"Runtime for loading and annotation drawing: {runtime:.4f} seconds")
    print("\nAnnotations:")
    
    # Open label file again to print annotations (or store them in a list)
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            class_name = parts[0]
            x1, y1, x2, y2 = map(float, parts[4:8])
            print(f"  - {class_name}: ({x1:.1f}, {y1:.1f}) -> ({x2:.1f}, {y2:.1f})")
    
    # Display image
    cv2.imshow('KITTI Sample - Press any key to close', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    for _ in range(3):  # Show 3 random samples
        visualize_sample()
        print("-" * 60)
