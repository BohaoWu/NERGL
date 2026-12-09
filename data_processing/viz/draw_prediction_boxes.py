import os
import cv2
import numpy as np

def load_image(image_path: str) -> np.ndarray:
    """Read an image file"""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"image file not found: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"cannot read the image, the format may be wrong: {image_path}")
    return image

def load_predictions(npz_path: str):
    """Read the boxes and labels predicted by VinVL"""
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"feature file not found: {npz_path}")
    data = np.load(npz_path, allow_pickle=True)
    
    boxes = data.get('boxes')
    if boxes is None:
        raise KeyError("'boxes' is not in the npz file")

    names = data.get('names')
    if names is None:
        names = [f"obj_{i}" for i in range(len(boxes))]
    return boxes, names

def draw_boxes_on_image(image: np.ndarray, boxes: np.ndarray, names: list[str]):
    """Draw the predicted boxes and labels on the image"""
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box)
        label = str(names[i])
        cv2.rectangle(image, (x1, y1), (x2, y2), color=(0, 255, 0), thickness=2)
        cv2.putText(image, label, (x1, max(y1 - 5, 0)),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=0.5, color=(0, 255, 0), thickness=1)
    return image

def save_image(image: np.ndarray, output_path: str) -> None:
    """Save the image to the given path"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, image)
    print(f"[INFO] image saved: {output_path}")

def main():
    image_path = 'images/NDL-107-00-045.jpg'
    npz_path = 'features/NDL-107-00-045.npz'
    output_path = 'outputs/NDL-107-00-045.jpg'

    image = load_image(image_path)
    boxes, names = load_predictions(npz_path)
    image_with_boxes = draw_boxes_on_image(image, boxes, names)
    save_image(image_with_boxes, output_path)

if __name__ == '__main__':
    main()