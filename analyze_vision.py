import cv2
import numpy as np
import os

def analyze_image(path):
    if not os.path.exists(path):
        print(f"File {path} not found")
        return

    img = cv2.imread(path)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    print(f"\n--- Analyzing {path} ---")
    print(f"Resolution: {img.shape[1]}x{img.shape[0]}")

    # Define some likely color ranges (HSV)
    colors = {
        "Green (SC Port?)": ([40, 50, 50], [80, 255, 255]),
        "Blue (SFP Tab?)": ([100, 100, 50], [130, 255, 255]),
        "Black (Hole/Card)": ([0, 0, 0], [180, 255, 30]),
    }

    for name, (low, high) in colors.items():
        mask = cv2.inRange(hsv, np.array(low), np.array(high))
        pixels = cv2.countNonZero(mask)
        if pixels > 100:
            # Find center of the largest blob
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                M = cv2.moments(largest)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    print(f"Found {name}: {pixels}px at ({cx}, {cy})")

if __name__ == "__main__":
    for f in ["vision_start_nic_card_mount_0.png", "vision_start_nic_card_mount_1.png", "vision_start_sc_port_1.png"]:
        analyze_image(f)
