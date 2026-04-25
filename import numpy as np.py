import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize
from skimage.filters import meijering
from scipy.spatial.distance import cdist

def preprocess_fingerprint(image_path):
    """Enhance fingerprint image using edge detection and skeletonization."""
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not open or find the image: {image_path}")
    
    # CLAHE for contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    image = clahe.apply(image)
    
    # Apply Meijering filter for ridge enhancement
    enhanced = meijering(image)
    
    # Convert to 8-bit before thresholding
    enhanced = (enhanced * 255).astype(np.uint8)
    
    # Binarization
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Skeletonization
    skeleton = skeletonize(binary // 255) * 255
    
    return np.uint8(skeleton)

def extract_features(image_path):
    """Extract keypoints and descriptors using SIFT."""
    image = preprocess_fingerprint(image_path)
    sift = cv2.SIFT_create()
    keypoints, descriptors = sift.detectAndCompute(image, None)
    if descriptors is None:
        raise ValueError(f"No descriptors found in image: {image_path}")
    return keypoints, descriptors, image

def match_fingerprints(query_desc, dataset_desc):
    """Match fingerprint descriptors using FLANN-based matcher for higher accuracy."""
    if query_desc is None or dataset_desc is None:
        return None
    
    index_params = dict(algorithm=1, trees=10)  # KDTree for better accuracy
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    
    matches = flann.knnMatch(query_desc, dataset_desc, k=2)
    good_matches = [m for m, n in matches if m.distance < 0.7 * n.distance]  # Lowe’s ratio test
    
    return good_matches

def compute_similarity(query_desc, dataset_desc):
    """Compute similarity score using Euclidean distance and match count."""
    if query_desc is None or dataset_desc is None:
        return float('inf')
    
    distances = cdist(query_desc, dataset_desc, metric='euclidean')
    match_score = np.mean(np.min(distances, axis=1))
    
    return match_score

def forensic_analysis(query_image, dataset_folder):
    """Compare a fingerprint with a dataset and find the most accurate match."""
    if not os.path.exists(dataset_folder):
        raise FileNotFoundError(f"Dataset folder not found: {dataset_folder}")
    
    kp1, desc1, img1 = extract_features(query_image)
    
    best_score = float('inf')
    best_match_img = None
    best_kp = None
    best_desc = None
    best_matches = None
    best_filename = None
    
    for file in os.listdir(dataset_folder):
        dataset_path = os.path.join(dataset_folder, file)
        try:
            kp2, desc2, img2 = extract_features(dataset_path)
            matches = match_fingerprints(desc1, desc2)
            score = compute_similarity(desc1, desc2)
            
            if len(matches) > 10 and score < best_score:  # Ensure minimum matches for accuracy
                best_score = score
                best_match_img = img2
                best_kp = kp2
                best_desc = desc2
                best_matches = matches
                best_filename = file
        except Exception as e:
            print(f"Error processing {file}: {e}")
    
    if best_match_img is not None:
        print(f"Most accurate match found: {best_filename} with similarity score: {best_score:.2f}")
        visualize_matches(img1, kp1, best_match_img, best_kp, best_matches)
    else:
        print("No good match found.")

def visualize_matches(img1, kp1, img2, kp2, matches):
    """Display fingerprint matching results with accuracy check."""
    match_img = cv2.drawMatches(img1, kp1, img2, kp2, matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    plt.figure(figsize=(10, 5))
    plt.imshow(match_img, cmap='gray')
    plt.title("Fingerprint Matching with High Accuracy")
    plt.show()

# Example Usage
query_fingerprint = r"C:\Users\sarxx\Downloads\Altered-Easy\593__M_Right_ring_finger_Obl.BMP"
fingerprint_dataset = r"C:\Users\sarxx\Downloads\Altered-Easy"
forensic_analysis(query_fingerprint, fingerprint_dataset)
