import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report

IMG_SIZE = (128, 128)
MAX_PER_CLASS = 1000   
CAT_DIR = "Cat"       
DOG_DIR = "Dog" 
      
def color_histogram(image, bins=(8, 8, 8)):
    """Compute a color histogram in RGB space."""
    hist = cv2.calcHist([image], [0, 1, 2], None, bins,
                        [0, 256, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()

def extract_features(image):
    """Extract HOG + SIFT + SURF features from an image."""
    image = cv2.resize(image, IMG_SIZE)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        transform_sqrt=True,
        feature_vector=True
    )
    color_features = color_histogram(image)
 
    sift = cv2.SIFT_create()
    kp, desc = sift.detectAndCompute(gray, None)
    sift_features = np.zeros(128) if desc is None else desc.mean(axis=0)

    try:
        surf = cv2.xfeatures2d.SURF_create(hessianThreshold=400)
        kp, desc = surf.detectAndCompute(gray, None)
        surf_features = np.zeros(64) if desc is None else desc.mean(axis=0)
    except AttributeError:
        surf_features = np.zeros(64)

    return np.hstack([hog_features, color_features, sift_features, surf_features])

def load_images(folder, label, max_samples):
    feats, labels, count = [], [], 0
    for filename in os.listdir(folder):
        if count >= max_samples:
            break
        path = os.path.join(folder, filename)
        img = cv2.imread(path)
        if img is None:
            continue
        try:
            feat = extract_features(img)
            feats.append(feat)
            labels.append(label)
            count += 1
        except Exception:
            continue
    return feats, labels

print("Loading images...")
X, y = [], []
cat_feats, cat_labels = load_images(CAT_DIR, 0, MAX_PER_CLASS)
dog_feats, dog_labels = load_images(DOG_DIR, 1, MAX_PER_CLASS)

X.extend(cat_feats + dog_feats)
y.extend(cat_labels + dog_labels)

X = np.array(X)
y = np.array(y)

print(f"Loaded {len(X)} samples with {X.shape[1]} features.")

# ----------------------------
# TRAIN / TEST SPLIT
# ----------------------------
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# ----------------------------
# TRAIN CLASSIFIER
# ----------------------------
print("Training SVM...")
clf = SVC(C=1000, break_ties=False, cache_size=200, class_weight=None, coef0=0.0,
    decision_function_shape='ovr', degree=3, gamma=0.0001, kernel='rbf',
    max_iter=-1, probability=True, random_state=None, shrinking=True,
    tol=0.00001, verbose=False)

clf.fit(X_train, y_train)

# ----------------------------
# EVALUATE
# ----------------------------
print("Validation accuracy:", clf.score(X_val, y_val))
print("Test accuracy:", clf.score(X_test, y_test))

y_pred = clf.predict(X_test)
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))