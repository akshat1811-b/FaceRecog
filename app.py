import os
import cv2
import numpy as np
import os
import sys
import glob

# Add pip-installed NVIDIA CUDA 12 DLL directories to PATH (Windows)
site_packages = os.path.join(sys.prefix, "Lib", "site-packages", "nvidia")
for bin_dir in glob.glob(os.path.join(site_packages, "*", "bin")):
    os.add_dll_directory(bin_dir)
    os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")

from insightface.app import FaceAnalysis

# ---------------- SETTINGS ----------------
KNOWN_FACES_DIR = "known_faces"
SIMILARITY_THRESHOLD = 0.40   # Higher = stricter (0.35 - 0.50 is the sweet spot)
MODEL_NAME = "buffalo_l"      # High accuracy model (auto-downloads on first run)
DET_SIZE = (640, 640)         # Detection input size on GPU
WINDOW_NAME = "Live Face Recognition (GPU)"
# ------------------------------------------

print("Loading InsightFace model on GPU...")
app = FaceAnalysis(
    name=MODEL_NAME,
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)
app.prepare(ctx_id=0, det_size=DET_SIZE)

# Load and average embeddings per person from known_faces/
known_names = []
known_embeddings = []

print("Loading known faces...")
for person_name in os.listdir(KNOWN_FACES_DIR):
    person_dir = os.path.join(KNOWN_FACES_DIR, person_name)
    if not os.path.isdir(person_dir):
        continue

    person_embs = []
    for filename in os.listdir(person_dir):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            path = os.path.join(person_dir, filename)
            img = cv2.imread(path)
            if img is None:
                continue

            faces = app.get(img)
            if faces:
                # Pick the largest face in the reference photo
                largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                person_embs.append(largest.normed_embedding)
            else:
                print(f"Warning: No face found in {person_name}/{filename}")

    if person_embs:
        # Mean normalized embedding gives stronger accuracy across multiple photos
        mean_emb = np.mean(person_embs, axis=0)
        mean_emb = mean_emb / np.linalg.norm(mean_emb)
        known_names.append(person_name.replace("_", " ").title())
        known_embeddings.append(mean_emb)
        print(f"  -> {person_name}: {len(person_embs)} photo(s) loaded")

if not known_embeddings:
    raise RuntimeError("No valid faces loaded. Check your 'known_faces/' subfolders.")

known_matrix = np.vstack(known_embeddings)  # shape: (N, 512)

# Start webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

cv2.namedWindow(WINDOW_NAME)
print("Starting webcam... Click the window's X button to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame from webcam.")
        break

    faces = app.get(frame)

    for face in faces:
        x1, y1, x2, y2 = face.bbox.astype(int)
        emb = face.normed_embedding

        # Cosine similarity (higher = better match)
        sims = known_matrix @ emb
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])

        if best_sim >= SIMILARITY_THRESHOLD:
            #name = f"{known_names[best_idx]} ({int(best_sim * 100)}%)"
            name = f"{known_names[best_idx]}"
            color = (0, 200, 0)
        else:
            name = "Unknown"
            color = (0, 0, 220)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.rectangle(frame, (x1, y2 - 32), (x2, y2), color, cv2.FILLED)
        cv2.putText(
            frame,
            name,
            (x1 + 6, y2 - 8),
            cv2.FONT_HERSHEY_DUPLEX,
            0.7,
            (255, 255, 255),
            1,
        )

    cv2.imshow(WINDOW_NAME, frame)
    cv2.waitKey(1)

    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()