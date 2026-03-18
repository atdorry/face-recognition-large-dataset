# 🎭 Face Recognition Attendance System — Large Dataset Edition

A real-time face recognition attendance system built for large datasets. Supports hundreds of people with multiple reference photos each, using a smart encoding cache for near-instant startup after the first run.

A key feature of this system is **automatic unknown face detection** — any person not in the known database is instantly flagged as "Unknown", and their face is automatically cropped and saved to the `unknown_faces/` folder with a timestamp. This makes the system equally useful for **security and monitoring** as it is for attendance tracking.

---

## ✨ Features

- ✅ **Scales to large datasets** — subfolder-per-person structure, unlimited people
- ✅ **Smart encoding cache** — encodes once, loads instantly on every run after
- ✅ **Auto cache invalidation** — rebuilds automatically when you add/remove photos
- ✅ **Multiple photos per person** — up to 5 reference images for higher accuracy
- ✅ **Stricter matching (0.45)** + ambiguity check — fewer false positives at scale
- ✅ Confidence % shown per face
- ✅ Automatic attendance logging with timestamps
- ✅ Unknown face detection + automatic cropped image saving to `unknown_faces/`
- ✅ Full Tkinter GUI with live camera feed
- ✅ CSV attendance export
- ✅ CLI mode with screenshot and cache-clear reload

---

## 🗄️ How the Cache Works

On **first run**, all images are encoded (this takes time for large datasets) and saved to `face_encodings_cache.pkl`.

On **every subsequent run**, encodings load from cache — startup is near-instant regardless of dataset size.

The cache **automatically rebuilds** when:
- The `images/` path changes
- The total number of image files changes (you added or removed photos)

You never need to manually manage the cache.

---

## 📁 Project Structure

```
face-recognition-large-dataset/
│
├── gui.py                      # Tkinter GUI — main entry point
├── main_video.py               # FaceRecognitionSystem class + CLI mode
├── simple_facerec.py           # Recognition engine with cache
├── face_recognition_test.py    # Test suite
│
├── images/                     # 📂 One subfolder per person
│   ├── John_Doe/
│   │   ├── photo1.jpg
│   │   └── photo2.jpg
│   └── Jane_Smith/
│       └── photo1.jpg
│
├── unknown_faces/              # Auto-created — cropped unknown faces
├── screenshots/                # Auto-created — saved via S key (CLI)
├── face_encodings_cache.pkl    # Auto-generated — do NOT commit to Git
└── requirements.txt
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/atdorry/face-recognition-large-dataset.git
cd face-recognition-large-dataset
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your reference images

Create one subfolder per person inside `images/`. Add as many photos as you want (up to 5 will be encoded per person).

```
images/
  Messi/
    1.jpg
    2.jpg
  Ronaldo/
    1.jpg
```

### 4. Run the GUI

```bash
python gui.py
```

On first launch, encodings are computed and cached. Subsequent launches load from cache instantly.

---

## 🖥️ GUI Overview

| Element | Description |
|---------|-------------|
| Camera Feed | Live webcam with coloured bounding boxes + confidence % |
| Attendance List | `HH:MM:SS  Name` per recognised person |
| ▶ Start | Opens camera and begins recognition |
| ■ Stop | Stops recognition |
| 📋 Export CSV | Saves attendance to a timestamped `.csv` |
| 🗑 Clear List | Resets the current session |

---

## ⌨️ CLI Controls

| Key | Action |
|-----|--------|
| `Q` | Quit and save attendance CSV |
| `S` | Save screenshot |
| `R` | Clear cache and reload faces |

---

## 🔬 Running Tests

```bash
python face_recognition_test.py               # static images + webcam
python face_recognition_test.py --skip-webcam # static images only
```

Place test photos in `test_images/` to use the static image test.

---

## ⚙️ Configuration

| Parameter | File | Default | Description |
|-----------|------|---------|-------------|
| `MATCH_THRESHOLD` | `simple_facerec.py` | `0.45` | Match strictness — lower = fewer false positives |
| `AMBIGUITY_THRESHOLD` | `simple_facerec.py` | `0.50` | Multiple close matches → "Unknown" |
| `MAX_IMAGES_PER_PERSON` | `simple_facerec.py` | `5` | Max reference images encoded per person |
| `frame_resizing` | `SimpleFacerec.__init__` | `0.25` | Downscale factor for detection speed |
| `UNKNOWN_SAVE_INTERVAL` | `main_video.py` | `5` | Seconds between unknown face saves |

---

## 🧠 How It Works

1. **Loading** — scans `images/` subfolders, encodes up to 5 photos per person, saves a cache.
2. **Detection** — each frame is downscaled (0.25×) for speed, then faces located via HOG + SVM.
3. **Matching** — each face compared to all cached embeddings. Stricter threshold (0.45) + ambiguity check prevent false positives in large datasets.
4. **Logging** — first recognition per session is timestamped and logged.
5. **Unknown saving** — unrecognised faces cropped and saved to `unknown_faces/` with cooldown.

---

## 🔒 .gitignore Recommendations

Add these to `.gitignore` to avoid committing private data:
```
images/
unknown_faces/
face_encodings_cache.pkl
attendance_*.csv
screenshots/
```

---

## 📦 Requirements

```
face_recognition
opencv-python
numpy
Pillow
```

---

## 📄 License

MIT License

---

## 👤 Author

**Abdelrahman Tamer Dorry**
AI Engineering Student — Galala University
[LinkedIn](https://www.linkedin.com/in/abdelrahman-dorry) · [GitHub](https://github.com/atdorry)
