"""
simple_facerec.py
-----------------
Face recognition engine optimised for large datasets.

Key features vs the basic version:
  - Subfolder-per-person structure — supports unlimited people
  - Up to MAX_IMAGES_PER_PERSON reference images per person for better accuracy
  - Pickle cache — encodings saved after first run, loaded instantly on restart
  - Cache validates path + file count — auto-rebuilds when dataset changes
  - Stricter matching (0.45) + ambiguity check — fewer false positives
  - Returns confidence scores alongside names
"""

import os
import pickle
import time
import logging
from collections import defaultdict

import cv2
import numpy as np
import face_recognition

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS  = (".png", ".jpg", ".jpeg", ".webp")
MAX_IMAGES_PER_PERSON = 5      # Encode up to 5 photos per person
MATCH_THRESHOLD       = 0.45   # Stricter than default 0.5 — fewer false positives
AMBIGUITY_THRESHOLD   = 0.50   # If multiple faces score below this → "Unknown"


class SimpleFacerec:
    """
    Face recognition engine built for large datasets.

    Directory structure expected under images_path:
        images/
          PersonA/
            photo1.jpg
            photo2.jpg
          PersonB/
            photo1.jpg

    The folder name becomes the displayed name.
    Up to MAX_IMAGES_PER_PERSON images are encoded per person.
    Encodings are cached to disk after the first run.
    """

    def __init__(
        self,
        frame_resizing: float = 0.25,
        cache_file: str = "face_encodings_cache.pkl",
    ):
        self.known_face_encodings: list     = []
        self.known_face_names: list[str]    = []
        self.frame_resizing                  = frame_resizing
        self.cache_file                      = cache_file

    # ── Cache helpers ──────────────────────────────────────────────────────────

    def _count_images(self, directory: str) -> int:
        """Recursively count supported image files in *directory*."""
        count = 0
        for _, _, files in os.walk(directory):
            count += sum(1 for f in files if f.lower().endswith(SUPPORTED_EXTENSIONS))
        return count

    def _load_cache(self, images_path: str, file_count: int) -> bool:
        """
        Attempt to load encodings from the cache file.

        The cache is considered valid only if the images_path AND the total
        file count both match. This means adding or removing photos from
        any person's folder automatically triggers a re-encode.

        Returns True if the cache was loaded successfully.
        """
        if not os.path.exists(self.cache_file):
            return False
        try:
            with open(self.cache_file, "rb") as f:
                data = pickle.load(f)

            same_path  = data.get("images_path")   == images_path
            same_count = data.get("dataset_size")  == file_count

            if same_path and same_count:
                self.known_face_encodings = data["encodings"]
                self.known_face_names     = data["names"]
                logger.info(
                    "Cache hit — loaded %d encoding(s) instantly.",
                    len(self.known_face_names),
                )
                return True

            logger.info(
                "Cache miss — dataset changed "
                "(cached: %s files, current: %d files). Re-encoding…",
                data.get("dataset_size"), file_count,
            )
        except Exception as e:
            logger.warning("Could not read cache (%s) — re-encoding.", e)
        return False

    def _save_cache(self, images_path: str, file_count: int) -> None:
        """Write current encodings to the cache file."""
        try:
            payload = {
                "images_path":  images_path,
                "dataset_size": file_count,
                "encodings":    self.known_face_encodings,
                "names":        self.known_face_names,
            }
            with open(self.cache_file, "wb") as f:
                pickle.dump(payload, f)
            logger.info(
                "Encodings cached to '%s' (%d face(s)).",
                self.cache_file, len(self.known_face_names),
            )
        except Exception as e:
            logger.warning("Could not save cache: %s", e)

    # ── Loading ────────────────────────────────────────────────────────────────

    def load_encoding_images(self, images_path: str) -> None:
        """
        Load face encodings from *images_path*.

        On first run: scans all subfolders, encodes up to
        MAX_IMAGES_PER_PERSON images per person, and saves a cache.

        On subsequent runs: loads the cache instantly unless the dataset
        has changed (different path or file count).

        Args:
            images_path: Root folder containing one subfolder per person.

        Raises:
            FileNotFoundError: If *images_path* does not exist.
        """
        if not os.path.isdir(images_path):
            raise FileNotFoundError(f"Image directory not found: '{images_path}'")

        file_count = self._count_images(images_path)

        if self._load_cache(images_path, file_count):
            return

        # ── Encode from scratch ────────────────────────────────────────────────
        logger.info("Scanning '%s' for face images…", images_path)
        start = time.time()

        person_images: dict[str, list[str]] = defaultdict(list)

        for root, _, files in os.walk(images_path):
            person_name = os.path.basename(root)
            if os.path.abspath(root) == os.path.abspath(images_path):
                continue   # skip root folder itself
            for f in sorted(files):
                if f.lower().endswith(SUPPORTED_EXTENSIONS):
                    person_images[person_name].append(os.path.join(root, f))

        logger.info("Found %d person(s) across %d image(s).",
                    len(person_images), file_count)

        encoded = skipped = 0
        total   = sum(min(len(p), MAX_IMAGES_PER_PERSON) for p in person_images.values())

        for person_name, paths in person_images.items():
            selected = paths[:MAX_IMAGES_PER_PERSON]
            for img_path in selected:
                try:
                    img = cv2.imread(img_path)
                    if img is None:
                        logger.warning("Cannot read '%s' — skipping.", img_path)
                        skipped += 1
                        continue

                    rgb           = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    face_encodings = face_recognition.face_encodings(rgb)

                    if not face_encodings:
                        logger.warning("No face in '%s' — skipping.", img_path)
                        skipped += 1
                        continue

                    self.known_face_encodings.append(face_encodings[0])
                    self.known_face_names.append(person_name)
                    encoded += 1

                    # Progress bar
                    pct = (encoded / total) * 100
                    bar = "█" * int(pct // 5) + "░" * (20 - int(pct // 5))
                    print(f"  [{bar}] {pct:5.1f}%  {encoded}/{total}", end="\r")

                except Exception as e:
                    logger.warning("Error on '%s': %s", img_path, e)
                    skipped += 1

        elapsed = round(time.time() - start, 2)
        print()  # newline after progress bar
        logger.info(
            "Done — %d encoded from %d person(s), %d skipped, %.2fs.",
            encoded, len(person_images), skipped, elapsed,
        )

        self._save_cache(images_path, file_count)

    # ── Detection ──────────────────────────────────────────────────────────────

    def detect_known_faces(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray, list[str], list[float]]:
        """
        Detect and identify all faces in *frame*.

        Matching rules:
          - Best match distance must be < MATCH_THRESHOLD (0.45).
          - If more than one known face scores < AMBIGUITY_THRESHOLD (0.50),
            the result is "Unknown" to avoid misidentification in large datasets.

        Args:
            frame: BGR image from cv2.VideoCapture.

        Returns:
            face_locations : (N, 4) int array — (top, right, bottom, left).
            face_names     : N strings ("Unknown" for unrecognised faces).
            confidences    : N floats — similarity score 0.0–1.0.
        """
        if not self.known_face_encodings:
            logger.warning("No known faces loaded. Call load_encoding_images() first.")
            return np.array([]), [], []

        small     = cv2.resize(frame, (0, 0), fx=self.frame_resizing, fy=self.frame_resizing)
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        locations  = face_recognition.face_locations(rgb_small)
        encodings  = face_recognition.face_encodings(rgb_small, locations)

        face_names:  list[str]   = []
        confidences: list[float] = []

        for enc in encodings:
            distances  = face_recognition.face_distance(self.known_face_encodings, enc)
            best_idx   = int(np.argmin(distances))
            best_dist  = float(distances[best_idx])
            confidence = round(1.0 - best_dist, 2)

            # Ambiguity check — important for large datasets with many similar faces
            close_matches = int(np.sum(distances < AMBIGUITY_THRESHOLD))

            if best_dist < MATCH_THRESHOLD and close_matches == 1:
                name = self.known_face_names[best_idx]
            else:
                name       = "Unknown"
                confidence = 0.0

            face_names.append(name)
            confidences.append(confidence)

        locs_arr = np.array(locations, dtype=float)
        if locs_arr.size:
            locs_arr /= self.frame_resizing

        return locs_arr.astype(int), face_names, confidences
