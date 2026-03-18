"""
main_video.py
-------------
FaceRecognitionSystem — core engine for the large-dataset attendance system.

Run directly for CLI mode:
    python main_video.py

Controls (CLI):
    Q   — quit and save attendance CSV
    S   — screenshot
    R   — reload known faces (clears cache and re-encodes)
"""

import csv
import datetime
import os
import time

import cv2

from simple_facerec import SimpleFacerec

# ── Configuration ──────────────────────────────────────────────────────────────
IMAGES_DIR            = "images"
UNKNOWN_DIR           = "unknown_faces"
SCREENSHOT_DIR        = "screenshots"
UNKNOWN_SAVE_INTERVAL = 5      # seconds between unknown face saves

COLOR_KNOWN   = (0, 200, 80)   # green (BGR)
COLOR_UNKNOWN = (0, 60, 220)   # red   (BGR)
FONT          = cv2.FONT_HERSHEY_DUPLEX


class FaceRecognitionSystem:
    """
    Self-contained face recognition + attendance engine.

    Designed for large datasets — loads from a subfolder-per-person
    directory and uses an encoding cache for fast startup.

    Used by:
        gui.py      — calls start / stop / process_frame / export / cleanup
        CLI mode    — runs its own loop when executed directly
    """

    def __init__(self):
        os.makedirs(UNKNOWN_DIR,    exist_ok=True)
        os.makedirs(SCREENSHOT_DIR, exist_ok=True)

        self.facerec    = SimpleFacerec(frame_resizing=0.25)
        self.facerec.load_encoding_images(IMAGES_DIR)

        self.cap        = cv2.VideoCapture(0)
        self.attendance : list[dict] = []   # {"name": ..., "time": ...}
        self.seen_names : set[str]   = set()
        self.is_running              = False
        self._last_unknown_save      = 0.0

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def start_recognition(self) -> None:
        self.attendance.clear()
        self.seen_names.clear()
        self.is_running = True

    def stop_recognition(self) -> None:
        self.is_running = False

    def cleanup(self) -> None:
        self.cap.release()
        cv2.destroyAllWindows()

    # ── Frame processing ───────────────────────────────────────────────────────

    def process_frame(self) -> tuple:
        """
        Capture and process one frame.

        Returns:
            (frame, attendance_list) — frame is None if stopped or camera fails.
        """
        if not self.is_running:
            return None, self.attendance

        ret, frame = self.cap.read()
        if not ret:
            return None, self.attendance

        face_locations, face_names, confidences = \
            self.facerec.detect_known_faces(frame)

        for loc, name, conf in zip(face_locations, face_names, confidences):
            self._draw_face(frame, loc, name, conf)
            self._log_attendance(name)

        self._save_unknown_faces(frame, face_locations, face_names)

        return frame, self.attendance

    # ── Drawing ────────────────────────────────────────────────────────────────

    @staticmethod
    def _draw_face(frame, loc, name: str, conf: float) -> None:
        top, right, bottom, left = loc
        color = COLOR_KNOWN if name != "Unknown" else COLOR_UNKNOWN
        label = f"{name}  {int(conf * 100)}%" if name != "Unknown" else "Unknown"

        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.65, 1)
        cv2.rectangle(frame, (left, top - th - 14), (left + tw + 10, top), color, -1)
        cv2.putText(frame, label, (left + 5, top - 6), FONT, 0.65, (255, 255, 255), 1)

    # ── Attendance ─────────────────────────────────────────────────────────────

    def _log_attendance(self, name: str) -> None:
        if name == "Unknown" or name in self.seen_names:
            return
        self.seen_names.add(name)
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.attendance.append({"name": name, "time": ts})
        print(f"  ✅  {name} marked present at {ts}")

    # ── Unknown face saving ────────────────────────────────────────────────────

    def _save_unknown_faces(self, frame, locations, names) -> None:
        now = time.time()
        if now - self._last_unknown_save < UNKNOWN_SAVE_INTERVAL:
            return
        for loc, name in zip(locations, names):
            if name != "Unknown":
                continue
            top, right, bottom, left = loc
            crop = frame[top:bottom, left:right]
            if crop.size == 0:
                continue
            ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(UNKNOWN_DIR, f"unknown_{ts}.jpg")
            cv2.imwrite(path, crop)
        self._last_unknown_save = now

    # ── Export ─────────────────────────────────────────────────────────────────

    def export_attendance(self) -> tuple[bool, str]:
        """
        Export attendance to a timestamped CSV file.

        Bug fixed: original code wrote .xlsx extension but CSV content.
        Now correctly uses .csv.
        """
        if not self.attendance:
            return False, "No attendance records to export."
        try:
            ts    = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
            fname = f"attendance_{ts}.csv"
            with open(fname, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Name", "Time"])
                for r in self.attendance:
                    writer.writerow([r["name"], r["time"]])
            return True, f"Attendance saved to {fname}"
        except Exception as e:
            return False, f"Export failed: {e}"


# ── Shared instance for GUI ────────────────────────────────────────────────────
face_system = FaceRecognitionSystem()
__all__     = ["face_system"]


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    WINDOW = "Face Attendance — Q: quit & save  |  S: screenshot  |  R: reload"

    face_system.start_recognition()

    fps_start = time.time()
    fps_count = 0
    fps_disp  = 0.0

    print(f"\n{'─'*56}")
    print("  Face Recognition Attendance — Large Dataset Mode")
    print(f"  Known: {len(face_system.facerec.known_face_names)} encoding(s) loaded")
    print(f"{'─'*56}")
    print("  Q → quit & save  |  S → screenshot  |  R → reload faces")
    print(f"{'─'*56}\n")

    try:
        while True:
            frame, attendance = face_system.process_frame()
            if frame is None:
                break

            fps_count += 1
            elapsed = time.time() - fps_start
            if elapsed >= 1.0:
                fps_disp  = fps_count / elapsed
                fps_count = 0
                fps_start = time.time()

            h, w = frame.shape[:2]
            cv2.putText(
                frame,
                f"FPS: {fps_disp:.1f}  Present: {len(attendance)}",
                (w - 260, 28), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA,
            )

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("s"):
                ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                path = os.path.join(SCREENSHOT_DIR, f"screenshot_{ts}.jpg")
                cv2.imwrite(path, frame)
                print(f"  📸 Screenshot → {path}")
            elif key == ord("r"):
                print("  🔄 Clearing cache and reloading…")
                if os.path.exists(face_system.facerec.cache_file):
                    os.remove(face_system.facerec.cache_file)
                face_system.facerec.known_face_encodings.clear()
                face_system.facerec.known_face_names.clear()
                face_system.facerec.load_encoding_images(IMAGES_DIR)

    finally:
        face_system.stop_recognition()
        face_system.cleanup()
        ok, msg = face_system.export_attendance()
        print(f"\n  {'📋' if ok else '⚠️ '}  {msg}")
