import cv2
import numpy as np


class FaceDetector:
    def __init__(self):
        # Load OpenCV's built-in face detector
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        print("✅ Face Detector initialized")

    def detect_face(self, frame):
        """
        Takes a webcam frame and returns the cropped face region
        Returns: cropped face image or None if no face found
        """
        # Convert to grayscale for detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces in the frame
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(100, 100),  # minimum face size in pixels
        )

        # If no face found
        if len(faces) == 0:
            return None, None

        # Take the largest face found
        largest_face = max(faces, key=lambda f: f[2] * f[3])
        x, y, w, h = largest_face

        # Add padding around the face
        padding = 20
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(frame.shape[1] - x, w + 2 * padding)
        h = min(frame.shape[0] - y, h + 2 * padding)

        # Crop the face from the frame
        cropped_face = frame[y : y + h, x : x + w]

        # Return cropped face and its coordinates
        return cropped_face, (x, y, w, h)

    def detect_faces(self, frame, min_size=48, padding_ratio=0.15):
        """
        Multi-face detection for classroom capture.
        Returns a list of (cropped_face, (x, y, w, h), face_width_px),
        left to right. face_width_px is the detector's own face width,
        before padding, and is used to judge whether a face is big enough
        to verify.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=6,
            minSize=(min_size, min_size),
        )

        results = []
        H, W = frame.shape[:2]
        for (x, y, w, h) in sorted(faces, key=lambda f: f[0]):
            pad = int(padding_ratio * w)
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
            crop = frame[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            results.append((crop, (int(x0), int(y0), int(x1 - x0), int(y1 - y0)), int(w)))
        return results

    def draw_box(self, frame, coordinates, label="Face", color=(0, 255, 0)):
        """
        Draws a rectangle around detected face on the frame
        """
        if coordinates is None:
            return frame

        x, y, w, h = coordinates
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        return frame

    def is_valid_frame(self, frame):
        """
        Checks if the frame is valid and not empty
        """
        if frame is None:
            return False
        if frame.size == 0:
            return False
        return True
