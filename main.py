"""
human_monitor_yolo10s.py

Upgraded Human Monitor using YOLOv10-s (yolo10s.pt) + MediaPipe pose + IoU tracker.
- Strong false-positive filters: conf threshold, area filter, aspect ratio, pose validation
- Stationary detection (orange) and click-to-select (red)
- Well-structured and commented for production improvements

Requirements:
  pip install ultralytics opencv-python mediapipe numpy

Place yolo10s.pt in the working directory or set YOLO_MODEL to its path.

Author: ChatGPT (example)
"""

import time
import math
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import List, Tuple, Dict

import cv2
import numpy as np
from ultralytics import YOLO
import mediapipe as mp

# ------------------------
# Configuration / Hyperparams
# ------------------------
VIDEO_SOURCE = 1  # 0 for default camera, or path to video file
#YOLO_MODEL = "yolo10s.pt"   # <-- set to your yolo10s weights path
YOLO_MODEL = r"d:/Artificial Intelligence/human_monitoring_system/yolov10s.pt"
DETECTION_CONF = 0.55       # higher confidence to reduce false positives
IMG_SIZE = 640              # inference image size (tweak for speed/accuracy)
MAX_TRACKER_DISAPPEAR_FRAMES = 30
IOU_ASSIGNMENT_THRESHOLD = 0.3

# How many consecutive frames a track can be missed before deletion
MAX_MISSED_FRAMES = 15  # ~0.5s at 30 FPS, tune to your FPS

# Filters for false positives
MIN_AREA = 2500             # minimum bbox area in pixels to accept
MAX_AREA = 2000000          # maximum bbox area to accept
MIN_ASPECT = 0.35           # min height/width ratio (human-ish)
MAX_ASPECT = 3.5            # max height/width ratio

# Stationary detection
STATIONARY_TIME_SEC = 5.0
STATIONARY_PIXEL_THRESHOLD_RATIO = 0.02

# History windows
HISTORY_LEN = 30
FPS_SMOOTHING = 0.9

# Click selection
SELECTED_TIMEOUT_SEC = 60.0  # None for indefinite

# ------------------------
# Data structures
# ------------------------
@dataclass
class Track:
    id: int
    bbox: Tuple[int, int, int, int]
    centroid_history: deque = field(default_factory=lambda: deque(maxlen=HISTORY_LEN))
    bbox_history: deque = field(default_factory=lambda: deque(maxlen=HISTORY_LEN))
    last_seen_frame: int = 0
    created_time: float = field(default_factory=time.time)
    last_update_time: float = field(default_factory=time.time)
    selected_time: float = None
    pose_landmarks: dict = field(default_factory=dict)
    missed_frames: int = 0  # new: counts consecutive missed frames

    def update(self, bbox: Tuple[int,int,int,int], frame_idx:int, landmarks=None):
        self.bbox = bbox
        cx = int((bbox[0] + bbox[2]) / 2)
        cy = int((bbox[1] + bbox[3]) / 2)
        self.centroid_history.append((cx, cy, time.time()))
        self.bbox_history.append(bbox)
        self.last_seen_frame = frame_idx
        self.last_update_time = time.time()
        self.missed_frames = 0  # reset missed counter on successful update
        if landmarks is not None:
            self.pose_landmarks = landmarks

# ------------------------
# Simple IoU Tracker
# ------------------------
class SimpleTracker:
    def __init__(self):
        self.next_id = 1
        self.tracks: Dict[int, Track] = {}
        self.frame_idx = 0

    def iou(self, boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interW = max(0, xB - xA)
        interH = max(0, yB - yA)
        inter = interW * interH
        boxAArea = max(1, (boxA[2]-boxA[0]) * (boxA[3]-boxA[1]))
        boxBArea = max(1, (boxB[2]-boxB[0]) * (boxB[3]-boxB[1]))
        iou = inter / float(boxAArea + boxBArea - inter)
        return iou

    def step(self, detections: List[Tuple[int,int,int,int]]):
        """
        Assign detections to tracks (greedy IoU), create new tracks,
        and age out tracks that are missed for too many consecutive frames.
        """
        self.frame_idx += 1
        assigned_track_ids = set()
        used_dets = set()
        track_ids = list(self.tracks.keys())

        # If no existing tracks, create new ones directly
        if len(track_ids) == 0:
            for bbox in detections:
                self._create_track(bbox)
            return self.tracks

        # compute IoU matrix
        iou_matrix = np.zeros((len(track_ids), len(detections)), dtype=np.float32)
        for i, tid in enumerate(track_ids):
            for j, det in enumerate(detections):
                iou_matrix[i, j] = self.iou(self.tracks[tid].bbox, det)

        # Greedy assignment
        while True:
            if iou_matrix.size == 0:
                break
            idx = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
            max_iou = iou_matrix[idx]
            if max_iou < IOU_ASSIGNMENT_THRESHOLD:
                break
            t_idx, d_idx = idx
            tid = track_ids[t_idx]
            det_bbox = detections[d_idx]
            # update the matched track
            self.tracks[tid].update(det_bbox, self.frame_idx)
            assigned_track_ids.add(tid)
            used_dets.add(d_idx)
            # zero out assigned row & column
            iou_matrix[t_idx, :] = -1
            iou_matrix[:, d_idx] = -1

        # create new tracks for unassigned detections
        for j, bbox in enumerate(detections):
            if j not in used_dets:
                self._create_track(bbox)

        # increment missed_frames for tracks that were not assigned this frame
        to_delete = []
        for tid, track in list(self.tracks.items()):
            if tid not in assigned_track_ids:
                track.missed_frames += 1
            else:
                track.missed_frames = 0  # already reset in update(), but keep safe

            # Remove tracks missed too many consecutive frames
            if track.missed_frames > MAX_MISSED_FRAMES:
                to_delete.append(tid)

            # Fallback old-style removal by frame difference (kept for safety)
            if self.frame_idx - track.last_seen_frame > MAX_TRACKER_DISAPPEAR_FRAMES:
                if tid not in to_delete:
                    to_delete.append(tid)

        for tid in to_delete:
            # delete stale track
            del self.tracks[tid]

        return self.tracks

    def _create_track(self, bbox):
        tid = self.next_id
        self.next_id += 1
        t = Track(id=tid, bbox=bbox)
        t.update(bbox, self.frame_idx)
        self.tracks[tid] = t
        return t

# ------------------------
# Pose Estimator (MediaPipe)
# ------------------------
mp_pose = mp.solutions.pose

class PoseEstimator:
    def __init__(self):
        self.pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def estimate(self, image_rgb):
        # expects RGB crop
        results = self.pose.process(image_rgb)
        if results.pose_landmarks:
            h, w = image_rgb.shape[:2]
            lm = {}
            for idx, l in enumerate(results.pose_landmarks.landmark):
                lm[idx] = (int(l.x * w), int(l.y * h), l.z)
            return lm
        return None

# ------------------------
# Posture classification & movement
# ------------------------
def classify_posture(landmarks: dict, bbox: Tuple[int,int,int,int]) -> str:
    if not landmarks:
        x1,y1,x2,y2 = bbox
        h = y2 - y1
        w = x2 - x1
        ratio = h / max(1, w)
        if ratio > 1.2:
            return "standing"
        elif ratio > 0.6:
            return "sitting"
        else:
            return "lying"
    def get(idx): return landmarks.get(idx, None)
    L_sh = get(11); R_sh = get(12); L_hip = get(23); R_hip = get(24); L_knee = get(25); R_knee = get(26)
    if L_sh is None or R_sh is None or L_hip is None or R_hip is None:
        x1,y1,x2,y2 = bbox
        h = y2 - y1; w = x2 - x1; ratio = h / max(1, w)
        if ratio > 1.2: return "standing"
        elif ratio > 0.6: return "sitting"
        else: return "lying"
    sh_mid = ((L_sh[0]+R_sh[0]) / 2.0, (L_sh[1]+R_sh[1]) / 2.0)
    hip_mid = ((L_hip[0]+R_hip[0]) / 2.0, (L_hip[1]+R_hip[1]) / 2.0)
    dx = hip_mid[0] - sh_mid[0]; dy = hip_mid[1] - sh_mid[1]
    angle = abs(math.degrees(math.atan2(dx, dy)))
    x1,y1,x2,y2 = bbox
    h = y2 - y1; w = x2 - x1
    ratio = h / max(1, w)
    knee_dist = None
    if L_knee and R_knee:
        knee_y = (L_knee[1] + R_knee[1]) / 2.0
        hip_y = hip_mid[1]
        knee_dist = knee_y - hip_y
    if ratio < 0.6 or angle > 40: return "lying"
    if knee_dist is not None and knee_dist < (h * 0.15): return "sitting"
    return "standing"

def compute_movement_metric(track: Track) -> float:
    hist = list(track.centroid_history)
    if len(hist) < 2: return 9999.0
    total_dist = 0.0; total_time = 0.0
    for i in range(1, len(hist)):
        x0,y0,t0 = hist[i-1]; x1,y1,t1 = hist[i]
        dist = math.hypot(x1-x0, y1-y0)
        dt = max(1e-3, t1 - t0)
        total_dist += dist; total_time += dt
    if total_time == 0: return 0.0
    return total_dist / total_time

def is_stationary(track: Track, stationary_time_sec=STATIONARY_TIME_SEC, threshold_ratio=STATIONARY_PIXEL_THRESHOLD_RATIO) -> bool:
    if not track.centroid_history: return False
    t_first = track.centroid_history[0][2]; t_last = track.centroid_history[-1][2]
    duration = t_last - t_first
    if duration < stationary_time_sec: return False
    avg_speed = compute_movement_metric(track)
    if not track.bbox_history: return False
    heights = [(b[3]-b[1]) for b in track.bbox_history]
    mean_h = float(np.mean(heights)) if heights else 1.0
    threshold_px = mean_h * threshold_ratio
    return avg_speed < threshold_px

# ------------------------
# Visualization helpers
# ------------------------
def draw_label(img, text, xy, color=(0,255,0), scale=0.6, thickness=2, bg=(0,0,0)):
    x,y = xy
    (w,h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.rectangle(img, (x, y - int(1.2*h)), (x + w + 6, y + 4), bg, -1)
    cv2.putText(img, text, (x+2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

# ------------------------
# Human Monitor Application
# ------------------------
class HumanMonitorApp:
    def __init__(self, source=VIDEO_SOURCE):
        self.cap = cv2.VideoCapture(source)
        assert self.cap.isOpened(), f"Cannot open video source {source}"
        # load YOLOv10 model (ultralytics accepts custom weights)
        print(f"Loading YOLO model from {YOLO_MODEL} ...")
        self.yolo = YOLO(YOLO_MODEL)
        print("Model loaded.")
        self.pose_est = PoseEstimator()
        self.tracker = SimpleTracker()
        self.selected_ids = dict()  # tid -> timestamp
        self.frame_idx = 0
        self.fps = 0.0
        self.last_frame_time = time.time()
        cv2.namedWindow("Human Monitor")
        # cv2.namedWindow("Human Monitor", cv2.WINDOW_NORMAL)
        # cv2.resizeWindow("Human Monitor", 1500, 900)
        cv2.setMouseCallback("Human Monitor", self._on_mouse)
        self.lock = threading.Lock()

    def _on_mouse(self, event, x, y, flags, param):
        """
        Left-click: select (add to selected_ids).
        Right-click: if inside a selected bbox -> unselect.
        Thread-safe (uses self.lock).
        """
        with self.lock:
            if event == cv2.EVENT_LBUTTONDOWN:
                for tid, track in self.tracker.tracks.items():
                    x1,y1,x2,y2 = track.bbox
                    if x1 <= x <= x2 and y1 <= y <= y2:
                        self.selected_ids[tid] = time.time()
                        break
            elif event == cv2.EVENT_RBUTTONDOWN:
                # If user right-clicks inside a selected person's box, unselect them
                # We iterate over selected ids to prioritize currently selected persons
                for tid in list(self.selected_ids.keys()):
                    track = self.tracker.tracks.get(tid, None)
                    if track is None:
                        # stale selected id, remove
                        del self.selected_ids[tid]
                        continue
                    x1,y1,x2,y2 = track.bbox
                    if x1 <= x <= x2 and y1 <= y <= y2:
                        # unselect
                        del self.selected_ids[tid]
                        break

    def _detect_people(self, frame_bgr):
        """
        Run YOLO inference and return filtered boxes for class 'person'.
        Steps:
          - run model
          - filter by class == person (COCO class 0)
          - filter by confidence
          - apply area & aspect ratio filters
        """
        # YOLO expects BGR or RGB depending on implementation; ultralytics accepts numpy BGR directly
        results = self.yolo.predict(frame_bgr, imgsz=IMG_SIZE, conf=DETECTION_CONF, verbose=False)
        boxes = []
        if len(results) == 0:
            return boxes
        r = results[0]
        if not hasattr(r, "boxes") or r.boxes is None:
            return boxes
        for b in r.boxes:
            cls = int(b.cls.cpu().numpy())
            conf = float(b.conf.cpu().numpy())
            if cls != 0:
                continue
            xyxy = b.xyxy.cpu().numpy().astype(int)[0]
            x1,y1,x2,y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
            # clamp
            x1,y1 = max(0,x1), max(0,y1)
            # area filter
            area = (x2 - x1) * (y2 - y1)
            if area < MIN_AREA or area > MAX_AREA:
                continue
            # aspect ratio filter
            h = max(1, y2 - y1); w = max(1, x2 - x1)
            aspect = h / float(w)
            if aspect < MIN_ASPECT or aspect > MAX_ASPECT:
                continue
            boxes.append((x1,y1,x2,y2))
        return boxes

    def _estimate_pose_for_bbox(self, frame_bgr, bbox):
        x1,y1,x2,y2 = bbox
        h, w = frame_bgr.shape[:2]
        cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if cx2 <= cx1 or cy2 <= cy1:
            return None
        crop = frame_bgr[cy1:cy2, cx1:cx2]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        landmarks = self.pose_est.estimate(rgb)
        if not landmarks:
            return None
        transformed = {}
        for idx, (lx, ly, lz) in landmarks.items():
            transformed[idx] = (lx + cx1, ly + cy1, lz)
        return transformed

    def run(self):
        print("Starting Human Monitor (YOLOv10-s). Press 'q' to quit.")
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("End of stream / read error.")
                break
            self.frame_idx += 1
            frame_disp = frame.copy()

            # Detection
            boxes = self._detect_people(frame)

            # Pose validation: strongly reduce false-positives by requiring pose landmarks
            validated_boxes = []
            for bbox in boxes:
                landmarks = self._estimate_pose_for_bbox(frame, bbox)
                if landmarks is None:
                    # no human landmarks -> reject detection
                    continue
                # keep bbox and also attach landmarks to a temporary mapping
                validated_boxes.append((bbox, landmarks))

            # For tracker we only need bboxes; but we'll apply landmarks to tracks later
            bboxes_only = [b for b, _ in validated_boxes]

            # Tracking: assign detections
            with self.lock:
                tracks = self.tracker.step(bboxes_only)

            # Update tracks with pose landmarks from validated detection mapping
            # (match by IoU between track.bbox and validated bbox)
            for bbox, landmarks in validated_boxes:
                # find best matching track (highest IoU)
                best_tid = None; best_iou = 0.0
                for tid, track in tracks.items():
                    iou_val = self.tracker.iou(track.bbox, bbox)
                    if iou_val > best_iou:
                        best_iou = iou_val; best_tid = tid
                if best_tid is not None and best_iou >= IOU_ASSIGNMENT_THRESHOLD:
                    tracks[best_tid].pose_landmarks = landmarks

            # remove stale selected ids that no longer exist in tracks
            with self.lock:
                stale = [tid for tid in self.selected_ids.keys() if tid not in tracks]
                for tid in stale:
                    del self.selected_ids[tid]

            # Per-track processing and drawing
            for tid, track in list(tracks.items()):
                # posture
                posture = classify_posture(track.pose_landmarks, track.bbox)

                # stationary check
                stationary = is_stationary(track)

                # selection check
                selected = False
                sel_time = self.selected_ids.get(tid, None)
                if sel_time is not None:
                    if SELECTED_TIMEOUT_SEC is not None and (time.time() - sel_time) > SELECTED_TIMEOUT_SEC:
                        # selection expired
                        with self.lock:
                            if tid in self.selected_ids:
                                del self.selected_ids[tid]
                    else:
                        selected = True

                # choose color and label
                if selected:
                    color = (0, 0, 255)  # red
                    label = f"ID {tid} SELECTED {posture}"
                else:
                    if stationary:
                        color = (0, 165, 255)  # orange
                        label = f"ID {tid} STATIONARY {posture}"
                    else:
                        color = (0, 255, 0)  # green
                        label = f"ID {tid} {posture}"

                # draw bbox and label
                x1,y1,x2,y2 = track.bbox
                cv2.rectangle(frame_disp, (x1,y1), (x2,y2), color, 2)
                draw_label(frame_disp, label, (x1, max(20, y1+15)), color=(255,255,255), bg=color)

                # draw pose keypoints if present
                if track.pose_landmarks:
                    for idx, (px,py,pz) in track.pose_landmarks.items():
                        cv2.circle(frame_disp, (int(px), int(py)), 3, color, -1)

                # draw id
                cv2.putText(frame_disp, f"{tid}", (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # overlays: FPS and instructions
            now = time.time()
            dt = now - self.last_frame_time
            if dt > 0:
                inst_fps = 1.0 / dt
                self.fps = FPS_SMOOTHING * self.fps + (1.0 - FPS_SMOOTHING) * inst_fps
            self.last_frame_time = now
            draw_label(frame_disp, f"FPS: {self.fps:.1f}", (10, 20), color=(255,255,255), bg=(0,0,0))
            draw_label(frame_disp, "Left-click to select (red). Right-click on selected to unselect. 'q' to exit.", (10,50), color=(255,255,255), bg=(0,0,0))

            #frame_disp = cv2.resize(frame_disp, (1280, 720))
            cv2.imshow("Human Monitor", frame_disp)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()

# ------------------------
# entry point
# ------------------------
if __name__ == "__main__":
    app = HumanMonitorApp(source=VIDEO_SOURCE)
    app.run()
