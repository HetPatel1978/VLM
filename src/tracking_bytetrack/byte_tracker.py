"""
ByteTrack implementation for VLM object tracking.
Simplified and optimized for real-time performance.
"""

import numpy as np
from collections import OrderedDict
from typing import List, Dict, Tuple
import cv2


class KalmanFilter:
    """Simple Kalman filter for tracking."""
    
    def __init__(self):
        """Initialize Kalman filter for bbox tracking."""
        # State: [x, y, w, h, vx, vy, vw, vh]
        self.dt = 1
        
        # State transition matrix
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, i+4] = self.dt
        
        # Measurement matrix (we only measure position)
        self.H = np.zeros((4, 8))
        self.H[:4, :4] = np.eye(4)
        
        # Process noise
        self.Q = np.eye(8) * 0.01
        
        # Measurement noise
        self.R = np.eye(4) * 10
        
        # State and covariance
        self.x = np.zeros((8, 1))
        self.P = np.eye(8) * 1000
    
    def predict(self):
        """Predict next state."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:4].flatten()
    
    def update(self, measurement):
        """Update with measurement."""
        measurement = np.array(measurement).reshape((4, 1))
        
        # Innovation
        y = measurement - self.H @ self.x
        
        # Innovation covariance
        S = self.H @ self.P @ self.H.T + self.R
        
        # Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        # Update state
        self.x = self.x + K @ y
        
        # Update covariance
        self.P = (np.eye(8) - K @ self.H) @ self.P
        
        return self.x[:4].flatten()
    
    def get_state(self):
        """Get current state."""
        return self.x[:4].flatten()


class Track:
    """Single object track."""
    
    _count = 0
    
    def __init__(self, bbox, score, label, track_id=None):
        """
        Initialize track.
        
        Args:
            bbox: [x1, y1, x2, y2]
            score: Detection confidence
            label: Object label
            track_id: Optional ID (otherwise auto-assigned)
        """
        self.track_id = track_id if track_id is not None else Track._count
        Track._count += 1
        
        self.bbox = bbox
        self.score = score
        self.label = label
        
        # Kalman filter for smoothing
        self.kalman = KalmanFilter()
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        self.kalman.x[:4] = np.array([[cx], [cy], [w], [h]])
        
        # Track state
        self.state = 'tentative'  # tentative, confirmed, deleted
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        
        # History
        self.history = [bbox]
    
    def predict(self):
        """Predict next position."""
        predicted = self.kalman.predict()
        cx, cy, w, h = predicted
        
        # Convert back to bbox
        self.bbox = [
            int(cx - w/2),
            int(cy - h/2),
            int(cx + w/2),
            int(cy + h/2)
        ]
        
        self.age += 1
        self.time_since_update += 1
    
    def update(self, bbox, score, label):
        """Update with new detection."""
        self.bbox = bbox
        self.score = score
        self.label = label
        
        # Update Kalman filter
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        self.kalman.update([cx, cy, w, h])
        
        self.hits += 1
        self.time_since_update = 0
        
        # Confirm track after 3 hits
        if self.hits >= 3:
            self.state = 'confirmed'
        
        self.history.append(bbox)
        if len(self.history) > 30:
            self.history.pop(0)
    
    def mark_missed(self):
        """Mark as missed detection."""
        self.time_since_update += 1
        
        if self.time_since_update > 30:
            self.state = 'deleted'
    
    def is_confirmed(self):
        """Check if track is confirmed."""
        return self.state == 'confirmed'
    
    def is_deleted(self):
        """Check if track should be deleted."""
        return self.state == 'deleted'


class ByteTracker:
    """
    ByteTrack multi-object tracker.
    
    Key features:
    - Uses both high and low confidence detections
    - Fast IoU-based matching
    - Kalman filtering for smoothing
    - No Re-ID network needed
    """
    
    def __init__(self,
                 track_thresh=0.5,
                 high_thresh=0.6,
                 match_thresh=0.8,
                 max_time_lost=30):
        """
        Initialize ByteTracker.
        
        Args:
            track_thresh: Threshold for starting new tracks
            high_thresh: High confidence threshold
            match_thresh: IoU threshold for matching
            max_time_lost: Max frames before deleting track
        """
        self.track_thresh = track_thresh
        self.high_thresh = high_thresh
        self.match_thresh = match_thresh
        self.max_time_lost = max_time_lost
        
        self.tracked_tracks = []  # Active tracks
        self.lost_tracks = []     # Recently lost tracks
        self.removed_tracks = []  # Deleted tracks
        
        self.frame_id = 0
    
    def update(self, detections: List[Dict]) -> List[Dict]:
        """
        Update tracker with new detections.
        
        Args:
            detections: List of detection dicts with 'bbox', 'confidence', 'label'
        
        Returns:
            Detections with added 'track_id' field
        """
        self.frame_id += 1
        
        # Separate high and low confidence detections
        high_dets = []
        low_dets = []
        
        for det in detections:
            if det['confidence'] >= self.high_thresh:
                high_dets.append(det)
            elif det['confidence'] >= self.track_thresh:
                low_dets.append(det)
        
        # Predict all tracks
        for track in self.tracked_tracks:
            track.predict()
        
        # Match high confidence detections with tracked tracks
        matched, unmatched_tracks, unmatched_dets = self._match(
            self.tracked_tracks, high_dets
        )
        
        # Update matched tracks
        for track_idx, det_idx in matched:
            track = self.tracked_tracks[track_idx]
            det = high_dets[det_idx]
            track.update(det['bbox'], det['confidence'], det['label'])
        
        # Match unmatched tracks with low confidence detections
        if len(low_dets) > 0:
            unmatched_tracks_obj = [self.tracked_tracks[i] for i in unmatched_tracks]
            matched_low, unmatched_tracks_low, _ = self._match(
                unmatched_tracks_obj, low_dets, thresh=0.5
            )
            
            for track_idx, det_idx in matched_low:
                track = unmatched_tracks_obj[track_idx]
                det = low_dets[det_idx]
                track.update(det['bbox'], det['confidence'], det['label'])
                
                # Remove from unmatched
                original_idx = unmatched_tracks[track_idx]
                if original_idx in unmatched_tracks:
                    unmatched_tracks.remove(original_idx)
        
        # Mark unmatched tracks as lost
        for track_idx in unmatched_tracks:
            track = self.tracked_tracks[track_idx]
            track.mark_missed()
            if track.time_since_update <= self.max_time_lost:
                self.lost_tracks.append(track)
        
        # Initialize new tracks with unmatched high confidence detections
        for det_idx in unmatched_dets:
            det = high_dets[det_idx]
            track = Track(det['bbox'], det['confidence'], det['label'])
            self.tracked_tracks.append(track)
        
        # Try to re-match lost tracks
        matched_lost, _, unmatched_dets_for_lost = self._match(
            self.lost_tracks, high_dets, thresh=0.7
        )
        
        for track_idx, det_idx in matched_lost:
            track = self.lost_tracks[track_idx]
            det = high_dets[det_idx]
            track.update(det['bbox'], det['confidence'], det['label'])
            self.tracked_tracks.append(track)
        
        # Clean up
        self.tracked_tracks = [t for t in self.tracked_tracks if not t.is_deleted()]
        self.lost_tracks = [t for t in self.lost_tracks 
                           if t.time_since_update <= self.max_time_lost]
        
        # Add track IDs to detections
        output_detections = []
        for track in self.tracked_tracks:
            if track.is_confirmed():
                det = {
                    'bbox': track.bbox,
                    'confidence': track.score,
                    'label': track.label,
                    'track_id': track.track_id,
                    'class_name': track.label
                }
                output_detections.append(det)
        
        return output_detections
    
    def _match(self, tracks: List[Track], detections: List[Dict], thresh=None) -> Tuple:
        """
        Match tracks to detections using IoU.
        
        Returns:
            (matched_pairs, unmatched_track_indices, unmatched_detection_indices)
        """
        if thresh is None:
            thresh = self.match_thresh
        
        if len(tracks) == 0 or len(detections) == 0:
            return [], list(range(len(tracks))), list(range(len(detections)))
        
        # Compute IoU matrix
        iou_matrix = np.zeros((len(tracks), len(detections)))
        
        for i, track in enumerate(tracks):
            for j, det in enumerate(detections):
                iou_matrix[i, j] = self._iou(track.bbox, det['bbox'])
        
        # Hungarian matching (greedy approximation)
        matched = []
        unmatched_tracks = list(range(len(tracks)))
        unmatched_dets = list(range(len(detections)))
        
        # Greedy matching (simple but fast)
        while True:
            if iou_matrix.size == 0:
                break
            
            # Find best match
            i, j = np.unravel_index(iou_matrix.argmax(), iou_matrix.shape)
            
            if iou_matrix[i, j] < thresh:
                break
            
            matched.append((i, j))
            
            # Remove matched
            if i in unmatched_tracks:
                unmatched_tracks.remove(i)
            if j in unmatched_dets:
                unmatched_dets.remove(j)
            
            # Zero out matched row and column
            iou_matrix[i, :] = 0
            iou_matrix[:, j] = 0
        
        return matched, unmatched_tracks, unmatched_dets
    
    def _iou(self, box1, box2):
        """Compute IoU between two boxes."""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # Intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def get_track_count(self):
        """Get number of active tracks."""
        return len([t for t in self.tracked_tracks if t.is_confirmed()])
    
    def reset(self):
        """Reset tracker."""
        Track._count = 0
        self.tracked_tracks = []
        self.lost_tracks = []
        self.removed_tracks = []
        self.frame_id = 0