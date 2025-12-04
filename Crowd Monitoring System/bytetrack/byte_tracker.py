# bytetrack/byte_tracker.py
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from collections import deque
import copy

# Optional: torch is imported in some versions; keep it if present
try:
    import torch
except Exception:
    torch = None

from . import matching
from .basetrack import BaseTrack, TrackState
from .kalman_filter import KalmanFilter

class STrack(BaseTrack):
    shared_kalman = KalmanFilter()

    def __init__(self, tlwh, score):
        self._tlwh = np.asarray(tlwh, dtype=float)
        self.kalman_filter = None
        self.mean, self.covariance = None, None
        self.is_activated = False

        self.score = float(score)
        self.tracklet_len = 0

    def predict(self):
        if self.mean is None:
            return
        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            mean_state[7] = 0
        self.mean, self.covariance = self.kalman_filter.predict(mean_state, self.covariance)

    @staticmethod
    def multi_predict(stracks):
        if len(stracks) == 0:
            return
        multi_mean = np.asarray([st.mean.copy() for st in stracks])
        multi_covariance = np.asarray([st.covariance for st in stracks])
        for i, st in enumerate(stracks):
            if st.state != TrackState.Tracked:
                multi_mean[i][7] = 0
        multi_mean, multi_covariance = STrack.shared_kalman.multi_predict(multi_mean, multi_covariance)
        for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
            stracks[i].mean = mean
            stracks[i].covariance = cov

    def activate(self, kalman_filter, frame_id):
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()
        self.mean, self.covariance = self.kalman_filter.initiate(self.tlwh_to_xyah(self._tlwh))
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        # mark as activated immediately (makes overlay simpler)
        self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track, frame_id, new_id=False):
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_track.tlwh)
        )
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.track_id = self.next_id()
        self.score = new_track.score

    def update(self, new_track, frame_id):
        self.frame_id = frame_id
        self.tracklet_len += 1
        new_tlwh = new_track.tlwh
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_tlwh))
        self.state = TrackState.Tracked
        self.is_activated = True
        self.score = new_track.score

    @property
    def tlwh(self):
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]
        ret[:2] -= ret[2:] / 2
        return ret

    @property
    def tlbr(self):
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    @staticmethod
    def tlwh_to_xyah(tlwh):
        ret = np.asarray(tlwh).copy().astype(float)
        ret[:2] += ret[2:] / 2
        ret[2] /= ret[3]
        return ret

    def to_xyah(self):
        return self.tlwh_to_xyah(self.tlwh)

    @staticmethod
    def tlbr_to_tlwh(tlbr):
        ret = np.asarray(tlbr).copy()
        ret[2:] -= ret[:2]
        return ret

    @staticmethod
    def tlwh_to_tlbr(tlwh):
        ret = np.asarray(tlwh).copy()
        ret[2:] += ret[:2]
        return ret

    def __repr__(self):
        return 'OT_{}_({}-{})'.format(self.track_id, self.start_frame, getattr(self, "end_frame", "?"))


class BYTETracker(object):
    def __init__(self, args, frame_rate=30):
        self.tracked_stracks = []
        self.lost_stracks = []
        self.removed_stracks = []

        self.frame_id = 0
        self.args = args

        # det_thresh fallback logic
        det_thresh_val = getattr(args, "track_thresh", None)
        if det_thresh_val is None:
            self.det_thresh = 0.5
        else:
            try:
                self.det_thresh = float(det_thresh_val) + 0.1
            except Exception:
                self.det_thresh = float(det_thresh_val)

        self.buffer_size = int(frame_rate / 30.0 * getattr(args, "track_buffer", 30))
        self.max_time_lost = self.buffer_size
        self.kalman_filter = KalmanFilter()

    def update(self, output_results, img_info, img_size):
        self.frame_id += 1
        activated_starcks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []

        # normalize output_results -> dets_np (N x >=5)
        dets_np = None
        if (torch is not None) and hasattr(output_results, "cpu") and isinstance(output_results, torch.Tensor):
            if output_results.numel() == 0:
                dets_np = np.empty((0, 5))
            else:
                dets_np = output_results.cpu().numpy()
        elif isinstance(output_results, np.ndarray):
            if output_results.size == 0:
                dets_np = np.empty((0, 5))
            else:
                dets_np = output_results
        else:
            try:
                arr = np.array(output_results)
                if arr.size == 0:
                    dets_np = np.empty((0, 5))
                else:
                    dets_np = arr
            except Exception:
                dets_np = np.empty((0, 5))

        if dets_np.ndim == 1:
            if dets_np.size == 0:
                dets_np = np.empty((0, 5))
            else:
                dets_np = dets_np.reshape(1, -1)

        if dets_np.shape[1] == 5:
            scores = dets_np[:, 4]
            bboxes = dets_np[:, :4]   # this is expected to be tlbr (x1,y1,x2,y2)
        else:
            try:
                scores = dets_np[:, 4] * dets_np[:, 5]
                bboxes = dets_np[:, :4]
            except Exception:
                scores = dets_np[:, 4]
                bboxes = dets_np[:, :4]

        img_h, img_w = int(img_info[0]), int(img_info[1])
        scale = min(img_size[0] / float(img_h), img_size[1] / float(img_w)) if (img_h > 0 and img_w > 0) else 1.0
        if scale != 1.0:
            bboxes = bboxes / scale

        track_thresh = getattr(self.args, "track_thresh", 0.5)

        remain_inds = scores > track_thresh
        inds_low = scores > 0.1
        inds_high = scores < track_thresh
        inds_second = np.logical_and(inds_low, inds_high)

        dets_second = bboxes[inds_second] if bboxes.size else np.empty((0, 4))
        dets = bboxes[remain_inds] if bboxes.size else np.empty((0, 4))
        scores_keep = scores[remain_inds] if scores.size else np.array([])
        scores_second = scores[inds_second] if scores.size else np.array([])

        if len(dets) > 0:
            detections = [STrack(STrack.tlbr_to_tlwh(tlbr), s) for (tlbr, s) in zip(dets, scores_keep)]
        else:
            detections = []

        unconfirmed = []
        tracked_stracks = []
        for track in self.tracked_stracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)

        strack_pool = joint_stracks(tracked_stracks, self.lost_stracks)
        STrack.multi_predict(strack_pool)

        if len(strack_pool) > 0 and len(detections) > 0:
            dists = matching.iou_distance(strack_pool, detections)
            if not getattr(self.args, "mot20", False):
                dists = matching.fuse_score(dists, detections)
            matches, u_track, u_detection = matching.linear_assignment(dists, thresh=getattr(self.args, "match_thresh", 0.8))
        else:
            matches, u_track, u_detection = [], list(range(len(strack_pool))), list(range(len(detections)))

        for itracked, idet in matches:
            track = strack_pool[itracked]
            det = detections[idet]
            if track.state == TrackState.Tracked:
                track.update(detections[idet], self.frame_id)
                activated_starcks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        if len(dets_second) > 0:
            detections_second = [STrack(STrack.tlbr_to_tlwh(tlbr), s) for (tlbr, s) in zip(dets_second, scores_second)]
        else:
            detections_second = []

        r_tracked_stracks = [strack_pool[i] for i in u_track if i < len(strack_pool) and strack_pool[i].state == TrackState.Tracked]

        if len(r_tracked_stracks) > 0 and len(detections_second) > 0:
            dists = matching.iou_distance(r_tracked_stracks, detections_second)
            matches, u_track2, u_detection_second = matching.linear_assignment(dists, thresh=0.5)
        else:
            matches, u_track2, u_detection_second = [], [], list(range(len(detections_second)))

        for itracked, idet in matches:
            track = r_tracked_stracks[itracked]
            det = detections_second[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_starcks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        for it in u_track2:
            if it < len(r_tracked_stracks):
                track = r_tracked_stracks[it]
                if not track.state == TrackState.Lost:
                    track.mark_lost()
                    lost_stracks.append(track)

        if len(unconfirmed) > 0 and len(detections) > 0:
            dists = matching.iou_distance(unconfirmed, detections)
            if not getattr(self.args, "mot20", False):
                dists = matching.fuse_score(dists, detections)
            matches, u_unconfirmed, u_detection = matching.linear_assignment(dists, thresh=0.7)
        else:
            matches, u_unconfirmed, u_detection = [], list(range(len(unconfirmed))), list(range(len(detections)))

        for itracked, idet in matches:
            if itracked < len(unconfirmed) and idet < len(detections):
                unconfirmed[itracked].update(detections[idet], self.frame_id)
                activated_starcks.append(unconfirmed[itracked])
        for it in u_unconfirmed:
            if it < len(unconfirmed):
                track = unconfirmed[it]
                track.mark_removed()
                removed_stracks.append(track)

        for inew in u_detection:
            if inew < len(detections):
                track = detections[inew]
                if track.score < self.det_thresh:
                    continue
                track.activate(self.kalman_filter, self.frame_id)
                activated_starcks.append(track)

        for track in self.lost_stracks:
            if self.frame_id - getattr(track, "end_frame", self.frame_id) > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = joint_stracks(self.tracked_stracks, activated_starcks)
        self.tracked_stracks = joint_stracks(self.tracked_stracks, refind_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = sub_stracks(self.lost_stracks, self.removed_stracks)
        self.removed_stracks.extend(removed_stracks)
        self.tracked_stracks, self.lost_stracks = remove_duplicate_stracks(self.tracked_stracks, self.lost_stracks)

        output_stracks = [track for track in self.tracked_stracks if track.is_activated]

        return output_stracks


def joint_stracks(tlista, tlistb):
    exists = {}
    res = []
    for t in tlista:
        exists[getattr(t, "track_id", None)] = 1
        res.append(t)
    for t in tlistb:
        tid = getattr(t, "track_id", None)
        if not exists.get(tid, 0):
            exists[tid] = 1
            res.append(t)
    return res


def sub_stracks(tlista, tlistb):
    stracks = {}
    for t in tlista:
        stracks[getattr(t, "track_id", None)] = t
    for t in tlistb:
        tid = getattr(t, "track_id", None)
        if stracks.get(tid, 0):
            del stracks[tid]
    return list(stracks.values())


def remove_duplicate_stracks(stracksa, stracksb, iou_threshold=0.65):
    if len(stracksa) == 0 or len(stracksb) == 0:
        return stracksa, stracksb

    pdist = matching.iou_distance(stracksa, stracksb)
    duplicate_idx = np.where((1 - pdist) > iou_threshold)
    remove_a = set()
    remove_b = set()
    for i, j in zip(*duplicate_idx):
        ta = stracksa[i]
        tb = stracksb[j]
        life_a = ta.frame_id - ta.start_frame
        life_b = tb.frame_id - tb.start_frame
        if life_a >= life_b:
            remove_b.add(j)
        else:
            remove_a.add(i)
    new_a = [t for i, t in enumerate(stracksa) if i not in remove_a]
    new_b = [t for i, t in enumerate(stracksb) if i not in remove_b]
    return new_a, new_b
