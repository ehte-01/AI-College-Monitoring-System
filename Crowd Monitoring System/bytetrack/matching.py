# matching.py
import numpy as np
from scipy.spatial.distance import cdist
import scipy
import scipy.sparse as sparse
from scipy.optimize import linear_sum_assignment

try:
    import lap
    _HAS_LAP = True
except Exception:
    lap = None
    _HAS_LAP = False

try:
    from bytetrack.kalman_filter import chi2inv95 as _chi2inv95
except Exception:
    _chi2inv95 = None

def bbox_ious(boxes, query_boxes):
    boxes = np.asarray(boxes, dtype=float)
    query_boxes = np.asarray(query_boxes, dtype=float)

    if boxes.size == 0 or query_boxes.size == 0:
        return np.zeros((boxes.shape[0], query_boxes.shape[0]), dtype=np.float32)

    N = boxes.shape[0]
    K = query_boxes.shape[0]
    ious = np.zeros((N, K), dtype=np.float32)

    for n in range(N):
        box = boxes[n]
        box_area = max(0.0, (box[2] - box[0])) * max(0.0, (box[3] - box[1]))
        for k in range(K):
            qb = query_boxes[k]
            iw = min(box[2], qb[2]) - max(box[0], qb[0])
            if iw <= 0:
                continue
            ih = min(box[3], qb[3]) - max(box[1], qb[1])
            if ih <= 0:
                continue
            inter = iw * ih
            qb_area = max(0.0, (qb[2] - qb[0])) * max(0.0, (qb[3] - qb[1]))
            ua = box_area + qb_area - inter
            if ua <= 0:
                ious[n, k] = 0.0
            else:
                ious[n, k] = inter / ua

    return ious

def _indices_to_matches(cost_matrix, indices, thresh):
    if indices.size == 0:
        return np.empty((0, 2), dtype=int), tuple(range(cost_matrix.shape[0])), tuple(range(cost_matrix.shape[1]))
    matched_cost = cost_matrix[tuple(zip(*indices))]
    matched_mask = (matched_cost <= thresh)
    if matched_mask.sum() == 0:
        return np.empty((0, 2), dtype=int), tuple(range(cost_matrix.shape[0])), tuple(range(cost_matrix.shape[1]))
    matches = indices[matched_mask]
    unmatched_a = tuple(set(range(cost_matrix.shape[0])) - set(matches[:, 0]))
    unmatched_b = tuple(set(range(cost_matrix.shape[1])) - set(matches[:, 1]))
    return matches, unmatched_a, unmatched_b

def linear_assignment(cost_matrix, thresh):
    cost_matrix = np.asarray(cost_matrix)
    if cost_matrix.size == 0:
        return np.empty((0, 2), dtype=int), tuple(range(cost_matrix.shape[0])), tuple(range(cost_matrix.shape[1]))

    if _HAS_LAP and lap is not None:
        try:
            cost, x, y = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=thresh)
            matches = []
            for r, c in enumerate(x):
                if c >= 0 and cost_matrix[r, c] <= thresh:
                    matches.append([r, c])
            if len(matches) > 0:
                matches = np.asarray(matches, dtype=int)
            else:
                matches = np.empty((0, 2), dtype=int)
            unmatched_a = tuple(np.where(x < 0)[0])
            unmatched_b = tuple(np.where(y < 0)[0])
            return matches, unmatched_a, unmatched_b
        except Exception:
            pass

    try:
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        if len(row_ind) == 0:
            return np.empty((0, 2), dtype=int), tuple(range(cost_matrix.shape[0])), tuple(range(cost_matrix.shape[1]))
        matches = np.stack([row_ind, col_ind], axis=1)
        if thresh is not None:
            good_mask = cost_matrix[matches[:, 0], matches[:, 1]] <= thresh
            if good_mask.sum() == 0:
                return np.empty((0, 2), dtype=int), tuple(range(cost_matrix.shape[0])), tuple(range(cost_matrix.shape[1]))
            matches = matches[good_mask]
        unmatched_a = tuple(set(range(cost_matrix.shape[0])) - set(matches[:, 0]))
        unmatched_b = tuple(set(range(cost_matrix.shape[1])) - set(matches[:, 1]))
        return matches, unmatched_a, unmatched_b
    except Exception:
        matches = []
        a_unmatched = list(range(cost_matrix.shape[0]))
        b_unmatched = list(range(cost_matrix.shape[1]))
        while a_unmatched and b_unmatched:
            sub = cost_matrix[np.ix_(a_unmatched, b_unmatched)]
            min_idx = np.unravel_index(np.argmin(sub), sub.shape)
            i = a_unmatched[min_idx[0]]
            j = b_unmatched[min_idx[1]]
            if cost_matrix[i, j] > thresh:
                break
            matches.append([i, j])
            a_unmatched.pop(min_idx[0])
            b_unmatched.pop(min_idx[1])
        if len(matches) > 0:
            matches = np.asarray(matches, dtype=int)
        else:
            matches = np.empty((0, 2), dtype=int)
        return matches, tuple(a_unmatched), tuple(b_unmatched)

def ious(atlbrs, btlbrs):
    atlbrs = np.asarray(atlbrs, dtype=float)
    btlbrs = np.asarray(btlbrs, dtype=float)
    if atlbrs.size == 0 or btlbrs.size == 0:
        return np.zeros((atlbrs.shape[0], btlbrs.shape[0]), dtype=np.float32)
    return bbox_ious(np.ascontiguousarray(atlbrs, dtype=float),
                     np.ascontiguousarray(btlbrs, dtype=float))

def iou_distance(atracks, btracks):
    if (len(atracks) > 0 and isinstance(atracks[0], np.ndarray)) or (len(btracks) > 0 and isinstance(btracks[0], np.ndarray)):
        atlbrs = atracks
        btlbrs = btracks
    else:
        atlbrs = [track.tlbr for track in atracks]
        btlbrs = [track.tlbr for track in btracks]
    _ious = ious(atlbrs, btlbrs)
    cost_matrix = 1.0 - _ious
    return cost_matrix

def v_iou_distance(atracks, btracks):
    if (len(atracks) > 0 and isinstance(atracks[0], np.ndarray)) or (len(btracks) > 0 and isinstance(btracks[0], np.ndarray)):
        atlbrs = atracks
        btlbrs = btracks
    else:
        atlbrs = [track.tlwh_to_tlbr(track.pred_bbox) for track in atracks]
        btlbrs = [track.tlwh_to_tlbr(track.pred_bbox) for track in btracks]
    _ious = ious(atlbrs, btlbrs)
    cost_matrix = 1.0 - _ious
    return cost_matrix

def embedding_distance(tracks, detections, metric='cosine'):
    if len(tracks) == 0 or len(detections) == 0:
        return np.zeros((len(tracks), len(detections)), dtype=float)
    det_features = np.asarray([det.curr_feat for det in detections], dtype=float)
    track_features = np.asarray([track.smooth_feat for track in tracks], dtype=float)
    cost_matrix = np.maximum(0.0, cdist(track_features, det_features, metric))
    return cost_matrix

def gate_cost_matrix(kf, cost_matrix, tracks, detections, only_position=False):
    if cost_matrix.size == 0:
        return cost_matrix
    gating_dim = 2 if only_position else 4
    if _chi2inv95 is not None:
        gating_threshold = _chi2inv95[gating_dim]
    else:
        gating_threshold = {1:3.84, 2:5.99, 3:7.81, 4:9.49}.get(gating_dim, 9.49)
    measurements = np.asarray([det.to_xyah() for det in detections])
    for row, track in enumerate(tracks):
        gating_distance = kf.gating_distance(track.mean, track.covariance, measurements, only_position)
        cost_matrix[row, gating_distance > gating_threshold] = np.inf
    return cost_matrix

def fuse_motion(kf, cost_matrix, tracks, detections, only_position=False, lambda_=0.98):
    if cost_matrix.size == 0:
        return cost_matrix
    gating_dim = 2 if only_position else 4
    if _chi2inv95 is not None:
        gating_threshold = _chi2inv95[gating_dim]
    else:
        gating_threshold = {1:3.84, 2:5.99, 3:7.81, 4:9.49}.get(gating_dim, 9.49)
    measurements = np.asarray([det.to_xyah() for det in detections])
    for row, track in enumerate(tracks):
        gating_distance = kf.gating_distance(track.mean, track.covariance, measurements, only_position, metric='maha')
        cost_matrix[row, gating_distance > gating_threshold] = np.inf
        cost_matrix[row] = lambda_ * cost_matrix[row] + (1.0 - lambda_) * gating_distance
    return cost_matrix

def fuse_iou(cost_matrix, tracks, detections):
    if cost_matrix.size == 0:
        return cost_matrix
    reid_sim = 1.0 - cost_matrix
    iou_dist = iou_distance(tracks, detections)
    iou_sim = 1.0 - iou_dist
    fuse_sim = reid_sim * (1.0 + iou_sim) / 2.0
    det_scores = np.array([det.score for det in detections], dtype=float)
    det_scores = np.expand_dims(det_scores, axis=0).repeat(cost_matrix.shape[0], axis=0)
    fuse_cost = 1.0 - fuse_sim
    return fuse_cost

def fuse_score(cost_matrix, detections):
    if cost_matrix.size == 0:
        return cost_matrix
    iou_sim = 1.0 - cost_matrix
    det_scores = np.array([det.score for det in detections], dtype=float)
    det_scores = np.expand_dims(det_scores, axis=0).repeat(cost_matrix.shape[0], axis=0)
    fuse_sim = iou_sim * det_scores
    fuse_cost = 1.0 - fuse_sim
    return fuse_cost

def matching(dists, thresh, use_score=True):
    matches, u_track, u_detection = linear_assignment(dists, thresh)
    return matches, u_track, u_detection
