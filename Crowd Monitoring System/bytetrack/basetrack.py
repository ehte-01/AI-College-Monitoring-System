# basetrack.py
import numpy as np
from collections import OrderedDict

class TrackState:
    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3

class BaseTrack:
    _count = 0

    @staticmethod
    def next_id():
        BaseTrack._count += 1
        return BaseTrack._count

    def __init__(self):
        self.track_id = 0
        self.is_activated = False
        self.state = TrackState.New

        self.history = OrderedDict()
        self.features = []
        self.curr_feature = None

        self.score = 0.0
        self.start_frame = 0
        self.frame_id = 0
        self.time_since_update = 0

        self.location = (np.inf, np.inf)

    @property
    def end_frame(self):
        return self.frame_id

    def activate(self, *args, **kwargs):
        raise NotImplementedError

    def predict(self):
        raise NotImplementedError

    def update(self, *args, **kwargs):
        raise NotImplementedError

    def mark_lost(self):
        self.state = TrackState.Lost

    def mark_removed(self):
        self.state = TrackState.Removed
