"""Incremental 1 Hz summaries. Keep an unfinished window across frame and chunk boundaries."""
import numpy as np

from .align import NS
from .chunk_codec import decode_telemetry_block


class Envelope:
    def __init__(self):
        self.origin = None
        self.window = None
        self.count = 0

    def add(self, frame, rate_hz, motion=None):
        values = decode_telemetry_block(frame.payload)
        if self.origin is None:
            self.origin = frame.t_mono_ns
        start = frame.t_mono_ns-self.origin
        # Compute offsets before adding the ns epoch, preserving integer precision.
        indices = (start+np.rint(np.arange(len(values))*(NS/rate_hz)).astype(np.int64))//NS
        cuts = np.flatnonzero(np.diff(indices))+1
        for samples, i in zip(np.split(values, cuts), (0, *cuts)):
            window = self.origin+int(indices[i])*NS
            if self.window is not None and window < self.window:
                # Rolled-back stamps remain in the raw file. Do not overwrite an earlier bucket.
                continue
            if window != self.window:
                self.window = window
                self.count = 0
                self.arc = frame.s_arc_mm if i == 0 else None
                if motion and frame.clock_source in ("arc_anchor", "mono_rel") and frame.s_arc_mm is not None:
                    speed, length, origin = motion
                    # A batch may span multiple seconds. Only interpolate when the
                    # originating segment provided its nominal motion parameters.
                    if frame.clock_source == "arc_anchor" and origin is not None:
                        distance = (window-origin)*speed/NS
                    else:
                        distance = frame.s_arc_mm+(window-frame.t_mono_ns)*speed/NS
                    self.arc = min(length, max(0., distance))
                self.flag = False
                self.minimum = samples[0].copy()
                self.maximum = samples[0].copy()
                self.total = np.zeros(10)
            self.count += len(samples)
            self.flag |= bool(np.any(samples[:, 0] >= 10.))
            self.minimum = np.minimum(self.minimum, samples.min(axis=0))
            self.maximum = np.maximum(self.maximum, samples.max(axis=0))
            self.total += samples.sum(axis=0)
            yield self.window, self.arc, int(self.flag), tuple(zip(
                self.minimum.tolist(), self.maximum.tolist(), (self.total/self.count).tolist()))


def thumbnail(frame, cfg, shape):
    """Small, JSON-friendly summaries, never display-colour data on disk."""
    from .chunk_codec import decode_rgb8_zlib, decode_thermal_u16_zlib
    if not shape:
        return {"t_mono_ns": frame.t_mono_ns, "bytes": len(frame.payload)}
    if cfg.kind == "video":
        image = decode_rgb8_zlib(frame.payload, shape)
        step = max(1, (max(shape)+159)//160)
        small = image[::step, ::step]
        return dict(shape=small.shape, rgb8_hex=small.tobytes().hex())
    temp = decode_thermal_u16_zlib(frame.payload, shape, *cfg.scale_offset)
    return dict(min_c=float(temp.min()), max_c=float(temp.max()), mean_c=float(temp.mean()))
