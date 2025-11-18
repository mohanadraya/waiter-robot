# vision/vision_apriltags.py
import cv2
from pupil_apriltags import Detector

class TagDetector:
    def __init__(self, family: str = "tag36h11", nthreads: int = 2,
                 quad_decimate: float = 1.5, quad_sigma: float = 2.0,
                 refine_edges: bool = True):
        self.det = Detector(
            families=family,
            nthreads=nthreads,
            quad_decimate=quad_decimate,
            quad_sigma=quad_sigma,
            refine_edges=refine_edges
        )

    def detect_ids(self, gray):
        """Return only detected tag IDs."""
        if gray is None:
            return []
        res = self.det.detect(gray, estimate_tag_pose=False)
        return [r.tag_id for r in res]

    def detect_full(self, gray):
        """
        Return full detection results:
        [{'id': int, 'corners': np.ndarray(4,2)}, ...]
        Useful for drawing or further processing.
        """
        out = []
        if gray is None:
            return out
        res = self.det.detect(gray, estimate_tag_pose=False)
        for r in res:
            out.append({"id": r.tag_id, "corners": r.corners})
        return out
