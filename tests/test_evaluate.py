"""Regression checks for the evaluator; no video or model dependencies."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.evaluate import evaluate, iou, match_faces

BOX = [0, 0, 10, 10]
OTHER = [20, 20, 30, 30]


def gt(frame, emotion):
    return {"frame_id": frame, "bbox": BOX, "emotion": emotion}


def pred(emotion, box=BOX):
    return {"bbox": box, "emotion": emotion}


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.labels = Path(self.tmp.name) / "labels"
        self.preds = Path(self.tmp.name) / "preds"
        self.labels.mkdir()
        self.preds.mkdir()

    def write(self, faces, frames=None):
        (self.labels / "clip.json").write_text(json.dumps({"video": "clip.mp4", "fps": 30, "faces": faces}), encoding="utf-8")
        if frames is not None:
            (self.preds / "clip.json").write_text(json.dumps({"frames": frames}), encoding="utf-8")

    def test_metrics_and_off_grid(self):
        self.write([gt(0, "neutral"), gt(15, "angry"), gt(30, "sad"), gt(31, "fear")], [
            {"timestamp_ms": 0, "faces": [pred("neutral"), pred("happy", OTHER)]},
            {"timestamp_ms": 500, "faces": [pred("disgust")]},
            {"timestamp_ms": 1000, "faces": []},
        ])
        r = evaluate(self.preds, self.labels)
        self.assertEqual(r["n_gt_total"], 4)
        self.assertEqual(r["n_gt_on_sampled_frames"], 3)
        self.assertEqual(r["n_gt_not_on_sampled_frames"], 1)
        self.assertEqual(r["n_evaluated_faces"], 2)
        self.assertEqual(r["n_missed_detection_on_sampled_frames"], 1)
        self.assertEqual(r["false_positives"], 1)
        self.assertEqual(r["accuracy_matched"], .5)
        self.assertEqual(r["macro_f1_matched"], .3333)
        self.assertEqual(r["macro_f1_all7_matched"], .1429)
        self.assertEqual(r["detection_recall"], .6667)
        self.assertEqual(r["end_to_end_accuracy_sampled_gt"], .3333)
        self.assertEqual(r["end_to_end_accuracy_all_gt"], .25)
        self.assertEqual(r["support_gt_by_class"]["fear"], 1)
        self.assertEqual(r["support_matched_by_class"]["fear"], 0)
        c = r["confusion_labels"]
        self.assertEqual(r["confusion_matrix_matched"][c.index("angry")][c.index("disgust")], 1)

    def test_missing_predictions_fails(self):
        self.write([gt(0, "neutral")])
        with self.assertRaises(FileNotFoundError):
            evaluate(self.preds, self.labels)

    def test_duplicate_frames_fails(self):
        self.write([gt(0, "neutral")], [{"timestamp_ms": 0, "faces": []}] * 2)
        with self.assertRaises(ValueError):
            evaluate(self.preds, self.labels)

    def test_empty_labels_fails(self):
        with self.assertRaises(ValueError):
            evaluate(self.preds, self.labels)

    def test_empty_prediction_frames_fails(self):
        self.write([gt(0, "neutral")], [])
        with self.assertRaises(ValueError):
            evaluate(self.preds, self.labels)

    def test_matching_is_one_to_one(self):
        self.assertEqual(iou(BOX, BOX), 1.0)
        self.assertEqual(iou(BOX, OTHER), 0.0)
        pairs, missed, extra = match_faces([pred("neutral"), pred("sad")], [gt(0, "neutral")])
        self.assertEqual(len(pairs), 1)
        self.assertEqual(missed, [])
        self.assertEqual(len(extra), 1)


if __name__ == "__main__":
    unittest.main()
