import numpy as np

from tools.verify_models import accuracy, compare_probs, list_test_images


def test_list_test_images_matches_keras_order(tmp_path):
    for cls in ("pituitary", "glioma", "notumor", "meningioma"):
        d = tmp_path / cls
        d.mkdir()
        for name in ("b.jpg", "a.jpg", "c.png", "notes.txt"):
            (d / name).write_bytes(b"x")
    paths, y = list_test_images(tmp_path, ["glioma", "meningioma", "notumor", "pituitary"])
    assert len(paths) == 12 and list(y) == [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3     # classes alphabetical
    assert [p.name for p in paths[:3]] == ["a.jpg", "b.jpg", "c.png"]                   # files sorted, .txt skipped


def test_compare_probs():
    a = np.array([[0.7, 0.3], [0.2, 0.8]])
    c = compare_probs(a, a + 0.001)
    assert c["same_prediction"] == 1.0 and c["max_abs_diff"] < 0.002
    assert compare_probs(a, a[::-1])["same_prediction"] == 0.0
    assert accuracy(a, np.array([0, 1])) == 1.0
