"""Downstream transfer (Table 2): train a linear classifier on modality-2 embeddings,
apply it to modality-1 embeddings carried across by the bridge, with no extra training.

Reports three accuracies so the transfer number can be read in context:
* ``tr_within``  - classifier on modality-2 test items (ceiling for this classifier)
* ``tr_cross``   - the same classifier on bridged modality-1 test items (the result)
* ``tr_chance``  - majority-class rate on the test labels
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def transfer_accuracy(bridge, x_test, y_train, y_test, lab_test, lab_train) -> dict:
    """The classifier standardises its inputs (scaler fitted on the y-side training set
    only). Without it, the fixed L2 penalty interacts with each bridge's output scale:
    CCA's whitened space then looks far better than a rotation even *within* modality,
    which is an artifact of the classifier, not of the representation."""
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    clf.fit(bridge.embed_y(y_train), lab_train)
    _, counts = np.unique(lab_test, return_counts=True)
    return {
        "tr_within": float(clf.score(bridge.embed_y(y_test), lab_test)),
        "tr_cross": float(clf.score(bridge.embed_x(x_test), lab_test)),
        "tr_chance": float(counts.max() / counts.sum()),
    }
