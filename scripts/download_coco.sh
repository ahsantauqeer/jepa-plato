#!/usr/bin/env bash
# COCO val2017 images (~780 MB) + caption annotations (~250 MB zip). Free.
set -euo pipefail
DEST=${1:-data/raw/coco}
mkdir -p "$DEST"
cd "$DEST"
[ -d val2017 ] || { curl -L -O http://images.cocodataset.org/zips/val2017.zip && unzip -q val2017.zip && rm val2017.zip; }
[ -f annotations/captions_val2017.json ] || {
  curl -L -O http://images.cocodataset.org/annotations/annotations_trainval2017.zip
  unzip -q annotations_trainval2017.zip annotations/captions_val2017.json && rm annotations_trainval2017.zip
}
echo "COCO ready in $DEST"
