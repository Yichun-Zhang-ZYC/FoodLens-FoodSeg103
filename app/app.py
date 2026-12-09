"""Streamlit interface for the FoodLens classification and segmentation models."""
import hashlib
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from zipfile import ZipFile

import streamlit as st
from PIL import Image, ImageOps
from streamlit.logger import get_logger

ROOT = Path(__file__).resolve().parents[1]
# Streamlit Cloud runs this nested entry point with app/ on the import path.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CLASSIFIER_DIR = ROOT / "classification/runs/resnet50_strong_384"
SEGMENTER_WEIGHTS = ROOT / "segmentation/runs/segformer-b1_ce_384/best.pt"
MAX_PIXELS = 12_000_000
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
LOGGER = get_logger("foodlens")


CLASSIFIER_FILE = "1Du_Rt9H4_KnJnQRO5xmQovFEEnReZFgL"
CLASSIFIER_HASH = "6e918d568506f71c91b42f887624ea8783577d1d755d0e4d0258bdd51b21c421"
SEGMENTER_FILE = "17spdAa2wLZGArQPy1Qnx5B9dU32_zmdr"
SEGMENTER_ARCHIVE_HASH = "df39339ce8496969114abc12a910851331614fe1c21f2c4498cd52a609164983"
SEGMENTER_MEMBER = "segmentation/runs/segformer-b1_ce_384/best.pt"
DOWNLOAD_LOCK = Lock()


def ensure_checkpoint(destination, file_id, digest, member=None):
    with DOWNLOAD_LOCK:
        if destination.is_file():
            return
        import gdown

        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as directory:
            source = Path(directory) / "artifact"
            if not gdown.download(id=file_id, output=str(source), quiet=True):
                raise RuntimeError("Google Drive checkpoint download failed")
            with source.open("rb") as contents:
                actual = hashlib.file_digest(contents, "sha256").hexdigest()
            if actual != digest:
                raise RuntimeError("Downloaded artifact did not match its expected SHA-256")
            if member:
                checkpoint = Path(directory) / "checkpoint"
                with ZipFile(source) as archive, archive.open(member) as data, checkpoint.open("wb") as output:
                    shutil.copyfileobj(data, output)
            else:
                checkpoint = source
            os.replace(checkpoint, destination)


@st.cache_resource
def load_models(classifier_dir, segmenter_weights, device):
    from classification.predict import IngredientClassifier
    from segmentation.inference import FoodSegmenter

    if classifier_dir == CLASSIFIER_DIR:
        ensure_checkpoint(classifier_dir / "best.pt", CLASSIFIER_FILE, CLASSIFIER_HASH)
    if segmenter_weights == SEGMENTER_WEIGHTS:
        ensure_checkpoint(
            segmenter_weights, SEGMENTER_FILE, SEGMENTER_ARCHIVE_HASH, SEGMENTER_MEMBER,
        )
    return (
        IngredientClassifier(classifier_dir, device=device),
        FoodSegmenter(checkpoint=segmenter_weights, device=device),
    )


def read_photo(upload):
    if upload.size > MAX_UPLOAD_BYTES:
        raise ValueError("Choose a file under 10 MB.")
    with Image.open(upload) as source:
        if source.format not in {"JPEG", "PNG"}:
            raise ValueError("Choose a JPEG or PNG photo.")
        if source.width * source.height > MAX_PIXELS:
            raise ValueError("Choose a photo with 12 megapixels or fewer.")
        return ImageOps.exif_transpose(source).convert("RGB")


def show_classification(rows, threshold):
    st.subheader("Ingredient recognition")
    st.caption(f"ResNet50 · Classification threshold {threshold:.0%}")
    if rows and not rows[0]["above_threshold"]:
        st.info("No ingredient reached the threshold. The closest candidates are shown below.")
    if rows:
        st.dataframe([
            {"Ingredient": row["ingredient"], "Confidence": f'{row["confidence"]:.1%}'}
            for row in rows
        ], hide_index=True, width="stretch")


def show_segmentation(result):
    st.subheader("Pixel area by ingredient")
    st.caption("SegFormer-B1 · Regions with a combined area under 0.5% of the photo are hidden.")
    if not result["ingredients"]:
        st.info("No ingredient regions met the area cutoff.")
        return
    for row in result["ingredients"]:
        label, photo, food = st.columns([2, 1, 1])
        with label:
            st.badge(row["name"], color="gray")
            st.color_picker(
                f'{row["name"]} overlay color', value=row["color"],
                key=f'color-{row["id"]}', disabled=True, label_visibility="collapsed",
            )
        photo.write(f'{row["area_of_image"]:.1%} of photo')
        food.write(f'{row["area_of_food"]:.1%} of food')
    st.caption("Area shares estimate visible pixels in the photo.")


def main():
    st.set_page_config(page_title="FoodLens", layout="wide")
    st.title("FoodLens")
    upload = st.file_uploader("Upload a food photo", type=["jpg", "jpeg", "png"])
    if upload is None:
        return

    start = perf_counter()
    try:
        image = read_photo(upload)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        message = str(error) if isinstance(error, ValueError) else "This file could not be read as a photo."
        st.error(message)
        return

    original, overlay = st.columns(2)
    original.image(image, caption="Uploaded photo", width="stretch")
    classifier_dir = Path(os.environ.get("FOODLENS_CLASSIFIER_DIR", CLASSIFIER_DIR))
    segmenter_weights = Path(os.environ.get("FOODLENS_SEGMENTER_WEIGHTS", SEGMENTER_WEIGHTS))
    device = os.environ.get("FOODLENS_DEVICE", "cpu")
    try:
        with st.spinner("Analyzing photo… The first run may also download the models."):
            classifier, segmenter = load_models(classifier_dir, segmenter_weights, device)
            classification = classifier.predict(image)
            segmentation = segmenter.predict(image)
    except Exception:
        LOGGER.exception("FoodLens inference failed")
        st.error("The models could not analyze this photo. Check the server logs and model setup.")
        return

    elapsed_ms = (perf_counter() - start) * 1000
    LOGGER.info("Inference completed in %.1f ms on %s", elapsed_ms, device)
    overlay.image(segmentation["overlay"], caption="Predicted ingredient regions", width="stretch")
    left, right = st.columns(2)
    with left:
        show_classification(classification, classifier.threshold)
    with right:
        show_segmentation(segmentation)


if __name__ == "__main__":
    main()
