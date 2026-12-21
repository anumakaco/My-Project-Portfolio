
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import re
import easyocr

from PIL import Image
from pathlib import Path
from torchvision import models, transforms
from datetime import datetime, timezone
from uuid import uuid4

from cardvision_core import (
    find_boundary,
    rectify_card,
    inner_boundary_candidate,
    calculate_centring
)

BASE = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE / "models" /
    "pokemon_classifier_resnet18.pth"
)

REFERENCE_PATH = (
    BASE / "datasets" / "grading" /
    "results" / "card_reference.csv"
)

OUTPUT_DIR = BASE / "results" / "live_inspections"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["bulbasaur", "charizard", "pikachu"]

MODEL_VERSION = "ResNet18_v1.0"

st.set_page_config(
    page_title="CardVision",
    layout="wide"
)

st.title("CardVision")
st.caption("AI-assisted trading card inspection")
st.warning(
    "Experimental prototype. "
    "All findings require human verification. "
    "No official card grade is assigned."
)


@st.cache_resource
def load_model():

    model = models.resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features, len(CLASSES)
    )

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    return model


@st.cache_resource
def load_ocr():

    return easyocr.Reader(["en"], gpu=False)


def decode_image(upload):

    data = np.frombuffer(
        upload.getvalue(),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        data,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError("Unable to read uploaded image.")

    return image


def classify_card(image):

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    rgb = cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    )

    tensor = preprocess(
        Image.fromarray(rgb)
    ).unsqueeze(0)

    with torch.no_grad():

        output = load_model()(tensor)

        probabilities = torch.softmax(
            output, dim=1
        )[0]

    index = probabilities.argmax().item()

    return CLASSES[index], probabilities[index].item() * 100


def run_ocr(image):

    h, w = image.shape[:2]

    reader = load_ocr()

    top = image[:int(h*0.2), :]
    bottom = image[int(h*0.8):, :]

    bottom = cv2.resize(
        bottom, None, fx=2, fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    name_text = " ".join(
        row[1] for row in reader.readtext(top)
    ).lower()

    number_text = " ".join(
        row[1] for row in reader.readtext(bottom)
    )

    names = [
        name for name in CLASSES
        if re.search(
            rf"\b{re.escape(name)}\b",
            name_text
        )
    ]

    numbers = re.findall(
        r"\b[A-Z]{0,3}\d{1,4}\s*/\s*[A-Z]{0,3}\d{1,4}\b",
        number_text,
        flags=re.IGNORECASE
    )

    numbers = [
        re.sub(r"\s+", "", value).upper()
        for value in numbers
    ]

    return names, numbers


def border_screen(card):

    h, w = card.shape[:2]

    c = int(min(h, w) * 0.08)
    e = int(min(h, w) * 0.03)

    regions = {
        "Top left": card[:c, :c],
        "Top right": card[:c, -c:],
        "Bottom left": card[-c:, :c],
        "Bottom right": card[-c:, -c:],
        "Top edge": card[:e, c:-c],
        "Bottom edge": card[-e:, c:-c],
        "Left edge": card[c:-c, :e],
        "Right edge": card[c:-c, -e:]
    }

    rows = []

    for name, region in regions.items():

        hsv = cv2.cvtColor(
            region, cv2.COLOR_BGR2HSV
        )

        mask = cv2.inRange(
            hsv,
            np.array([0, 0, 180]),
            np.array([179, 60, 255])
        )

        percentage = (
            cv2.countNonZero(mask)
            / mask.size * 100
        )

        rows.append({
            "Region": name,
            "Candidate_White_Pixel_Percent":
                round(percentage, 2)
        })

    return pd.DataFrame(rows)


def surface_screen(card):

    h, w = card.shape[:2]

    margin = int(min(h, w) * 0.08)

    surface = card[
        margin:h-margin,
        margin:w-margin
    ].copy()

    gray = cv2.cvtColor(
        surface, cv2.COLOR_BGR2GRAY
    )

    kernel = np.ones((9, 9), np.uint8)

    bright = cv2.morphologyEx(
        gray, cv2.MORPH_TOPHAT, kernel
    )

    dark = cv2.morphologyEx(
        gray, cv2.MORPH_BLACKHAT, kernel
    )

    combined = cv2.max(bright, dark)

    mask = cv2.adaptiveThreshold(
        combined, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21, -5
    )

    lines = cv2.HoughLinesP(
        mask, 1, np.pi/180,
        30, minLineLength=30,
        maxLineGap=5
    )

    count = 0

    if lines is not None:

        count = len(lines)

        for line in lines:

            x1, y1, x2, y2 = line[0]

            cv2.line(
                surface,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                2
            )

    return count, surface


# Human-in-the-loop configuration

threshold = st.sidebar.slider(
    "Classification confidence threshold (%)",
    40, 100, 80
)

front_upload = st.file_uploader(
    "Upload a cropped, upright card front",
    type=["jpg", "jpeg", "png"],
    key="front"
)

back_upload = st.file_uploader(
    "Upload the card back on a plain background",
    type=["jpg", "jpeg", "png"],
    key="back"
)

if front_upload is None:
    st.info("Upload a card front to begin.")
    st.stop()

front = decode_image(front_upload)

st.image(
    front,
    channels="BGR",
    width=260
)

if not MODEL_PATH.exists():
    st.error("Saved classification model not found.")
    st.stop()

with st.spinner("Analysing card identity..."):

    prediction, confidence = classify_card(front)

    names, numbers = run_ocr(front)

    candidates = pd.DataFrame()

    if REFERENCE_PATH.exists():

        reference = pd.read_csv(
            REFERENCE_PATH,
            dtype=str
        )

        candidates = reference[
            reference["Pokemon"].str.lower().isin(names)
            & reference["Collector_Number"].isin(numbers)
        ]

agreement = (
    len(names) == 1
    and prediction == names[0]
    and len(candidates) == 1
    and confidence >= threshold
)

review_status = (
    "Routine Verification"
    if agreement
    else "Detailed Manual Review"
)

col1, col2, col3 = st.columns(3)

col1.metric("AI prediction", prediction.title())

col2.metric("Confidence score", f"{confidence:.2f}%")

col3.write(review_status)

st.write("OCR names:", names)
st.write("Collector numbers:", numbers)

st.subheader("Catalogue candidates")
st.dataframe(candidates)

st.caption(
    "Only three species are supported. "
    "The reference database is experimental."
)

centring = {}
potential_lines = None
border_results = pd.DataFrame()
boundary_verified = False
inner_verified = False

st.subheader("Physical condition screening")

if back_upload is not None:

    back = decode_image(back_upload)

    try:

        points = find_boundary(back)

        annotated = back.copy()

        cv2.polylines(
            annotated,
            [points.astype(np.int32)],
            True,
            (0, 255, 0),
            3
        )

        st.image(
            annotated,
            channels="BGR",
            width=350,
            caption="Proposed physical boundary"
        )

        boundary_verified = st.checkbox(
            "I confirm the detected outer boundary is correct.",
            key="outer_" + str(hash(back_upload.getvalue()))
        )

        if boundary_verified:

            corrected = rectify_card(back, points)

            st.image(
                corrected,
                channels="BGR",
                width=300,
                caption="Rectified card"
            )

            inner = inner_boundary_candidate(corrected)

            if inner is not None:

                preview = corrected.copy()

                cv2.polylines(
                    preview,
                    [inner.astype(np.int32)],
                    True,
                    (0, 255, 0),
                    2
                )

                st.image(
                    preview,
                    channels="BGR",
                    width=300,
                    caption="Proposed inner boundary"
                )

                inner_verified = st.checkbox(
                    "I confirm the inner boundary is correct.",
                    key="inner_" + str(hash(back_upload.getvalue()))
                )

                if inner_verified:

                    centring = calculate_centring(
                        corrected, inner
                    )

                    st.json(centring)

            else:
                st.warning("Inner boundary not located.")

            border_results = border_screen(corrected)

            st.write(
                "Potential whitening — "
                "blue-backed cards only"
            )

            st.dataframe(border_results)

            potential_lines, surface_image = surface_screen(
                corrected
            )

            st.metric(
                "Potential linear features",
                potential_lines
            )

            st.image(
                surface_image,
                channels="BGR",
                width=350
            )

            st.caption(
                "Highlighted features are not "
                "confirmed physical defects."
            )

        else:
            st.warning(
                "Physical measurements withheld "
                "until boundary verification."
            )

    except (ValueError, cv2.error) as error:
        st.warning(str(error))


# Human review and audit trail

st.subheader("Human verification")

confirmed_category = st.selectbox(
    "Confirmed species",
    ["Not verified"] + CLASSES + ["Other"]
)

confirmed_card = st.text_input(
    "Confirmed exact card identity"
)

reviewer_notes = st.text_area(
    "Grader observations"
)

condition_review = st.selectbox(
    "Physical condition verification",
    [
        "Pending",
        "Reviewed - candidate findings accepted",
        "Reviewed - corrections required"
    ]
)

if not boundary_verified or not inner_verified:
    st.caption(
        "Complete physical measurements "
        "are not available for this inspection."
    )

record = {
    "Inspection_ID": uuid4().hex,
    "Inspection_Time_UTC": datetime.now(
        timezone.utc
    ).isoformat(),
    "Image": front_upload.name,
    "Model_Version": MODEL_VERSION,
    "AI_Prediction": prediction,
    "Confidence": round(confidence, 2),
    "Threshold": threshold,
    "OCR_Names": ", ".join(names),
    "Collector_Number": ", ".join(numbers),
    "Review_Status": review_status,
    "Confirmed_Category": confirmed_category,
    "Confirmed_Card": confirmed_card,
    "Correct": (
        None if confirmed_category == "Not verified"
        else prediction == confirmed_category
    ),
    "Boundary_Verified": boundary_verified,
    "Inner_Boundary_Verified": inner_verified,
    "Potential_Line_Count": potential_lines,
    "Condition_Review": condition_review,
    "Grader_Notes": reviewer_notes,
    **centring
}

# Include per-region screening measurements
for _, row in border_results.iterrows():

    column = row["Region"].replace(" ", "_")

    record[column + "_Candidate_White_Percent"] = (
        row["Candidate_White_Pixel_Percent"]
    )

if st.button("Save inspection record"):

    pd.DataFrame([record]).to_csv(
        OUTPUT_DIR / (
            record["Inspection_ID"] + ".csv"
        ),
        index=False
    )

    st.success("Inspection record saved.")

st.download_button(
    "Download current inspection report",
    pd.DataFrame([record]).to_csv(
        index=False
    ).encode("utf-8"),
    file_name="cardvision_inspection.csv",
    mime="text/csv"
)
