
import cv2
import numpy as np
import pandas as pd


def order_points(points):

    p = np.asarray(points, dtype=np.float32).reshape(4, 2)

    sums = p.sum(axis=1)
    diffs = np.diff(p, axis=1).ravel()

    ordered = np.array([
        p[np.argmin(sums)],
        p[np.argmin(diffs)],
        p[np.argmax(sums)],
        p[np.argmax(diffs)]
    ], dtype=np.float32)

    if len(np.unique(ordered, axis=0)) != 4:
        raise ValueError("Corner ordering unreliable.")

    return ordered


def find_boundary(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    _, mask = cv2.threshold(
        blurred, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    h, w = gray.shape
    image_area = h * w

    candidates = []

    # Try both dark and light backgrounds
    for binary in [mask, cv2.bitwise_not(mask)]:

        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            np.ones((5, 5), np.uint8)
        )

        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:

            area = cv2.contourArea(contour)

            if not 0.10 * image_area <= area <= 0.90 * image_area:
                continue

            x, y, bw, bh = cv2.boundingRect(contour)

            # Reject objects touching the photo boundary
            if x <= 1 or y <= 1 or x+bw >= w-1 or y+bh >= h-1:
                continue

            perimeter = cv2.arcLength(contour, True)

            approx = cv2.approxPolyDP(
                contour,
                0.02 * perimeter,
                True
            )

            if len(approx) == 4 and cv2.isContourConvex(approx):

                try:
                    points = order_points(approx)

                    candidates.append((area, points))

                except ValueError:
                    continue

    if not candidates:
        raise ValueError("No reliable card boundary found.")

    return max(candidates, key=lambda x: x[0])[1]


def rectify_card(image, points):

    width, height = 630, 880

    destination = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(
        order_points(points),
        destination
    )

    return cv2.warpPerspective(
        image, matrix, (width, height)
    )


def inner_boundary_candidate(card):

    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 30, 100)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    h, w = gray.shape

    for contour in sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    ):

        area_ratio = cv2.contourArea(contour) / (h*w)

        if not 0.65 <= area_ratio <= 0.95:
            continue

        perimeter = cv2.arcLength(contour, True)

        points = cv2.approxPolyDP(
            contour, 0.02 * perimeter, True
        )

        if len(points) == 4 and cv2.isContourConvex(points):

            points = order_points(points)

            if (
                points[:, 0].min() > 2
                and points[:, 1].min() > 2
                and points[:, 0].max() < w-3
                and points[:, 1].max() < h-3
            ):
                return points

    return None


def calculate_centring(card, inner_points):

    h, w = card.shape[:2]

    tl, tr, br, bl = order_points(inner_points)

    left = (tl[0] + bl[0]) / 2
    right = (w-1) - (tr[0] + br[0]) / 2

    top = (tl[1] + tr[1]) / 2
    bottom = (h-1) - (bl[1] + br[1]) / 2

    if min(left, right, top, bottom) <= 0:
        raise ValueError("Invalid border measurements.")

    left_ratio = left / (left + right) * 100
    top_ratio = top / (top + bottom) * 100

    return {
        "Left_Ratio": round(left_ratio, 2),
        "Right_Ratio": round(100-left_ratio, 2),
        "Top_Ratio": round(top_ratio, 2),
        "Bottom_Ratio": round(100-top_ratio, 2)
    }
