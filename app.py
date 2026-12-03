"""
NE111 Plot Digitizer
====================
A Streamlit web app for pulling x-y data out of an image of a graph.

How it works
------------
1. Upload an image of a plot (png, jpg, gif, tiff, ... colour or greyscale).
2. Calibrate: click 4 reference points on the image
       X1, X2 = two points on the x-axis with known x-values
       Y1, Y2 = two points on the y-axis with known y-values
   and type in their values. The x-direction and y-direction are worked out
   separately from these clicks, so the calibration still works when the
   scanned image is rotated. Linear, log and semi-log axes are supported.
3. Digitize: click on data points. Each dataset gets its own colour.
   Points can be undone, edited in a table, or deleted.
4. Download everything as a CSV file.
"""

import csv
import io
import math

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from streamlit_image_coordinates import streamlit_image_coordinates


# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------

# Colours for the datasets: (RGB colour, matching emoji shown in the menus)
DATASET_COLOURS = [
    ((230, 25, 75), "🔴"),
    ((0, 110, 230), "🔵"),
    ((40, 170, 60), "🟢"),
    ((245, 130, 30), "🟠"),
    ((145, 50, 200), "🟣"),
    ((140, 90, 40), "🟤"),
    ((235, 195, 0), "🟡"),
    ((20, 20, 20), "⚫"),
]

CALIBRATION_COLOUR = (0, 190, 210)  # cyan, so it doesn't clash with dataset colours
CALIBRATION_POINTS = ["X1", "X2", "Y1", "Y2"]
CALIBRATION_HELP = {
    "X1": "a point on the **x-axis** whose x-value you know (e.g. a labelled tick mark)",
    "X2": "a second point on the **x-axis**, far from X1, whose x-value you know",
    "Y1": "a point on the **y-axis** whose y-value you know",
    "Y2": "a second point on the **y-axis**, far from Y1, whose y-value you know",
}

MODES = ["Calibrate axes", "Digitize points"]
ZOOM_LEVELS = [1, 1.5, 2, 3, 4, 6, 8]
IMAGE_TYPES = ["png", "jpg", "jpeg", "gif", "tif", "tiff", "bmp", "webp"]


# ----------------------------------------------------------------------------
# Small helper functions
# ----------------------------------------------------------------------------

def parse_number(text):
    """Turn typed text like '10', '0.5' or '1e-3' into a float. Returns None if invalid."""
    try:
        value = float(str(text).strip())
    except ValueError:
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def round_sig(value, digits=6):
    """Round a number to a number of significant figures (6 by default)."""
    return float(f"{value:.{digits}g}")


def format_number(value):
    """Format a number for the CSV file (6 significant figures)."""
    return f"{value:.6g}"


def get_font(size):
    """Get a font for labelling points on the image."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older versions of Pillow
        return ImageFont.load_default()


# ----------------------------------------------------------------------------
# Loading the image
# ----------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_image(file_bytes):
    """Open the uploaded file and convert it to a normal RGB image.

    Handles colour, greyscale, black & white, palette, transparent,
    16-bit (common in scientific TIFFs) and animated (GIF) images.
    Returns (rgb_image, original_mode).
    """
    img = Image.open(io.BytesIO(file_bytes))
    original_mode = img.mode

    # Animated GIFs / multi-page TIFFs: use the first frame
    try:
        img.seek(0)
    except EOFError:
        pass
    img.load()

    # 16-bit or floating point greyscale: stretch values into the 0-255 range
    if img.mode in ("I", "I;16", "I;16B", "I;16L", "I;16N", "F"):
        values = np.array(img, dtype=float)
        low = values.min()
        high = values.max()
        if high > low:
            values = (values - low) / (high - low) * 255
        else:
            values = np.zeros_like(values)
        img = Image.fromarray(values.astype(np.uint8))

    # Transparent images: put them on a white background
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)

    # Everything else (greyscale, palette, CMYK, ...) becomes RGB,
    # so the coloured markers can be drawn on top
    return img.convert("RGB"), original_mode


# ----------------------------------------------------------------------------
# Calibration: converting between pixels and data values
# ----------------------------------------------------------------------------

def compute_calibration(points, values, x_log, y_log):
    """Work out how to convert pixel positions into data values.

    points: {"X1": (px, py), ...}  pixel positions the user clicked
    values: {"X1": 0.0, ...}       the axis values the user typed in
    Returns (calibration, message). calibration is None if something is missing.

    The idea: the x-value of a pixel is a linear function
        x = a*px + b*py + c
    which must
        - give the typed-in value at X1 and at X2           (2 equations)
        - stay the same when moving parallel to the y-axis   (1 equation)
    That is 3 equations for 3 unknowns (a, b, c), which numpy solves.
    The same is done for y. Because the axis directions come from the
    clicked points, a rotated scan is handled automatically.
    For a log axis, the same thing is done with log10 of the values.
    """
    for name in CALIBRATION_POINTS:
        if points[name] is None:
            return None, f"Click calibration point **{name}** on the image."
    for name in CALIBRATION_POINTS:
        if values[name] is None:
            return None, f"Type a number for the value at **{name}**."

    if values["X1"] == values["X2"]:
        return None, "X1 and X2 need different x-values."
    if values["Y1"] == values["Y2"]:
        return None, "Y1 and Y2 need different y-values."
    if x_log and (values["X1"] <= 0 or values["X2"] <= 0):
        return None, "A log x-axis needs X1 and X2 values greater than 0."
    if y_log and (values["Y1"] <= 0 or values["Y2"] <= 0):
        return None, "A log y-axis needs Y1 and Y2 values greater than 0."

    x1 = points["X1"]
    x2 = points["X2"]
    y1 = points["Y1"]
    y2 = points["Y2"]

    if math.dist(x1, x2) < 2:
        return None, "X1 and X2 are on top of each other. Click two points far apart."
    if math.dist(y1, y2) < 2:
        return None, "Y1 and Y2 are on top of each other. Click two points far apart."

    # Directions of the two axes in the image
    x_direction = (x2[0] - x1[0], x2[1] - x1[1])
    y_direction = (y2[0] - y1[0], y2[1] - y1[1])

    def axis_value(value, is_log):
        if is_log:
            return math.log10(value)
        return value

    # Equations for x = a*px + b*py + c
    x_matrix = np.array([
        [x1[0], x1[1], 1],
        [x2[0], x2[1], 1],
        [y_direction[0], y_direction[1], 0],
    ], dtype=float)
    x_targets = np.array([axis_value(values["X1"], x_log), axis_value(values["X2"], x_log), 0])

    # Equations for y = d*px + e*py + f
    y_matrix = np.array([
        [y1[0], y1[1], 1],
        [y2[0], y2[1], 1],
        [x_direction[0], x_direction[1], 0],
    ], dtype=float)
    y_targets = np.array([axis_value(values["Y1"], y_log), axis_value(values["Y2"], y_log), 0])

    try:
        x_coefficients = np.linalg.solve(x_matrix, x_targets)
        y_coefficients = np.linalg.solve(y_matrix, y_targets)
    except np.linalg.LinAlgError:
        return None, ("The X points and Y points are lined up in the same direction. "
                      "Put X1/X2 along the x-axis and Y1/Y2 along the y-axis.")

    calibration = {
        "x": [float(v) for v in x_coefficients],
        "y": [float(v) for v in y_coefficients],
        "x_log": x_log,
        "y_log": y_log,
    }
    return calibration, "Calibration complete."


def pixel_to_data(px, py, calibration):
    """Convert a pixel position on the image to (x, y) data values."""
    a, b, c = calibration["x"]
    d, e, f = calibration["y"]
    x = a * px + b * py + c
    y = d * px + e * py + f
    if calibration["x_log"]:
        x = 10 ** x
    if calibration["y_log"]:
        y = 10 ** y
    return x, y


def data_to_pixel(x, y, calibration):
    """Convert (x, y) data values back to a pixel position (used when the table is edited).
    Returns None if the value can't be shown (e.g. a negative number on a log axis)."""
    if calibration["x_log"]:
        if x <= 0:
            return None
        x = math.log10(x)
    if calibration["y_log"]:
        if y <= 0:
            return None
        y = math.log10(y)
    a, b, c = calibration["x"]
    d, e, f = calibration["y"]
    matrix = np.array([[a, b], [d, e]])
    targets = np.array([x - c, y - f])
    try:
        px, py = np.linalg.solve(matrix, targets)
    except np.linalg.LinAlgError:
        return None
    return [float(px), float(py)]


# ----------------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------------

def add_dataset():
    """Create a new, empty dataset with its own colour and make it the active one."""
    number = st.session_state.next_dataset_number
    used_colours = [ds["colour"] for ds in st.session_state.datasets]

    # Pick the first colour that isn't used yet (cycle if all are used)
    colour = (number - 1) % len(DATASET_COLOURS)
    for i in range(len(DATASET_COLOURS)):
        if i not in used_colours:
            colour = i
            break

    dataset = {"id": number, "name": f"Dataset {number}", "colour": colour, "points": []}
    st.session_state.datasets.append(dataset)
    st.session_state[f"name_{number}"] = dataset["name"]
    st.session_state.active_id = number
    st.session_state.next_dataset_number += 1
    st.session_state.editor_version += 1


def get_active_dataset():
    for ds in st.session_state.datasets:
        if ds["id"] == st.session_state.active_id:
            return ds
    # Fallback: if the active one went missing, use the first dataset
    st.session_state.active_id = st.session_state.datasets[0]["id"]
    return st.session_state.datasets[0]


def dataset_label(ds):
    """Text like '🔴 Dataset 1 (5 points)'."""
    emoji = DATASET_COLOURS[ds["colour"]][1]
    count = len(ds["points"])
    word = "point" if count == 1 else "points"
    return f"{emoji} {ds['name']} ({count} {word})"


def points_table(ds, calibration):
    """Make a table (DataFrame) of a dataset's points in data units."""
    rows = []
    for px, py in ds["points"]:
        x, y = pixel_to_data(px, py, calibration)
        rows.append({"x": round_sig(x), "y": round_sig(y)})
    return pd.DataFrame(rows, columns=["x", "y"], dtype=float)


def apply_table_edits(ds, original, edited, calibration):
    """Copy the user's edits from the table back into the dataset's points.
    Rows that weren't changed keep their exact clicked position.
    Returns the number of rows that couldn't be used."""
    new_points = []
    skipped = 0
    for index, row in edited.iterrows():
        x = float(row["x"])
        y = float(row["y"])
        unchanged = (
            index in original.index
            and isinstance(index, (int, np.integer))
            and index < len(ds["points"])
            and x == original.at[index, "x"]
            and y == original.at[index, "y"]
        )
        if unchanged:
            new_points.append(ds["points"][index])
        else:
            pixel = data_to_pixel(x, y, calibration)
            if pixel is None:
                skipped += 1
            else:
                new_points.append(pixel)
    ds["points"] = new_points
    return skipped


# ----------------------------------------------------------------------------
# CSV export
# ----------------------------------------------------------------------------

def build_csv_rows(datasets, calibration, x_label, y_label, sort_by_x):
    """Build the rows of the CSV file:
        row 1: dataset names     (Dataset 1, "", Dataset 2, "", ...)
        row 2: axis labels       (x-label, y-label, x-label, y-label, ...)
        then:  x and y values for each dataset, side by side
    Datasets with no points are left out."""
    names_row = []
    labels_row = []
    all_values = []

    for ds in datasets:
        if len(ds["points"]) == 0:
            continue
        values = [pixel_to_data(px, py, calibration) for px, py in ds["points"]]
        if sort_by_x:
            values.sort()
        names_row += [ds["name"], ""]
        labels_row += [x_label, y_label]
        all_values.append(values)

    rows = [names_row, labels_row]
    longest = max([len(v) for v in all_values], default=0)
    for i in range(longest):
        row = []
        for values in all_values:
            if i < len(values):
                row += [format_number(values[i][0]), format_number(values[i][1])]
            else:
                row += ["", ""]  # this dataset has fewer points
        rows.append(row)
    return rows


def spreadsheet_column(index):
    """0 -> 'A', 1 -> 'B', ..., 25 -> 'Z', 26 -> 'AA', ..."""
    name = ""
    index += 1
    while index > 0:
        index, remainder = divmod(index - 1, 26)
        name = chr(65 + remainder) + name
    return name


def rows_to_csv_text(rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerows(rows)
    return buffer.getvalue()


# ----------------------------------------------------------------------------
# Drawing the image with markers, and zooming
# ----------------------------------------------------------------------------

def get_view_box(image_width, image_height, zoom, pan_x, pan_y):
    """Which part of the image to show, as (left, top, right, bottom) in pixels.
    pan_x and pan_y (0-100 %) say where the centre of the view is."""
    view_width = image_width / zoom
    view_height = image_height / zoom
    centre_x = pan_x / 100 * image_width
    centre_y = pan_y / 100 * image_height
    left = min(max(centre_x - view_width / 2, 0), image_width - view_width)
    top = min(max(centre_y - view_height / 2, 0), image_height - view_height)
    left = int(round(left))
    top = int(round(top))
    right = min(image_width, left + max(1, int(round(view_width))))
    bottom = min(image_height, top + max(1, int(round(view_height))))
    return left, top, right, bottom


def make_display_image(img, box, display_width, calib_points, datasets, active_id):
    """Crop (zoom) the image, resize it for the screen and draw all the markers.
    Returns (picture, scale) where scale = screen pixels per image pixel."""
    left, top, right, bottom = box
    cropped = img.crop(box)
    scale = display_width / cropped.width
    display_height = max(1, int(round(cropped.height * scale)))
    picture = cropped.resize((display_width, display_height), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(picture)

    def to_screen(point):
        return ((point[0] - left) * scale, (point[1] - top) * scale)

    # Calibration: lines along each axis, then a labelled cross at each point
    font = get_font(16)
    for first, second in [("X1", "X2"), ("Y1", "Y2")]:
        if calib_points[first] is not None and calib_points[second] is not None:
            draw.line([to_screen(calib_points[first]), to_screen(calib_points[second])],
                      fill=CALIBRATION_COLOUR, width=1)
    for name in CALIBRATION_POINTS:
        point = calib_points[name]
        if point is None:
            continue
        sx, sy = to_screen(point)
        size = 10
        draw.line([(sx - size, sy), (sx + size, sy)], fill=CALIBRATION_COLOUR, width=2)
        draw.line([(sx, sy - size), (sx, sy + size)], fill=CALIBRATION_COLOUR, width=2)
        # X labels go below the point and Y labels above it, so they don't overlap
        # when the same spot (e.g. the origin) is used for both X1 and Y1.
        # Labels are kept inside the picture so they never get cut off.
        label_x = min(max(sx + 6, 2), picture.width - 28)
        if name.startswith("X"):
            label_y = sy + 4
        else:
            label_y = sy - 22
        label_y = min(max(label_y, 2), picture.height - 20)
        draw.text((label_x, label_y), name, fill=CALIBRATION_COLOUR, font=font,
                  stroke_width=2, stroke_fill=(255, 255, 255))

    # Data points: one colour per dataset (the active dataset is drawn slightly bigger)
    for ds in datasets:
        colour = DATASET_COLOURS[ds["colour"]][0]
        radius = 6 if ds["id"] == active_id else 4
        for point in ds["points"]:
            sx, sy = to_screen(point)
            draw.ellipse([sx - radius, sy - radius, sx + radius, sy + radius],
                         fill=colour, outline=(255, 255, 255), width=1)

    return picture, scale


# ----------------------------------------------------------------------------
# App state
# ----------------------------------------------------------------------------

def init_state():
    """Set up everything the app remembers between clicks."""
    defaults = {
        "image_id": None,
        "calib_points": {name: None for name in CALIBRATION_POINTS},
        "calib_values": {name: "" for name in CALIBRATION_POINTS},
        "was_calibrated": False,
        "datasets": [],
        "active_id": None,
        "next_dataset_number": 1,
        "last_click": None,
        "editor_version": 0,
        "messages": [],
        "mode": MODES[0],
        "x_label": "x",
        "y_label": "y",
        "x_log": False,
        "y_log": False,
        "zoom": 1,
        "pan_x": 50,
        "pan_y": 50,
        "display_width": 800,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if len(st.session_state.datasets) == 0:
        add_dataset()


def sync_text_boxes():
    """Streamlit forgets the value of a text box that isn't on screen, so the
    calibration values and dataset names are also kept in our own variables."""
    for name in CALIBRATION_POINTS:
        key = f"val_{name}"
        if key in st.session_state:
            st.session_state.calib_values[name] = st.session_state[key]
    for ds in st.session_state.datasets:
        key = f"name_{ds['id']}"
        if key in st.session_state:
            ds["name"] = st.session_state[key].strip() or f"Dataset {ds['id']}"


def reset_points_and_calibration():
    """Clear all clicked points (used for a new image or 'start over')."""
    st.session_state.calib_points = {name: None for name in CALIBRATION_POINTS}
    st.session_state.was_calibrated = False
    for ds in st.session_state.datasets:
        ds["points"] = []
    st.session_state.mode = MODES[0]
    st.session_state.zoom = 1
    st.session_state.pan_x = 50
    st.session_state.pan_y = 50
    st.session_state.editor_version += 1


def show_message(text):
    """Save a warning so it can be shown after the page refreshes."""
    st.session_state.messages.append(text)


def handle_click(px, py, calibration):
    """Do the right thing with a click at image pixel (px, py)."""
    if st.session_state.mode == "Calibrate axes":
        for name in CALIBRATION_POINTS:
            if st.session_state.calib_points[name] is None:
                st.session_state.calib_points[name] = [px, py]
                return
        show_message("All four calibration points are already placed. "
                     "Use **Undo last calibration point** or **Reset calibration** to move one, "
                     "or switch to **Digitize points**.")
    else:
        if calibration is None:
            show_message("Finish the calibration before clicking data points.")
            return
        get_active_dataset()["points"].append([px, py])
        st.session_state.editor_version += 1


# ----------------------------------------------------------------------------
# The page
# ----------------------------------------------------------------------------

def sidebar():
    """Upload box and axis settings. Returns the uploaded file (or None)."""
    with st.sidebar:
        st.subheader("1. Upload image")
        uploaded = st.file_uploader(
            "Image of a plot",
            type=IMAGE_TYPES,
            help="PNG, JPG, GIF and TIFF (plus BMP and WEBP). Colour or greyscale.",
        )

        st.subheader("2. Axes")
        st.text_input("x-axis label", key="x_label", help="Used in the table and the CSV file.")
        st.text_input("y-axis label", key="y_label", help="Used in the table and the CSV file.")
        st.checkbox("Logarithmic x-axis", key="x_log")
        st.checkbox("Logarithmic y-axis", key="y_log")
        st.caption("Tick one box for a semi-log plot, or both for a log-log plot.")

        st.subheader("View")
        st.slider("Image sharpness (px)", 400, 1600, step=50, key="display_width",
                  help="The image always fits the page; higher values give a sharper picture.")

        st.divider()
        if st.button("Start over", icon=":material/restart_alt:", width="stretch",
                     help="Clears all calibration and data points"):
            reset_points_and_calibration()
            st.rerun()
    return uploaded


def welcome_screen():
    with st.container(border=True):
        welcome_text()


def welcome_text():
    st.info("Upload an image of a plot in the sidebar to get started.", icon=":material/upload:")
    st.markdown(
        """
        **How it works**

        1. **Upload** an image of a graph (PNG, JPG, GIF or TIFF, colour or greyscale).
        2. **Label the axes** and tick the boxes for any logarithmic axes.
        3. **Calibrate:** click two known points on the x-axis (X1, X2) and two on the y-axis
           (Y1, Y2), then type in their values. Rotated scans are handled automatically.
        4. **Digitize:** click on the data points. Make a new dataset for each line or
           series. Each one gets its own colour.
        5. **Fix mistakes** with Undo, or edit the values directly in the table.
        6. **Download** the CSV file.

        Tip: use **Zoom** above the image to place points precisely.
        """
    )


def show_instructions(calibration, calib_message):
    """One short message telling the user what to click next."""
    if st.session_state.mode == "Calibrate axes":
        next_point = None
        for name in CALIBRATION_POINTS:
            if st.session_state.calib_points[name] is None:
                next_point = name
                break
        if next_point is not None:
            st.info(f"**Click {next_point}:** {CALIBRATION_HELP[next_point]}.")
        elif calibration is None:
            st.info("All four points placed. Now type their values in the Calibrate panel.")
        else:
            st.success("Calibration complete. Switch to **Digitize points** above.")
    else:
        if calibration is None:
            st.warning(f"Calibration isn't finished: {calib_message}")
        else:
            active = get_active_dataset()
            st.info(f"Click on the data points for **{dataset_label(active)}**.")


def image_column(img, calibration, calib_message):
    """Zoom controls, instructions and the clickable image."""
    zoom_col, pan_x_col, pan_y_col = st.columns([1, 1, 1])
    with zoom_col:
        st.select_slider("Zoom", options=ZOOM_LEVELS, key="zoom",
                         format_func=lambda z: f"{z}×")
    zoomed = st.session_state.zoom > 1
    with pan_x_col:
        st.slider("Pan left ↔ right", 0, 100, key="pan_x", disabled=not zoomed)
    with pan_y_col:
        st.slider("Pan up ↕ down", 0, 100, key="pan_y", disabled=not zoomed)

    # Warnings saved from the last click pop up as a small notice in the corner,
    # so they never push the image up or down
    for text in st.session_state.messages:
        st.toast(text, icon=":material/info:")
    st.session_state.messages = []

    # Tell the user what to click next. The message sits in a box with a fixed
    # height, so the image stays in exactly the same place between clicks.
    with st.container(height=100, border=False):
        show_instructions(calibration, calib_message)

    # Draw the image and wait for clicks
    box = get_view_box(img.width, img.height, st.session_state.zoom,
                       st.session_state.pan_x, st.session_state.pan_y)
    picture, scale = make_display_image(
        img, box, st.session_state.display_width, st.session_state.calib_points,
        st.session_state.datasets, st.session_state.active_id,
    )
    click = streamlit_image_coordinates(
        picture,
        key=f"click_{st.session_state.image_id}",
        cursor="crosshair",
        use_column_width="always",  # fit the image to the column so the plot is never cut off
        image_format="JPEG",  # much smaller than PNG, so clicks feel faster online
        jpeg_quality=92,
    )

    # Legend of all datasets
    st.caption(" · ".join(dataset_label(ds) for ds in st.session_state.datasets))

    if click is not None:
        click_id = (click.get("x"), click.get("y"), click.get("unix_time", click.get("unixTime")))
        if click_id != st.session_state.last_click:
            st.session_state.last_click = click_id
            # The component may shrink the picture to fit; correct for that
            shown_width = click.get("width") or picture.width
            factor = picture.width / shown_width
            screen_x = click["x"] * factor
            screen_y = click["y"] * factor
            # Screen position -> position on the full-size image
            px = box[0] + screen_x / scale
            py = box[1] + screen_y / scale
            handle_click(px, py, calibration)
            st.rerun()


def calibration_panel(calibration, calib_message):
    st.subheader("Calibrate axes")
    st.caption("Click X1, X2, Y1 and Y2 on the image (in that order), then type the value "
               "at each point. Points far apart give the most accurate results. The axes "
               "don't have to start at zero, and slightly rotated scans are fine.")

    for name in CALIBRATION_POINTS:
        key = f"val_{name}"
        if key not in st.session_state:
            st.session_state[key] = st.session_state.calib_values[name]
        placed = st.session_state.calib_points[name] is not None
        status_col, value_col = st.columns([1, 1])
        with status_col:
            st.markdown(f"**{name}**  \n{':blue[placed]' if placed else ':gray[not placed yet]'}")
        with value_col:
            axis = "x" if name.startswith("X") else "y"
            st.text_input(f"{axis}-value at {name}", key=key, placeholder="e.g. 10")
            if st.session_state[key].strip() and parse_number(st.session_state[key]) is None:
                st.error("Not a number")

    undo_col, reset_col = st.columns(2)
    with undo_col:
        if st.button("Undo last point", icon=":material/undo:", width="stretch"):
            for name in reversed(CALIBRATION_POINTS):
                if st.session_state.calib_points[name] is not None:
                    st.session_state.calib_points[name] = None
                    break
            st.rerun()
    with reset_col:
        if st.button("Reset calibration", icon=":material/restart_alt:", width="stretch"):
            st.session_state.calib_points = {name: None for name in CALIBRATION_POINTS}
            st.rerun()

    if calibration is None:
        st.warning(calib_message)
    else:
        st.success("Calibration complete. Switch to **Digitize points** above.", icon=":material/check_circle:")


def datasets_panel(calibration, calib_message):
    x_type = "log" if st.session_state.x_log else "linear"
    y_type = "log" if st.session_state.y_log else "linear"
    if calibration is None:
        st.warning(f"Calibration isn't finished: {calib_message}")
    else:
        st.success(f"Calibrated (x: {x_type}, y: {y_type})", icon=":material/check_circle:")

    st.subheader("Datasets")
    datasets = st.session_state.datasets
    ids = [ds["id"] for ds in datasets]
    labels = {ds["id"]: dataset_label(ds) for ds in datasets}
    chosen = st.selectbox(
        "Active dataset (new clicks are added here)",
        ids,
        index=ids.index(get_active_dataset()["id"]),
        format_func=lambda dataset_id: labels[dataset_id],
    )
    if chosen != st.session_state.active_id:
        st.session_state.active_id = chosen
        st.rerun()
    active = get_active_dataset()

    name_key = f"name_{active['id']}"
    if name_key not in st.session_state:
        st.session_state[name_key] = active["name"]
    st.text_input("Dataset name", key=name_key)

    new_col, undo_col, delete_col = st.columns(3)
    with new_col:
        if st.button("New", icon=":material/add:", width="stretch", help="Start a new dataset"):
            add_dataset()
            st.rerun()
    with undo_col:
        if st.button("Undo", icon=":material/undo:", width="stretch",
                     disabled=len(active["points"]) == 0, help="Remove the last point"):
            active["points"].pop()
            st.session_state.editor_version += 1
            st.rerun()
    with delete_col:
        if st.button("Delete", icon=":material/delete:", width="stretch",
                     help="Delete this dataset"):
            st.session_state.datasets = [ds for ds in datasets if ds["id"] != active["id"]]
            if len(st.session_state.datasets) == 0:
                add_dataset()
            st.session_state.active_id = st.session_state.datasets[-1]["id"]
            st.session_state.editor_version += 1
            st.rerun()

    # Editable table of the active dataset's points
    st.subheader(f"Points in {active['name']}")
    if calibration is None:
        st.caption("The table appears once the axes are calibrated.")
        return

    st.caption("Edit a value to move that point. Select rows and press Delete to remove "
               "them, or add a row to type in a point. The image updates automatically.")
    x_label = st.session_state.x_label.strip() or "x"
    y_label = st.session_state.y_label.strip() or "y"
    original = points_table(active, calibration)
    edited = st.data_editor(
        original,
        key=f"editor_{active['id']}_{st.session_state.editor_version}",
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_config={
            "x": st.column_config.NumberColumn(x_label),
            "y": st.column_config.NumberColumn(y_label),
        },
    )

    if edited.isna().any().any():
        st.caption("Fill in both values of the new row to add it.")
    elif not edited.equals(original):
        skipped = apply_table_edits(active, original, edited, calibration)
        if skipped > 0:
            show_message(f"{skipped} row(s) were ignored: values on a log axis must be "
                         "greater than 0.")
        st.session_state.editor_version += 1
        st.rerun()


def export_section(calibration):
    st.subheader("3. Download data")
    total_points = sum(len(ds["points"]) for ds in st.session_state.datasets)
    if calibration is None or total_points == 0:
        st.caption("Calibrate the axes and click some data points to download a CSV file.")
        return

    x_label = st.session_state.x_label.strip() or "x"
    y_label = st.session_state.y_label.strip() or "y"

    name_col, sort_col, button_col = st.columns([2, 1, 1])
    with name_col:
        file_name = st.text_input("File name", value="digitized_data")
    with sort_col:
        st.write("")
        sort_by_x = st.checkbox("Sort points by x", value=False,
                                help="Otherwise points are saved in the order you clicked them.")
    rows = build_csv_rows(st.session_state.datasets, calibration, x_label, y_label, sort_by_x)
    csv_text = rows_to_csv_text(rows)
    with button_col:
        st.write("")
        file_name = file_name.strip() or "digitized_data"
        if not file_name.lower().endswith(".csv"):
            file_name += ".csv"
        st.download_button("Download CSV", csv_text, icon=":material/download:", file_name=file_name,
                           mime="text/csv", type="primary", width="stretch")

    st.caption("Preview of the CSV file (row 1: dataset names, row 2: axis labels, "
               "then the x and y values):")
    # Name the preview columns A, B, C, ... like a spreadsheet
    column_names = [spreadsheet_column(i) for i in range(len(rows[0]))]
    preview = pd.DataFrame(rows, columns=column_names)
    st.dataframe(preview, hide_index=True, width="stretch")


def main():
    st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide")
    init_state()
    sync_text_boxes()

    st.title("Plot Digitizer")
    st.caption("Extract x-y data from an image of a graph: upload, calibrate, click, download.")
    st.write("")

    uploaded = sidebar()
    if uploaded is None:
        welcome_screen()
        return

    try:
        img, original_mode = load_image(uploaded.getvalue())
    except Exception:
        st.error("Sorry, that file couldn't be opened as an image. "
                 "Try a PNG, JPG, GIF or TIFF file.")
        return

    # A new image was uploaded: start fresh
    image_id = f"{uploaded.name}-{uploaded.size}"
    if image_id != st.session_state.image_id:
        st.session_state.image_id = image_id
        reset_points_and_calibration()

    # Work out the calibration from the current points and values
    values = {name: parse_number(st.session_state.calib_values[name])
              for name in CALIBRATION_POINTS}
    calibration, calib_message = compute_calibration(
        st.session_state.calib_points, values, st.session_state.x_log, st.session_state.y_log
    )

    # Move on to digitizing automatically the moment calibration is finished
    if calibration is not None and not st.session_state.was_calibrated:
        st.session_state.mode = "Digitize points"
    st.session_state.was_calibrated = calibration is not None

    st.radio("Step", MODES, key="mode", horizontal=True, label_visibility="collapsed",
             format_func=lambda m: "Step 1 · Calibrate axes" if m == MODES[0] else "Step 2 · Digitize points")

    # Each part of the page sits in its own bordered "card" for a clean look
    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.container(border=True):
            image_column(img, calibration, calib_message)
            st.caption(f"Image: {img.width} × {img.height} px (original format: {original_mode})")
    with right:
        with st.container(border=True):
            if st.session_state.mode == "Calibrate axes":
                calibration_panel(calibration, calib_message)
            else:
                datasets_panel(calibration, calib_message)

    with st.container(border=True):
        export_section(calibration)


main()
