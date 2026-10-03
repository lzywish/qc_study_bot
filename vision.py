# vision.py
# Opens the webcam and lets the user either save a burst of still images
# or record a video until they press 'q'. It can also clean up a capture:
# remove noise and background so only the object being inspected is left.
# `clean_capture` is written so the AI agent can call it as a tool.

import os   # standard library: build file paths, make folders, read file extensions

import cv2          # OpenCV: camera access, image saving, video writing, on-screen windows
import numpy as np  # cv2 images ARE numpy arrays; needed for array ops, masks, contour math

# These are planned for later image analysis and aren't used yet:
# import json          # for the final structured JSON payload
# import math          # for angle/aspect-ratio/irregularity calculations
# import time          # timestamps for the JSON payload, or FPS/frame-rate control on the webcam loop

# Sets (in {}) give fast "is this in here?" checks with `in`.
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


# `def name(params):` defines a function. `num_frames=10` is a default value,
# used when the caller doesn't pass that argument.
def capture_images(camera, num_frames=10):
    """Grab `num_frames` frames from the camera and save each as a PNG."""
    saved = 0  # counter of frames that were actually written

    # range(n) produces 0, 1, ..., n-1, so the loop runs n times with i as the index.
    for i in range(num_frames):
        # camera.read() returns TWO values (a tuple): a success flag and the image.
        # `a, b = ...` unpacks them into two variables in one line.
        return_value, image = camera.read()

        if not return_value:
            # f-strings: f"...{expr}..." inserts the value of expr into the text.
            print(f"Frame {i} failed to capture, skipping")
            continue  # skip the rest of this loop iteration and go to the next i

        # imwrite saves a numpy image array to disk; the file type comes from the extension.
        # It returns True on success, so we only count frames that really saved.
        if cv2.imwrite(f"opencv{i}.png", image):
            saved += 1  # shorthand for saved = saved + 1

    # BUG FIX: this used to always print num_frames, even if some frames failed.
    print(f"Saved {saved} of {num_frames} images.")


def record_video(camera, filename="output.mp4", fps=20.0):
    """Record from the camera to `filename` until the user presses 'q'."""
    # camera.get(...) returns a float, so int(...) converts it to a whole number.
    frame_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # A FourCC is a 4-letter code naming the video codec. *"mp4v" "unpacks" the
    # string into 4 separate arguments: 'm', 'p', '4', 'v'.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    # (frame_width, frame_height) is a tuple - an unchangeable pair of values.
    # The size here MUST match the size of the frames you write, or the file is empty/broken.
    out = cv2.VideoWriter(filename, fourcc, fps, (frame_width, frame_height))

    # BUG FIX: if the writer can't open (bad codec/path), writing silently does nothing
    # and you'd get an empty file with no error. Check and stop early instead.
    if not out.isOpened():
        print(f"Could not open video writer for {filename}")
        return  # leave the function immediately

    print("Recording... press 'q' to stop.")

    # try/finally: the `finally` block ALWAYS runs, even if an error happens inside `try`.
    # BUG FIX: previously an error mid-recording would skip release(), leaving a
    # corrupted video file and an open window.
    try:
        while True:  # loop forever until a `break`
            ret, frame = camera.read()
            if not ret:
                print("Camera stopped sending frames.")
                break  # exit the while loop

            out.write(frame)  # append this frame to the video file
            cv2.imshow("Recording (press q to stop)", frame)  # show a live preview window

            # waitKey(1) waits 1 ms for a key press and returns its code (or -1).
            # `& 0xFF` keeps only the lowest 8 bits (needed on some systems).
            # ord("q") gives the number code for the letter q.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        out.release()            # finish writing and close the video file
        cv2.destroyAllWindows()  # close the preview window

    print(f"Video saved as {filename}")


# =============================================================================
# Cleanup: noise and background removal
# Each step is its own small function so you can test, swap or reuse them.
# Order used below: blur -> make a mask -> clean the mask -> keep the biggest object.
# A "mask" is a single-channel image: 255 (white) = keep, 0 (black) = throw away.
# =============================================================================

def denoise(image, ksize=5):
    """Smooth out sensor speckle so thresholding doesn't pick up single noisy pixels."""
    # GaussianBlur averages each pixel with its neighbours. ksize must be odd (3, 5, 7...).
    # 0 tells OpenCV to work out the blur strength from ksize.
    return cv2.GaussianBlur(image, (ksize, ksize), 0)


def threshold_mask(image):
    """Brightness-based mask using Otsu's method (no numbers to tune)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Otsu picks the cut-off between "dark" and "bright" automatically.
    # The threshold we pass (0) is ignored when THRESH_OTSU is set.
    # `_` is the convention for "a returned value we don't need" (here, the chosen cut-off).
    _, mask = cv2.threshold(denoise(gray), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Otsu doesn't know whether the object is the bright or the dark side. The object
    # is usually in the middle of the shot, so if the image edges came out white,
    # the background got marked as "keep" - flip it.
    if _border_mean(mask) > 127:
        mask = cv2.bitwise_not(mask)
    return mask


def _border_mean(mask):
    """Average value of the outermost row/column of pixels."""
    # Slicing: mask[0, :] = first row, mask[-1, :] = last row, mask[:, 0] = first column.
    border = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    return border.mean()


def color_mask(image, hsv_lower, hsv_upper):
    """Keep only pixels inside an HSV colour range, e.g. a green part on a grey table."""
    # HSV separates colour (Hue) from brightness (Value), so lighting changes matter less
    # than in BGR. OpenCV hue runs 0-179 (not 0-359); saturation and value run 0-255.
    hsv = cv2.cvtColor(denoise(image), cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array(hsv_lower, np.uint8), np.array(hsv_upper, np.uint8))


def grabcut_mask(image, rect, iterations=5):
    """Separate the object inside `rect` (x, y, w, h) from the background around it."""
    # GrabCut writes its answer into `mask`, and uses the two models as scratch space.
    # They must be these exact shapes/types - that's just what the API expects.
    mask = np.zeros(image.shape[:2], np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(image, mask, tuple(rect), bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_RECT)

    # Every pixel is now one of 4 labels. Keep "definitely" and "probably" foreground.
    # np.where(condition, a, b) picks a where the condition is True, else b.
    keep = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    return np.where(keep, 255, 0).astype(np.uint8)


def clean_mask(mask, ksize=5):
    """Remove white specks (opening) then fill small black holes (closing)."""
    # The kernel is the "brush" shape. An ellipse keeps corners from looking blocky.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def largest_object(mask, min_area_fraction=0.001):
    """Keep only the biggest blob in the mask. Returns (mask, number_of_blobs_found)."""
    # RETR_EXTERNAL = only outer outlines (ignore holes inside objects).
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Ignore blobs smaller than 0.1% of the image - that's leftover noise, not an object.
    # [x for x in items if condition] is a "list comprehension": a filtered copy of the list.
    min_area = min_area_fraction * mask.size
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not contours:
        return None, 0

    # max(..., key=f) returns the item for which f(item) is largest.
    biggest = max(contours, key=cv2.contourArea)
    region = np.zeros_like(mask)
    cv2.drawContours(region, [biggest], -1, 255, thickness=cv2.FILLED)

    # AND with the original mask instead of returning the filled outline, so real holes
    # in the part (which may be defects you want to see) are not painted over.
    return cv2.bitwise_and(mask, region), len(contours)


def _auto_mask(image):
    """Otsu gives a rough outline; GrabCut then refines it using that outline's box."""
    rough, _ = largest_object(clean_mask(threshold_mask(image)))
    if rough is None:
        return None, "otsu"

    # Pad the box by 5% so GrabCut sees a little background on every side.
    height, width = image.shape[:2]
    x, y, w, h = cv2.boundingRect(rough)
    pad = int(0.05 * max(w, h))
    x0, y0 = max(x - pad, 1), max(y - pad, 1)
    x1, y1 = min(x + w + pad, width - 1), min(y + h + pad, height - 1)

    refined, _ = largest_object(clean_mask(grabcut_mask(image, (x0, y0, x1 - x0, y1 - y0))))
    # If GrabCut lost the object, the Otsu result is still better than nothing.
    if refined is None:
        return rough, "otsu"
    return refined, "otsu+grabcut"


def _best_video_frame(path, warmup=30):
    """Background subtraction: learn the empty scene, return the frame where the object is largest.

    Only works with a fixed camera, and the first `warmup` frames should show the
    scene WITHOUT the object, otherwise the object gets learned as background.
    """
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        return None, None

    # MOG2 builds a model of what each background pixel normally looks like.
    # detectShadows marks shadows as grey (127) instead of white, so we can drop them.
    subtractor = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
    best_area, best_frame, best_mask = 0, None, None
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            foreground = subtractor.apply(frame)
            frame_index += 1
            if frame_index <= warmup:
                continue  # still learning the background

            # Keep only pure white (255) - removes the grey shadow pixels.
            _, foreground = cv2.threshold(foreground, 200, 255, cv2.THRESH_BINARY)
            obj, _ = largest_object(clean_mask(foreground))
            if obj is not None and cv2.countNonZero(obj) > best_area:
                best_area, best_frame, best_mask = cv2.countNonZero(obj), frame, obj
    finally:
        capture.release()
    return best_frame, best_mask


def clean_capture(
    path: str,
    method: str = "auto",
    rect: list[int] | None = None,
    hsv_lower: list[int] | None = None,
    hsv_upper: list[int] | None = None,
    output_dir: str = "temp/cleaned",
) -> dict:
    """Remove noise and background from a captured image or video, leaving only the main object.

    Saves a PNG cut-out of the object (transparent background, cropped to the object)
    plus the black-and-white mask, and returns where they are and the object's size.

    Args:
        path: Image (.png/.jpg/...) or video (.mp4/...) file to clean.
        method: How to separate object from background:
            "auto"       - default. Images: brightness threshold refined by GrabCut.
                           Videos: background subtraction.
            "threshold"  - object is much brighter or darker than the background.
            "color"      - object has a distinct colour; needs hsv_lower and hsv_upper.
            "grabcut"    - needs rect, a box [x, y, width, height] around the object.
            "background" - video from a fixed camera that starts with an empty scene.
        rect: [x, y, width, height] box around the object, for method="grabcut".
        hsv_lower: [hue, saturation, value] lower bound for method="color". Hue is 0-179.
        hsv_upper: [hue, saturation, value] upper bound for method="color".
        output_dir: Folder to save results in.

    Returns:
        A dict. On success: ok=True, cutout_path, mask_path, method_used,
        bbox [x, y, width, height], area_px, area_fraction, objects_found.
        On failure: ok=False and an error message explaining what to try instead.
    """
    # The agent reads this return value, so problems are returned as a message
    # it can act on, instead of raising an error that would end its turn.
    if not os.path.isfile(path):
        return {"ok": False, "error": f"File not found: {path}"}

    # os.path.splitext("a/b.png") -> ("a/b", ".png")
    ext = os.path.splitext(path)[1].lower()
    is_video = ext in VIDEO_EXTS
    if not is_video and ext not in IMAGE_EXTS:
        return {"ok": False, "error": f"Unsupported file type: {ext}"}

    objects_found = 1
    if is_video:
        if method not in ("auto", "background"):
            return {"ok": False, "error": "Videos only support method='auto' or 'background'."}
        image, mask = _best_video_frame(path)
        method_used = "background"
        if image is None:
            return {"ok": False, "error": "No moving object found. Is the camera fixed, "
                                          "and does the video start with an empty scene?"}
    else:
        image = cv2.imread(path)
        if image is None:
            return {"ok": False, "error": f"Could not read image: {path}"}

        if method == "auto":
            mask, method_used = _auto_mask(image)
        elif method == "threshold":
            mask, objects_found = largest_object(clean_mask(threshold_mask(image)))
            method_used = "threshold"
        elif method == "color":
            if hsv_lower is None or hsv_upper is None:
                return {"ok": False, "error": "method='color' needs hsv_lower and hsv_upper."}
            mask, objects_found = largest_object(clean_mask(color_mask(image, hsv_lower, hsv_upper)))
            method_used = "color"
        elif method == "grabcut":
            if rect is None or len(rect) != 4:
                return {"ok": False, "error": "method='grabcut' needs rect=[x, y, width, height]."}
            mask, objects_found = largest_object(clean_mask(grabcut_mask(image, rect)))
            method_used = "grabcut"
        else:
            return {"ok": False, "error": f"Unknown method: {method}"}

        if mask is None:
            return {"ok": False, "error": f"No object found with method='{method_used}'. "
                                          "Try 'color' or 'grabcut' instead."}

    # Cut-out: add an alpha (transparency) channel and use the mask as it,
    # so background pixels become see-through, then crop to the object's box.
    x, y, w, h = cv2.boundingRect(mask)
    cutout = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    cutout[:, :, 3] = mask
    cutout = cutout[y:y + h, x:x + w]

    # exist_ok=True means "don't error if the folder is already there".
    os.makedirs(output_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(path))[0]
    cutout_path = os.path.join(output_dir, f"{name}_cutout.png")
    mask_path = os.path.join(output_dir, f"{name}_mask.png")
    cv2.imwrite(cutout_path, cutout)
    cv2.imwrite(mask_path, mask)

    area = cv2.countNonZero(mask)
    # int()/float()/round() turn numpy numbers into plain Python ones so the
    # result can be turned into JSON for the agent.
    return {
        "ok": True,
        "cutout_path": cutout_path,
        "mask_path": mask_path,
        "method_used": method_used,
        "bbox": [int(x), int(y), int(w), int(h)],
        "area_px": int(area),
        "area_fraction": round(float(area / mask.size), 4),
        "objects_found": int(objects_found),
    }


def main():
    """Open the webcam, ask the user which mode to use, and run it."""
    # VideoCapture(0) opens the first camera on the system (1 would be the second, etc.)
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        # `raise` throws an error, stopping the program with this message.
        raise IOError("Cannot open webcam")

    # BUG FIX: the camera is now released in `finally`, so it's freed even if
    # something crashes or you press Ctrl+C.
    try:
        # --- the "decision" step ---
        # input() shows a prompt and returns what the user typed as a string.
        # .strip() removes spaces/newlines from both ends, so " 1 " becomes "1".
        choice = input("Choose mode - (1) Capture Images, (2) Record Video, "
                       "or (3) Clean a saved file: ").strip()

        # Compare to the STRINGS '1' and '2', because input() always returns a string.
        if choice == "1":
            capture_images(camera)
        elif choice == "2":  # elif = "else if"
            record_video(camera)
        elif choice == "3":
            print(clean_capture(input("Path to image or video: ").strip()))
        else:
            print("Invalid choice - please enter 1, 2 or 3.")
    finally:
        camera.release()  # hand the webcam back to the operating system


# Only run main() when this file is executed directly, not when imported.
if __name__ == "__main__":
    main()
