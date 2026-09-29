# vision.py
# Opens the webcam and lets the user either save a burst of still images
# or record a video until they press 'q'.

import cv2  # OpenCV: camera access, image saving, video writing, on-screen windows

# These are planned for later image analysis and aren't used yet:
# import numpy as np   # cv2 images ARE numpy arrays; needed for array ops, masks, contour math
# import json          # for the final structured JSON payload
# import math          # for angle/aspect-ratio/irregularity calculations
# import time          # timestamps for the JSON payload, or FPS/frame-rate control on the webcam loop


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
        choice = input("Choose mode - (1) Capture Images or (2) Record Video: ").strip()

        # Compare to the STRINGS '1' and '2', because input() always returns a string.
        if choice == "1":
            capture_images(camera)
        elif choice == "2":  # elif = "else if"
            record_video(camera)
        else:
            print("Invalid choice - please enter 1 or 2.")
    finally:
        camera.release()  # hand the webcam back to the operating system


# Only run main() when this file is executed directly, not when imported.
if __name__ == "__main__":
    main()
