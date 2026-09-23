import cv2
import numpy as np      # cv2 images ARE numpy arrays; needed for array ops, masks, contour math
import json              # for the final structured JSON payload
import math              # for angle/aspect-ratio/irregularity calculations
import time               # timestamps for the JSON payload, or FPS/frame-rate control on the webcam loop

def capture_images(camera, num_frames=10):
    for i in range(num_frames):
        return_value, image = camera.read()
        if not return_value:
            print(f"Frame {i} failed to capture, skipping")
            continue
        cv2.imwrite(f'opencv{i}.png', image)
    print(f"Saved {num_frames} images.")


def record_video(camera, filename='output.mp4', fps=20.0):
    frame_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, fps, (frame_width, frame_height))

    print("Recording... press 'q' to stop.")
    while True:
        ret, frame = camera.read()
        if not ret:
            break

        out.write(frame)
        cv2.imshow('Recording (press q to stop)', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    out.release()
    cv2.destroyAllWindows()
    print(f"Video saved as {filename}")

def main():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise IOError("Cannot open webcam")

    # --- the "decision" step ---
    choice = input("Choose mode — (1) Capture Images or (2) Record Video: ").strip()

    if choice == '1':
        capture_images(camera)
    elif choice == '2':
        record_video(camera)
    else:
        print("Invalid choice — please enter 1 or 2.")

    camera.release()


if __name__ == '__main__':
    main()