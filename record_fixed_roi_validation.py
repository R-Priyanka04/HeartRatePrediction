
import cv2
import mediapipe as mp
import pandas as pd
import numpy as np
import time

OUTPUT = "fixed_roi_validation.csv"
DURATION = 60

reference = input("Enter your simultaneous oximeter BPM reading: ").strip()
reference = float(reference) if reference else np.nan

mp_face_mesh = mp.solutions.face_mesh

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open camera. Check camera permissions.")

rows = []
fixed_width = None
fixed_height = None
start_time = time.monotonic()

landmark_ids = [33, 133, 159, 145, 362, 263, 386, 374]


def get_rgb(frame, x, y, w, h):
    height, width = frame.shape[:2]

    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(width, int(x + w))
    y2 = min(height, int(y + h))

    if x2 <= x1 or y2 <= y1:
        return None

    roi = frame[y1:y2, x1:x2]
    b, g, r = np.mean(roi, axis=(0, 1))

    return float(r), float(g), float(b)


print("\nRecording starts. Keep your face steady.")
print("Press Q to stop early.\n")

try:
    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        while time.monotonic() - start_time < DURATION:
            success, frame = cap.read()

            if not success:
                continue

            elapsed = time.monotonic() - start_time

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)

            if results.multi_face_landmarks:
                face = results.multi_face_landmarks[0]
                height, width = frame.shape[:2]

                points = [
                    (
                        int(face.landmark[i].x * width),
                        int(face.landmark[i].y * height)
                    )
                    for i in landmark_ids
                ]

                xs = [p[0] for p in points]
                ys = [p[1] for p in points]

                ex = min(xs)
                ey = min(ys)
                ew = max(xs) - ex
                eh = max(ys) - ey

                # Dynamic ROI
                dw = max(int(ew * 1.15), 50)
                dh = max(int(eh * 2.0), 24)
                gap = max(int(eh * 0.6), 12)

                dx = int(ex + ew / 2 - dw / 2)
                dy = int(ey - dh - gap)

                # Freeze initial dimensions for fixed-size ROI
                if fixed_width is None:
                    fixed_width = dw
                    fixed_height = dh

                fw = fixed_width
                fh = fixed_height

                # Fixed-size ROI follows eye centre
                fx = int(ex + ew / 2 - fw / 2)
                fy = int(ey - fh - gap)

                dynamic_rgb = get_rgb(frame, dx, dy, dw, dh)
                fixed_rgb = get_rgb(frame, fx, fy, fw, fh)

                if dynamic_rgb is not None and fixed_rgb is not None:
                    rows.append({
                        "time_seconds": elapsed,
                        "dynamic_red": dynamic_rgb[0],
                        "dynamic_green": dynamic_rgb[1],
                        "dynamic_blue": dynamic_rgb[2],
                        "fixed_red": fixed_rgb[0],
                        "fixed_green": fixed_rgb[1],
                        "fixed_blue": fixed_rgb[2],
                        "dynamic_x": dx,
                        "dynamic_y": dy,
                        "dynamic_width": dw,
                        "dynamic_height": dh,
                        "fixed_x": fx,
                        "fixed_y": fy,
                        "fixed_width": fw,
                        "fixed_height": fh,
                        "eye_width": ew,
                        "eye_height": eh,
                        "reference_bpm": reference
                    })

                # Draw both ROIs
                cv2.rectangle(
                    frame, (dx, dy), (dx + dw, dy + dh),
                    (0, 255, 0), 2
                )
                cv2.rectangle(
                    frame, (fx, fy), (fx + fw, fy + fh),
                    (255, 0, 0), 2
                )

            cv2.putText(
                frame, f"Recording: {int(elapsed)} / {DURATION}s",
                (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 255), 2
            )

            cv2.imshow("ROI Validation - Green: Dynamic | Blue: Fixed", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

if rows:
    pd.DataFrame(rows).to_csv(OUTPUT, index=False)
    print(f"\nSaved {len(rows)} samples to {OUTPUT}")
    print(f"Reference BPM: {reference}")
else:
    print("No valid face samples recorded.")

