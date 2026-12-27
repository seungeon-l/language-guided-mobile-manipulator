"""Run the fine-tuned model on saved robot frames and recover each cube's 3D position. No robot needed.

    python3 examples/detect_cubes.py                 # the images in examples/images
    python3 examples/detect_cubes.py photo.jpg       # your own 640x360 frames from the robot camera

Annotated copies are written to examples/output/.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
MIN_CONF = 0.5
HALF = 0.015                    # m: half the edge of the 3 cm cube
TOP_FACE = np.array([[-HALF, HALF, 0], [HALF, HALF, 0], [HALF, -HALF, 0], [-HALF, -HALF, 0]], np.float32)

# Calibration of the robot's wrist camera at 640x360
K = np.array([[355.975, 0, 315.596], [0, 356.932, 182.706], [0, 0, 1]])
DIST = np.array([0.005, -0.212, 0.0, -0.002, 0.437])


def annotate(model, path: Path, out: Path):
    img = cv2.imread(str(path))
    if img is None:
        sys.exit(f'cannot read {path}')
    result = model(img, conf=MIN_CONF, verbose=False)[0]
    print(path.name)
    for box, cls, conf, corners in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.tolist(),
                                       result.boxes.conf.tolist(), result.keypoints.xy.cpu().numpy()):
        name = model.names[int(cls)]
        x1, y1, x2, y2 = map(int, box)
        line = f'  {name:11s} {conf:.2f}'
        if 'Cube' in name:                       # hole and red button are box-only classes
            ok, rvec, tvec = cv2.solvePnP(TOP_FACE, corners.astype(np.float32), K, DIST,
                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                x, y, z = tvec.ravel() * 100
                line += f'  camera frame: x {x:+.1f}  y {y:+.1f}  z {z:.1f} cm'
                cv2.drawFrameAxes(img, K, DIST, rvec, tvec, 0.02, 3)
            for u, v in corners:
                cv2.circle(img, (int(u), int(v)), 5, (255, 255, 255), -1)
                cv2.circle(img, (int(u), int(v)), 5, (40, 40, 40), 1)
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 2)
        cv2.putText(img, f'{name} {conf:.2f}', (x1, max(y1 - 10, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 0, 255), 2, cv2.LINE_AA)
        print(line)
    cv2.imwrite(str(out / path.name), img)


def main():
    model = YOLO(HERE.parent / 'models' / 'cube_pose.pt')
    out = HERE / 'output'
    out.mkdir(exist_ok=True)
    for path in [Path(p) for p in sys.argv[1:]] or sorted((HERE / 'images').glob('*.jpg')):
        annotate(model, path, out)
    print(f'saved to {out}')


if __name__ == '__main__':
    main()
