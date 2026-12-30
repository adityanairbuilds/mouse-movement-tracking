import csv
from pathlib import Path

import cv2
import numpy as np

DATA = Path('data')
RESULTS = Path('results')
# Keep the arena floor and leave out the dark camera border.
X1, Y1, X2, Y2 = 18, 45, 622, 460
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))


def read_background(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f'Cannot open {video_path}')
    samples = []
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for index in np.linspace(0, count - 1, 41, dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if ok:
            samples.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()
    if not samples:
        raise ValueError('Could not read background frames')
    return np.median(samples, axis=0).astype(np.uint8)


def locate(gray, background, method):
    crop = gray[Y1:Y2, X1:X2]
    if method == 'threshold':
        mask = cv2.inRange(crop, 0, 65)
    else:
        diff = cv2.subtract(background[Y1:Y2, X1:X2], crop)
        mask = cv2.inRange(diff, 45, 255)
    # Opening removes thin lines like the tail and small dark specks.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    candidates = [i for i in range(1, n)
                  if 400 <= stats[i, cv2.CC_STAT_AREA] <= 20000]
    if not candidates:
        return None
    i = max(candidates, key=lambda j: stats[j, cv2.CC_STAT_AREA])
    x, y = centers[i]
    return float(x + X1), float(y + Y1)


def track_video(background):
    cap = cv2.VideoCapture(str(DATA / 'mouse.mp4'))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError('Invalid video frame rate')
    writer = cv2.VideoWriter(str(RESULTS / 'tracked.mp4'),
                             cv2.VideoWriter_fourcc(*'mp4v'), fps, (640, 480))
    if not writer.isOpened():
        cap.release()
        raise ValueError('Could not create the tracked video')
    rows = []
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            row = {'frame': index, 'seconds': index / fps}
            for method, color in [('threshold', (255, 200, 0)), ('background', (40, 200, 255))]:
                point = locate(gray, background, method)
                row[method + '_x'], row[method + '_y'] = point or (None, None)
                if point:
                    x, y = map(round, point)
                    cv2.circle(frame, (x, y), 7, color, 2)
            cv2.putText(frame, 'Cyan: threshold   Yellow: background', (22, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(frame)
            rows.append(row)
            index += 1
    finally:
        cap.release()
        writer.release()
    write_rows(RESULTS / 'tracks.csv', rows)


def write_rows(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(background):
    # The second recording has ear and tail-base labels, not exact body centers.
    # Their midpoint is an approximate torso reference.
    rows = []
    with (DATA / 'labels.csv').open(newline='') as file:
        reader = csv.reader(file)
        for _ in range(3):
            next(reader)
        for line in reader:
            image = DATA / 'frames' / Path(line[0]).name
            if not image.exists():
                continue
            sx, sy, lx, ly, rx, ry, tx, ty = map(float, line[1:9])
            ref_x = ((lx + rx) / 2 + tx) / 2
            ref_y = ((ly + ry) / 2 + ty) / 2
            gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
            for method in ['threshold', 'background']:
                point = locate(gray, background, method)
                x, y = point or (None, None)
                error = np.hypot(x - ref_x, y - ref_y) if point else None
                rows.append({'image': image.name, 'method': method,
                             'reference_x': ref_x, 'reference_y': ref_y,
                             'x': x, 'y': y, 'error_px': error})
    if len(rows) != 58:
        raise ValueError('Expected 29 annotated images. Run download_data.py first.')
    write_rows(RESULTS / 'evaluation.csv', rows)


if __name__ == '__main__':
    RESULTS.mkdir(exist_ok=True)
    background = read_background(DATA / 'mouse.mp4')
    track_video(background)
    evaluate(background)
