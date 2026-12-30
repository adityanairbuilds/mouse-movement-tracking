from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlretrieve

BASE = ('https://raw.githubusercontent.com/DeepLabCut/DeepLabCut/66936716fef676fbc93fc75f801932819d675926/'
        'examples/openfield-Pranav-2018-10-30/')
LABELS = 'labeled-data/m4s1/'


def download(item):
    source, destination = item
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temp = destination.with_suffix(destination.suffix + '.part')
        urlretrieve(BASE + source, temp)
        temp.replace(destination)
    print(destination)


if __name__ == '__main__':
    files = [
        ('videos/m3v1mp4.mp4', Path('data/mouse.mp4')),
        (LABELS + 'CollectedData_Pranav.csv', Path('data/labels.csv'))
    ]
    for i in range(0, 116, 4):
        name = f'img{i:04d}.png'
        files.append((LABELS + name, Path('data/frames') / name))
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download, files))
