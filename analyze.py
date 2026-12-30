from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path('results')
# Use about five positions per second to reduce frame-to-frame jitter.
STEP = 6
STILL_SPEED = 10  # pixels per second, an operational cutoff rather than a behavior label


def movement(track, method):
    sample = track.iloc[::STEP].copy()
    x = sample[method + '_x']
    y = sample[method + '_y']
    dt = sample.seconds.diff()
    distance = np.hypot(x.diff(), y.diff())
    speed = distance / dt
    good = speed.notna()
    observed = dt[good].sum()
    return sample.seconds, speed, {
        'method': method,
        'frames_detected': int(track[method + '_x'].notna().sum()),
        'frames_total': len(track),
        'observed_seconds': observed,
        'distance_px': distance.sum(),
        'mean_speed_px_s': distance.sum() / observed if observed else np.nan,
        'low_movement_pct': 100 * dt[good & (speed < STILL_SPEED)].sum() / observed if observed else np.nan,
    }


def main():
    track = pd.read_csv(RESULTS / 'tracks.csv')
    evaluation = pd.read_csv(RESULTS / 'evaluation.csv')
    metrics = []
    move = []
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    colors = {'threshold': '#336699', 'background': '#ca7734'}
    for method in colors:
        group = evaluation[evaluation.method == method]
        error = group.error_px
        metrics.append({'method': method, 'images': len(group),
                        'detected': int(error.notna().sum()),
                        'median_error_px': error.median(),
                        'mean_error_px': error.mean(),
                        'within_20px_pct': 100 * (error <= 20).mean()})
        time, speed, stats = movement(track, method)
        move.append(stats)
        axis = axes[0, 0] if method == 'threshold' else axes[0, 1]
        axis.plot(track[method + '_x'], track[method + '_y'], lw=.7,
                  color=colors[method], alpha=.8)
        axis.set(xlim=(0, 640), ylim=(480, 0), aspect='equal',
                 title=method.title() + ' trajectory', xlabel='x (px)', ylabel='y (px)')
        axes[1, 0].plot(time, speed, label=method, lw=.8, color=colors[method])
        sorted_errors = np.sort(error.dropna())
        axes[1, 1].plot(sorted_errors, np.arange(1, len(sorted_errors) + 1) / len(group),
                        marker='.', label=method, color=colors[method])
    axes[1, 0].axhline(STILL_SPEED, color='gray', ls='--', lw=.8)
    axes[1, 0].set(title='Movement speed (sampled at 5 Hz)', xlabel='Time (s)', ylabel='Speed (px/s)')
    axes[1, 1].set(title='Error on separate labeled images', xlabel='Error (px)',
                   ylabel='Fraction of all images', ylim=(0, 1.03))
    for axis in axes[1]:
        axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / 'analysis.png', dpi=150)
    plt.close(fig)
    pd.DataFrame(metrics).to_csv(RESULTS / 'accuracy.csv', index=False)
    pd.DataFrame(move).to_csv(RESULTS / 'movement.csv', index=False)
    print(pd.DataFrame(metrics).to_string(index=False))
    print(pd.DataFrame(move).to_string(index=False))


if __name__ == '__main__':
    main()
