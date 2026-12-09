"""Draw the worksheet figures from the E1–E3 experiment CSVs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator


STYLES = {'L1': ('#B3543D', 's', '--'), 'L2': ('#215C79', 'o', '-'),
          'Elastic Net': ('#62547F', '^', '-.')}


def read_rows(folder, name):
    with (folder / name).open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def plot_line(ax, rows, x_key, y_key, label):
    color, marker, line = STYLES[label]
    ax.plot([float(row[x_key]) for row in rows], [float(row[y_key]) for row in rows],
            label=label, color=color, marker=marker, ls=line, lw=1.6, ms=4)


def log_axis(ax, ticks):
    ax.set(xscale='log', xlabel='Inverse penalty strength, C')
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))


def save(fig, folder, name):
    fig.savefig(folder / name, dpi=320, bbox_inches='tight', facecolor='white', pad_inches=.08)
    plt.close(fig)


def draw(results, output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.spines.right': False, 'axes.spines.top': False,
                         'axes.titleweight': 'bold', 'axes.linewidth': .65,
                         'axes.labelcolor': '#222222', 'text.color': '#222222'})
    path = read_rows(results, 'E1-path.csv')
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.65), layout='constrained')
    for ax, key, name in zip(axes, ['nonzero', 'validation_auc'],
                             ['A  Feature retention', 'B  Validation discrimination']):
        for label in ('L1', 'L2'):
            plot_line(ax, [row for row in path if row['model'] == label], 'C', key, label)
        ax.set_title(name, loc='left')
        log_axis(ax, [.001, .01, .1, 1, 10, 100])
        ax.grid(axis='y', color='#e2e5e7', lw=.55)
    axes[0].set(ylabel='Nonzero coefficients', ylim=(-1, 33), yticks=[0, 10, 20, 30])
    axes[0].legend(loc='lower right', frameon=False)
    axes[1].set(ylabel='ROC AUC', ylim=(.46, 1.02), yticks=[.5, .6, .7, .8, .9, 1])
    save(fig, output, 'figure-01.png')

    grid = read_rows(results, 'E2-cv-grid.csv')
    fig, ax = plt.subplots(figsize=(6.95, 2.55), layout='constrained')
    for label in STYLES:
        plot_line(ax, [row for row in grid if row['model'] == label], 'C', 'mean_auc', label)
    selected = next(row for row in grid if row['selected'] == '1')
    x, y = float(selected['C']), float(selected['mean_auc'])
    ax.scatter(x, y, s=90, facecolors='none', edgecolors='#222222', lw=1, zorder=5)
    ax.annotate(f'Selected: {y:.4f}', (x, y), xytext=(2, -36), textcoords='offset points',
                ha='center', arrowprops={'arrowstyle': '-', 'color': '#666666', 'lw': .6})
    log_axis(ax, [.01, .1, 1, 10])
    ax.set(ylabel='Mean 5-fold ROC AUC')
    ax.margins(y=.18)
    ax.grid(axis='y', color='#e2e5e7', lw=.55)
    ax.legend(loc='lower right', ncols=3, frameon=False)
    save(fig, output, 'figure-02.png')

    calib = read_rows(results, 'E3-calibration.csv')
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.75), sharex=True, sharey=True, layout='constrained')
    labels = ['Nearly unregularized', 'L2 C=1', 'L2 C=0.01']
    for ax, label, title in zip(axes, labels, ['A  Near-unpenalized', 'B  L2, C = 1', 'C  L2, C = 0.01']):
        rows = [row for row in calib if row['model'] == label and int(row['n'])]
        ax.plot([0, 1], [0, 1], ls='--', color='#929aa1', lw=.85)
        plot_line(ax, rows, 'mean_probability', 'observed_fraction', 'L2')
        for row in rows:
            x, y = float(row['mean_probability']), float(row['observed_fraction'])
            offset_x = -5 if x > .80 or y > .86 else 4
            offset_y = -15 if y > .86 else 5
            ax.annotate(f"n={row['n']}", (x, y), xytext=(offset_x, offset_y), textcoords='offset points',
                        fontsize=7.4, ha='right' if offset_x < 0 else 'left')
        ax.set(xlim=(-.055, 1.055), ylim=(-.065, 1.065), aspect='equal',
               xlabel='Mean predicted probability')
        ax.xaxis.set_major_locator(MultipleLocator(.25))
        ax.yaxis.set_major_locator(MultipleLocator(.25))
        ax.set_title(title, loc='left', fontsize=9)
    axes[0].set_ylabel('Observed malignant fraction')
    save(fig, output, 'figure-03.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    draw(args.results, args.output)
