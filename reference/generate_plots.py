"""
Generate figures for the project report

Usage: python3 generate_plots.py
"""

import os
import matplotlib.pyplot as plt


def win_line():
    # win rate vs search depth from the 100-game test runs
    depths = [2, 5, 10]
    win_rates = [95, 97, 100]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(depths, win_rates, marker='o', linewidth=2, markersize=8, color='#3b72eb')

    for d, w in zip(depths, win_rates):
        ax.annotate(f'{w}%', (d, w), textcoords="offset points",
                    xytext=(0, 12), ha='center', fontsize=11)

    ax.set_xlabel('Search Depth', fontsize=12)
    ax.set_ylabel('AI Win Rate (%)', fontsize=12)
    ax.set_title('AI Win Rate vs Search Depth', fontsize=13)
    ax.set_xticks(depths)
    ax.set_ylim(93, 101)
    ax.set_xlim(0, 12)

    fig.tight_layout()
    fig.savefig('win_line.png', dpi=150)
    print(f'Saved win_line.png')
    plt.close(fig)


def time_diff():
    # 100-game runtimes + projected minimax d10
    labels = [
        'Alpha-Beta\n(depth 2)',
        'Minimax\n(depth 2)',
        'Alpha-Beta\n(depth 5)',
        'Minimax\n(depth 5)',
        'Alpha-Beta\n(depth 10)',
        'Minimax\n(depth 10,\nprojected)',
    ]
    times = [0.1, 0.1, 1.8, 7.8, 219.3, 11107]
    ab_color = "#3b72eb"
    mm_color = "#f0bb77"
    colors = [ab_color, mm_color, ab_color, mm_color, ab_color, mm_color]
    hatches = ['', '', '', '', '', '//']

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, times, color=colors, edgecolor='#1e293b', linewidth=0.8)

    for bar, h in zip(bars, hatches):
        bar.set_hatch(h)

    ax.set_yscale('log')

    bar_labels = ['0.1s', '0.1s', '1.8s', '7.8s', '3.7 min', '~3.1 hrs']
    for bar, label in zip(bars, bar_labels):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height * 1.3,
                label, ha='center', va='bottom', fontsize=10)

    ax.set_ylabel('Total Time (s) (log scale)', fontsize=12)
    ax.set_title('100-Game Runtime Comparison', fontsize=13)

    ax.set_yticks([0.1, 1, 10, 100, 1000, 10000, 100000])
    ax.set_yticklabels(['0.1', '1', '10', '100', '1,000', '10,000', '100,000'])
    ax.set_ylim(0.05, 50000)

    fig.tight_layout()
    fig.savefig('time_diff.png', dpi=150)
    print(f'Saved time_diff.png')
    plt.close(fig)


def main():
    win_line()
    time_diff()
    print('Done.')

main()
