import numpy as np
from argparse import ArgumentParser as ap
import matplotlib.pyplot as plt

def get_min_max(tl):
    tl_min = tl.mean(axis=-1).min(axis=0)
    tl_max = tl.mean(axis=-1).max(axis=0)
    return tl_min, tl_max

if __name__ == '__main__':
    parser = ap()
    cmds = parser.add_subparsers(dest='cmd')
    plot_parser = cmds.add_parser('plot')
    plot_parser.add_argument('inputs', nargs='+')
    plot_parser.add_argument('--alpha', default=0.5, type=float)
    args = parser.parse_args()

    fig, (ax_train, ax_eval) = plt.subplots(2, 1, sharex=True, figsize=(8, 8))

    for f in args.inputs:
        file,label = f.split(':')
        t = np.load(file)

        tl = t['train_losses']
        tl_min,tl_max = get_min_max(tl)

        el = t['eval_losses']
        el_min,el_max = get_min_max(el)

        epochs = np.arange(len(tl_min))

        ax_train.fill_between(epochs, tl_min, tl_max,
            alpha=args.alpha, label=label, linewidth=0.5, edgecolor='black')
        ax_eval.fill_between(epochs, el_min, el_max,
            alpha=args.alpha, label=label, linewidth=0.5, edgecolor='black')

    ax_train.set_ylabel('Train Loss')
    ax_train.legend()

    ax_eval.set_ylabel('Eval Loss')
    ax_eval.set_xlabel('Epoch')
    ax_eval.legend()

    plt.tight_layout()
    plt.show()
    