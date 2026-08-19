rule extract_losses:
    input: "{type}/training_results_0_{id}.pt"
    output: "{type}/losses_{id}.npz"
    run:
        import numpy as np
        from torch import load as tload
        t = tload(input[0])

        epochs = t['epochs']
        train_losses = np.array([t['epochs'][k]['train_losses'] for k in epochs])
        eval_losses = np.array([t['epochs'][k]['eval_losses'] for k in epochs])
        print(train_losses.shape, eval_losses.shape)

        np.savez(output[0], train_losses=train_losses, eval_losses=eval_losses)

rule bundle_losses:
    run:
        import numpy as np
        loss_files = [np.load(i) for i in input]

        train_losses = [lf['train_losses'] for lf in loss_files]
        eval_losses = [lf['eval_losses'] for lf in loss_files]

        min_epochs = min([len(tl) for tl in train_losses])
        train_losses = [tl[:min_epochs] for tl in train_losses]
        eval_losses = [tl[:min_epochs] for tl in eval_losses]
        np.savez(output[0], train_losses=train_losses, eval_losses=eval_losses)

use rule bundle_losses as test_bundle with:
    input:
        '{type}/losses_1770.npz',
        '{type}/losses_1771.npz',
    output:
        '{type}/test_losses.npz'

def get_losses(w):
    from glob import glob
    ids = [f.strip('.pt').split('_')[-1] for f in glob(f'{w.type}/training_results*.pt')]

    return [f'{w.type}/losses_{id}.npz' for id in ids]

use rule bundle_losses as list_bundle with:
    input: get_losses
    output:
        '{type}/aggregate_losses.npz'
