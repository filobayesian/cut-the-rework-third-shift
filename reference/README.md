# The Round A comparison

The frozen predictor, fitted model, vocabulary and training code are from [Filippo Gombac’s Second Shift](https://github.com/filobayesian/cut-the-rework-second-shift/tree/42189c7fa291b0ba3045138340df8cd524636ef6). The input was the Round A handoff archive `Second-Shift-42189c7.zip`, SHA-256 `d50c81dde088337ac979eb64f312a25bb337cedf68710ce108a34e42fa471842`. This is a byte-for-byte subset of its files. The archive, predictions, demo and unrelated release material are omitted.

The [file manifest](sha256.txt) covers the entire frozen directory. The runner checks it before each comparison. It starts a separate Python interpreter for each version, refits on matching training companies, and checks that every all-training fit reproduces its shipped model. It excludes exactly the same companies on both sides of each holdout.

The predictor in this folder is never called by Third Shift at inference. The two versions share only the input data and evaluation protocol. See the [original notice](second_shift/NOTICE) and [licence](second_shift/LICENSE).

Two instruction rewrite sets in [the experiments](../experiments/rewrites.json) came from the author’s earlier Round A research scripts. These are evaluation fixtures. They are outside the frozen reference and are never given to either predictor as a dictionary.
