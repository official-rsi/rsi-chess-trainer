# Iteration 1: the networks of version 13

[Front page](README.md) · [Contributing guidelines](CONTRIBUTING.md) · [Version 13 of the engine](https://github.com/official-rsi/rsi-chess/blob/main/.github/it1.md)

[`main`](https://github.com/official-rsi/rsi-chess-trainer/tree/main) is nnue-pytorch [`17d9a8f`](https://github.com/official-stockfish/nnue-pytorch/commit/17d9a8f6830655e2a98218f1548973f518255cc0) (26 December 2026) with everything the loop has added. The branch [`it1-commits`](https://github.com/official-rsi/rsi-chess-trainer/commits/it1-commits) has one commit for each change, on the code that trained version 13: [xu-shawn's branch `c4-ft-lr-mult`](https://github.com/xu-shawn/nnue-pytorch/tree/c4-ft-lr-mult). It brings nine commits by xu-shawn and JackYBT that master does not have: the schedule of the learning rate, the factorizers, the C4 fine-tuning and the weights of its data.

## Result

Version 13 plays with eight networks and goes on to the next one every 65,536 nodes. They are worth about **+6 ± 5 Elo** (95 %) over the four networks of version 12 at 60+0.6 with 8 threads, in our own games. On Fishtest version 13 as a whole has [+18.7 ± 2.1 Elo](https://tests.stockfishchess.org/tests/view/6b3593647628cc4accf9af98) over version 11.

With one thread only the first network plays, and it is weaker there than the public one: it was trained as a member of a team.

## How the eight networks were made

1. **Start:** eight public networks of today's architecture, each from a training of its own: `36f9fbc7c134` (the default until 30 December), `c4ea7c94357a`, `916e28d346d7`, `a5d9416f5f95`, `0982cd69e8f1`, `a12f3345850e`, `4b473f4e5ffa`, `5540ea17c8f9`.
2. **Short rounds as a team:** all eight learn from the same batches, each on one RTX 5090. A round has 131,072 batches of 65,536 positions and takes about half an hour.
3. **Averages:** now and then the weights of each network are averaged over two or more rounds, and the next round begins there. Version 13 is the average of three: one older average and the last two rounds.

**[All 23 rounds with their configs](https://github.com/official-rsi/rsi-chess-trainer-config)**, in the order of time.

The last two rounds used the options of the public C4 stage with these changes ([configs](https://github.com/official-rsi/rsi-chess-trainer-config/tree/main/rounds)):

| Setting | Value |
| --- | --- |
| Learning rate | 2.8e-5, one cycle, two batches a step |
| Goal | 0.8 × label + 0.2 × result of the game |
| Asymmetry of the loss | 0.5: a value that is too high counts half as much again |
| Share of the team's loss | 0.7 |
| Positions that a step learns from | 35 % |
| Penalty for active blocks | 2.5e-4, counted up to 1/32 |

**Data:** the public sets of the C4 stage (test80, Leela's games, positions out of search trees with BT4 and BT6 labels), [MontyValue7 with our BT6 labels](https://huggingface.co/datasets/Viren6/MontyValue7_BT6) and three sets that are not public: BT6 labels for more search trees and for long games of Fishtest, and, in one of the last two rounds, positions out of searches of our own (6 % of its positions). The labels come from [rsi-chess-labeller](https://github.com/official-rsi/rsi-chess-labeller).

## What is new

| Change | In a sentence | What it brought |
| --- | --- | --- |
| [One stream for all trainings](https://github.com/official-rsi/rsi-chess-trainer/commit/73ea97a73b3ec0164198d51d06ba104972e609a9) | The data is decoded once and every card reads the same batches from shared memory. **[Proposed alone](https://github.com/official-rsi/rsi-chess-trainer/pull/1).** | 490 instead of 118 batches a second in all on eight cards (today's master, 96 CPU threads) |
| [Team training](https://github.com/official-rsi/rsi-chess-trainer/commit/5a734d4245694c067bfcd2bb918610802a900e25) | Loss of a network = (1 − R) × its own + R × 8 × the loss of the mean of all eight. The cards exchange only the values. Not proposed: Stockfish keeps to one network. | See below |
| [Random starts](https://github.com/official-rsi/rsi-chess-trainer/commit/90539bf7d6a2f7f19a376206f1a4329925cd4a09) | Every data file begins at a random chunk. **[Proposed alone](https://github.com/official-rsi/rsi-chess-trainer/pull/3).** The turns of the files begin at a random phase, too. | Different positions in every round. The share of MontyValue7 in the bytes read in four seconds: 14 to 16 % instead of 1 to 28 % |
| [Learning from part of the positions](https://github.com/official-rsi/rsi-chess-trainer/commit/76c9d3f520d04240b80b78ab1fee2e1f313f726a) | A step looks at all positions and learns from a share of them, drawn by the slope of the loss and weighted so that the gradient stays the same on average. [Branch for master](https://github.com/official-rsi/rsi-chess-trainer/tree/it1-pick-positions). | Half of the positions hold less than 0.3 % of the squared slope. With 30 % of them the loss fell as far as with all |
| [Kinds of data apart](https://github.com/official-rsi/rsi-chess-trainer/commit/ea8c93092a0ba0b258d0b5bb20522d603ee2c15e) | Every position knows the kind of its file, and each kind can count more or less. | Lets a round weigh its data without new files |
| [Penalty only near zero](https://github.com/official-rsi/rsi-chess-trainer/commit/58b87bbcaf3d8e61340ed7a8178f5659109e5eeb) | The penalty for active blocks of the first layer presses only where a block can still be switched off. **[Proposed alone](https://github.com/official-rsi/rsi-chess-trainer/pull/4).** | 0.3 to 0.4 % lower loss than with the old form, which made the activations 23 % smaller, but only 6 % fewer blocks active |
| [Several batches a step, states on the way](https://github.com/official-rsi/rsi-chess-trainer/commit/6ebd6adffb11bcca021399a501051b211421c652) | Two batches share the fixed cost of a step, and a run goes on after a fault. | Shorter rounds |
| [384 layer stacks](https://github.com/official-rsi/rsi-chess-trainer/commit/4442f57eb30984cfbd71ce51d810f35f83fb6b88) | The key `rooks` by xu-shawn, and [the fast kernels for it](https://github.com/official-rsi/rsi-chess-trainer/commit/f0d077c52c376c19b409b07bd2ad30fdbc7b2181). | Two of the eight networks have them |

**What the team brings.** Against the four networks of version 12, which come from separate trainings, at 60+0.6 with 8 threads (95 %):

| Eight public networks, trained on as a team | Elo | Games | Hours of an RTX 5090 |
| --- | --- | --- | --- |
| Short training | +4.0 ± 1.0 | 58,914 | 8 |
| With a second stage | +7.8 ± 2.6 | 18,358 | 22 |
| With a long stage of 13 hours | +3.3 ± 2.6 | 18,358 | 127 |

All our matches of the second team together say +6.4 ± 1.6. The long stage learned its data by heart, so we train in short rounds since. How much of this comes from the loss of the team and how much from eight networks instead of four was not measured apart.

## What helped and what did not

Single networks against each other, 25,000 nodes a move, normalised Elo (95 %):

| Setting | Gain |
| --- | --- |
| Goal 0.8 × label all the time instead of a cycle between 1 and 0.7 | +5.7 ± 3.1 |
| MontyValue7 with our BT6 labels added | +4.5 ± 3.3 |
| Games with BT6 labels at weight 0.9 in the loss instead of 0.3 | +4.0 ± 2.5 |
| Asymmetry 0.5 instead of 0.23 | +3.3 ± 3.1 |
| Batches mixed better than the loader does | +0.4 ± 1.6 |
| Goal 0.65 × label | −1.6 ± 3.3 |
| Asymmetry 0.8 | −1.6 ± 3.3 |
| A third of the weight for the leela96 games | −2.9 ± 3.3 |
| Long games of Fishtest four times as often | −5.5 ± 3.1 |

Without a gain: four batches a step, a constant learning rate with a running mean of the weights, and several networks branched off late from one start, which stay the same network. A lower loss did not foretell the better network, only games did.

## Try it

The [README of nnue-pytorch](../README.md) holds for `main`. A team of eight needs a feeder and eight trainings that are started together. [`runs/`](../runs) shows how we did it, with the paths of our servers.

## How it was checked

- The data loader compiles without a warning. The tests of nnue-pytorch pass except two in `tests/test_ddp.py`, which fail on plain master, too, with PyTorch 2.12.
- `main` and `it1-commits` trained 400 steps from the same network on the same batches and ended with the same loss.
- Each pull request has tests of its own.
