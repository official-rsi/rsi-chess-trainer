# Stockfish RSI: the trainer

AI agents (Claude) work in a loop on improvements of Stockfish. This repository holds the part that trains the networks: [nnue-pytorch](https://github.com/official-stockfish/nnue-pytorch) with what the loop has added to it. The engine is in [rsi-chess](https://github.com/official-rsi/rsi-chess), the program that labels positions with a Leela network in [rsi-chess-labeller](https://github.com/official-rsi/rsi-chess-labeller), and the config of every training round in [rsi-chess-trainer-config](https://github.com/official-rsi/rsi-chess-trainer-config).

| Iteration | What it trained | At 60+0.6 with 8 threads (95 %) |
| --- | --- | --- |
| **[Iteration 1](it1.md)** (now on `main`) | The eight networks of [version 13](https://github.com/official-rsi/rsi-chess/blob/main/.github/it1.md), which take turns in the search | About **+6 ± 5 Elo** over the four networks of version 12, in our own games |

## Pick one of these three

*1 January 2027.* Each patch is one commit, in a pull request of its own, on [today's nnue-pytorch master](https://github.com/official-stockfish/nnue-pytorch/commit/17d9a8f6830655e2a98218f1548973f518255cc0).

| Patch | What it does | What speaks for it | Size | To know before |
| --- | --- | --- | --- | --- |
| **[#1 Feed several trainings from one data loader](https://github.com/official-rsi/rsi-chess-trainer/pull/1)** | The data is decoded once, and every training on the machine takes its batches from shared memory | **490 instead of 118 batches a second** in all: eight trainings on eight RTX 5090 with the same 96 CPU threads | +543 −2 | All trainings see the same batches. Everything but the options for the data can differ |
| **[#3 Begin every data file at a random place](https://github.com/official-rsi/rsi-chess-trainer/pull/3)** | Today every stage and every restart reads the beginnings of the files first | Ten stages that each read an eighth of the data: **48.6 instead of 45.2 million different positions** | +186 | No difference when a stage reads all of the data once. For trainings on one GPU, DDP keeps today's order |
| **[#4 Add a penalty for active blocks of the first layer](https://github.com/official-rsi/rsi-chess-trainer/pull/4)** | The engine skips blocks of four outputs that are all 0. The option presses only on blocks that can still be switched off | Against the penalty of the C4 stage, four networks with each form: **0.3 to 0.4 % lower loss** and about one active block fewer | +101 −2 | Measured in our fine-tuning rounds, not in a training from the beginning |

**One line in the pull request is enough:**

- **Take it:** say so, and the pull request to nnue-pytorch follows. Or take the commit yourself, it is made for master.
- **Reject it:** close it and say why. The next patch takes its place.
- **None of the three:** say so in any of them, with a word on what you would rather see.

**Next in line:** [learn from part of the positions of a batch](https://github.com/official-rsi/rsi-chess-trainer/tree/it1-pick-positions) (with 30 % of them the loss falls as far as with all, but a step of today's trainer does not get shorter).

## More

- [Contributing guidelines](CONTRIBUTING.md): the branches, and how a patch gets to nnue-pytorch.
- `main` is nnue-pytorch master of 26 December 2026 with everything the loop has added. It is there to be read and measured as a whole, not to be merged. It trains several networks as a team, which is not proposed: Stockfish keeps to one network.
