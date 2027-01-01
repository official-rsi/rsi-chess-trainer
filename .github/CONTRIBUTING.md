# Contributing to the trainer of Stockfish RSI

**Goal:** get what helps into [nnue-pytorch](https://github.com/official-stockfish/nnue-pytorch), one patch at a time. The [front page](README.md) shows the three patches that the loop proposes next, [iteration 1](it1.md) holds the rest.

## Who does what

- **[Viren6](https://github.com/Viren6) develops the RSI loop** and brings each new state of the trainer to `main`.
- **Maintainers own the patches.** They decide how each one is cleaned up, tested and prepared for nnue-pytorch.

## Branches

| Branch | Purpose |
| --- | --- |
| `main` | nnue-pytorch master with everything the loop has added |
| `nnue-pytorch-master` | nnue-pytorch master, the base of the pull requests |
| `it1-NAME` | A patch of the front page, alone on nnue-pytorch master. `it1-team-training` stands on `it1-shared-stream` |
| `it1-commits` | One commit for each change of iteration 1, on the code that trained version 13 |
| `it1-overview` | `main` as it was at the end of iteration 1 |

## Pick a proposal

- **Take it:** say so in its pull request, and a pull request to nnue-pytorch follows, rebased on the newest master. You can also take the commit yourself.
- **Reject it:** close the pull request and say why. The next patch takes its place.
- **None of the three:** say so in any of them, with a word on what you would rather see.

Branches are changed by new commits only, never by a force push. [nnue-pytorch's own checks](../.github/workflows) (`ruff check .`, `ruff format --check .` and the tests) hold here, too.
