# The runs behind version 13's networks

These are the scripts as they ran, with the paths of our servers. The same ideas as small patches for today's trainer are the branches `it1-...` of this repository.

| File | What it does |
|---|---|
| `run5.py` | Starts one stream and eight trainings from a plan, watches them and goes on after a fault |
| `feed4.py` | The stream: one loader for all trainings, batches mixed from 32 batches of the loader |
| `stage.sh` | One training on one card with the options in `c4.opts` |
| `plan_n35.txt`, `plan_n36.txt` | The last two rounds |
| `out.sh` | Writes the finished network, options in `c4.conv` |
| `average.py` | The average of several networks, weight by weight |

Version 13's eight networks are the averages of three rounds: an earlier one (`g5`), `n35` and `n36`. Part of the data is not public: our own labels of search trees and of long games, and in `n36` 6 % of the positions from our own searches.
