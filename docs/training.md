# Network training

For reproducible training and engine testing, follow the upstream guides:

- [Run a training workflow locally](https://github.com/vondele/nettest#local-execution).
- [Configure training stages and restarts](https://github.com/vondele/nettest#recipe-description).
- [Select trainer revisions, engines, and datasets](https://github.com/vondele/nettest#external-tools-and-data).
- [Run a workflow in CI](https://github.com/vondele/nettest#execution-in-the-ci-environment).

## Hardware and datasets

GPU training requires at least 16 GB of system RAM and 8 GB of GPU VRAM.
8 GB of VRAM is tight; more gives room for larger batches and networks.

The complete dataset set in the
[threats training recipe](https://github.com/vondele/nettest/blob/master/threats.yaml)
requires 800+ GB of storage, plus space for checkpoints, caches, and outputs.
Training can also use a single small binpack, which requires much less storage
but produces weaker networks. Use fast storage for data loading and allow
additional CPU and memory resources for engine testing.

## Several trainings on one machine

Decoding the training data takes most of the CPU time. Trainings that use the
same data can share it: `serve_batches.py` opens the loader once and writes the
batches to shared memory, and every training reads them from there.

```sh
python serve_batches.py *.binpack --shared-stream /dev/shm/batches --readers 8 \
  --num-workers 64 --batch-size 65536 &
for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i python train.py --shared-stream /dev/shm/batches \
    --shared-stream-reader $i --batch-size 65536 --default_root_dir run$i &
done
```

The options for the data (filters, `--features`, `--ls-keys`) go to both
programs. All trainings get the same batches, with `--data-loader-threads 1`
also in exactly the same order. The slowest one sets the pace. A training that
was killed can be started again and goes on with the batch where it stopped. The
stream ends when all trainings have ended.

### Networks that learn as a team

An engine can evaluate with several networks in turn. What counts then is how
good the mean of their values is. With `--team-share 0.7 --data-loader-threads 1`
all trainings on a shared stream learn together: 70 % of the loss of each network
is that of the mean of all, the rest its own. Every training still writes its own
network. They start and end together, and the log shows the loss of each network
and that of the mean every 1000 steps.

## Local trainer development

Use `run_docker.sh` to develop and test this checkout. See
[Developing and testing with Docker](development.md) for checks, the training
pipeline test, evaluation cross-checks, and logging.
