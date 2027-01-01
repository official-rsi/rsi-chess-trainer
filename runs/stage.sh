#!/bin/bash
# stage.sh NAME GPUS CPUS STAGE EPOCHS START.pt|CKPT LIST [more options ..]     one training stage (runs until it ends; log /root/log/NAME.log)
#   GPUS 0 or 0,1,2 ..; CPUS a list for taskset; STAGE c4 | frozen | pre | bt6 (options of the public recipe, /root/tools/opts); LIST a file with data files (/root/data/..), one per line
#   env W= loader threads (default: number of CPUS per card), DIR= output folder (default /root/runs/NAME)
. /root/venv/bin/activate; N=$1; G=$2; C=$3; ST=$4; E=$5; S=$6; L=$7; shift 7; O=/root/tools/opts/$ST.opts
case $ST in c4|frozen) T=tr_rooks;; *) T=tr_eb5acfe8;; esac; T=${TR:-$T}; cd /root/w/$T || exit 2; D=${DIR:-/root/runs/$N}; mkdir -p $D /root/log
n=$(echo $G | tr , '\n' | grep -c .); nc=$(python3 -c "print(sum(1 if '-' not in x else int(x.split('-')[1])-int(x.split('-')[0])+1 for x in '$C'.split(',')))"); W=${W:-$nc}
r=; case $S in *.ckpt) r="--resume-from-checkpoint=$S";; *.pt) r="--resume-from-model=$S";; esac; [ -n "$(find $D -name last.ckpt 2>/dev/null | head -1)" ] && r="--resume-from-checkpoint=$(find $D -name last.ckpt -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2)"
if [ $n = 1 ]; then P="python -u train.py"; g="--gpus=0,"; else P="torchrun --nproc-per-node=$n --master-port=$((29500 + ${G%%,*})) ddp_launcher.py train.py"; g="--gpus=$(seq -s, 0 $((n-1))),"; fi
mapfile -t F < $L; many=${#F[@]}; [ -n "$FEED" ] && [ $many -gt 2000 ] && F=("${F[@]:0:200}")     # the batches come from the ring: the names of 200 files are enough (a command line may hold 2 MB)
mapfile -t OP < $O; [ "$(cat ${S%.pt}.cases 2>/dev/null)" = 384 ] && OP=($(printf '%s\n' "${OP[@]}" | sed -E 's/^(--ls-(keys|factors)=.*)$/\1:rooks/'))
[ -f "${S%.pt}.table" ] && OP+=("--ls-remap-table=$(cat ${S%.pt}.table)")
echo "$(date -u +%T) $N: stage $ST on card(s) $G, processors $C, $W loader threads, $E epochs, $many files, start $r $*" | tee -a /root/log/$N.log
CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=1 nice -n ${NI:-0} taskset -c $C $P "${F[@]}" --threads=${TH:-4} $g --num-workers=$W "${OP[@]}" --max_epochs=$E --network-save-period=0 --save_top_k=1 --save_last_network=True --default_root_dir=$D $r "$@" >> /root/log/$N.log 2>&1
rc=$?; echo "$(date -u +%T) $N: exit $rc" | tee -a /root/log/$N.log; exit $rc
