#!/bin/bash
# out.sh RUNFOLDER [NAME]      the finished network of a training: /root/nets/out/nn-HASH.nnue and, with NAME, a start file NAME.pt for a next stage
#   env CK=file of the checkpoint (default the newest last.ckpt in the folder), TAB=table of the small layers of the network it started from, CPUS (default all), T threads (32)
. /root/venv/bin/activate; cd /root/w/tr_rooks; R=$1; c=${CK:-$(find $R -name last.ckpt -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2)}; [ -s "$c" ] || { echo "no checkpoint in $R"; exit 1; }
TAB=${TAB:-/root/nets/c4ea.table}; C=$(cat ${TAB%.table}.cases 2>/dev/null)
mkdir -p /root/nets/out; t=$(mktemp -d /root/tmp.XXXX); mapfile -t O < <(grep -v ls-remap-data /root/tools/opts/c4.conv | if [ "$C" = 384 ]; then sed -E 's/^(--ls-(keys|factors)=.*)$/\1:rooks/'; else cat; fi)
python -u serialize.py $c $t/x.nnue "${O[@]}" > $t/log 2>&1 || { tail -5 $t/log; exit 1; }
[ -n "$2" ] && { python -u serialize.py $c /root/nets/$2.pt "${O[@]}" >> $t/log 2>&1 || tail -5 $t/log; cp $TAB /root/nets/$2.table; echo -n ${C:-192} > /root/nets/$2.cases; }
h=$(sha256sum < $t/x.nnue | cut -c1-12); mv $t/x.nnue /root/nets/out/nn-$h.nnue; rm -rf $t; echo "$(basename $R) nn-$h $(stat -c %s /root/nets/out/nn-$h.nnue) bytes"; echo -e "$(date -u +%FT%T)\t$(basename $R)\tnn-$h\t$2" >> /root/nets/out/list.tsv
