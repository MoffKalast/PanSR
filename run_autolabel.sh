#!/bin/bash
cd "$(dirname "$0")"

ROOT=${1:?usage: run_autolabel.sh <image root> [gpu ids, default 0,1,2,3] [extra autolabel_semantic.py args]}
IFS=, read -ra GPUS <<< "${2:-0,1,2,3}"
shift $(( $# < 2 ? $# : 2 ))
mkdir -p logs

for i in "${!GPUS[@]}"; do
	echo "shard $i on GPU ${GPUS[$i]}, log in logs/autolabel_$i.log"
	CUDA_VISIBLE_DEVICES=${GPUS[$i]} nohup python autolabel_semantic.py "$ROOT" --shard "$i" --num-shards "${#GPUS[@]}" "$@" > "logs/autolabel_$i.log" 2>&1 &
done

wait
