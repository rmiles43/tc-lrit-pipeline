#!/bin/bash
cd /home/claude/work/pipeline/paper4/satellites
{ for M in NONE P08 EN21; do for P in 1.0 0.5; do [ $M = NONE ] && [ $P = 0.5 ] && continue; for S in 0.0 0.3 0.6 1.0; do
 echo "STRIP=$M PERI=$P STRIPTC=1 python3 lcdm_strip.py $S > strip_runs/${M}_${P}_${S}.out 2>&1"
done; done; done; } | xargs -P 2 -I{} bash -c "{}"
echo DONE
