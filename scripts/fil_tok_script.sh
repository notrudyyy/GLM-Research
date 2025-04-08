#!/bin/bash

MODIFIERS=("graph" "context")
FRACTIONS=(0.25 0.5 0.75 1.0)
TRIALS=$(seq 0 9)

for modifier in "${MODIFIERS[@]}"; do
  for fraction in "${FRACTIONS[@]}"; do
    for trial in $TRIALS; do
      echo "Running: modifier=$modifier, fraction=$fraction, trial=$trial"
      python filler_tok_exp.py --modifier "$modifier" --modify_fraction "$fraction" --trial "$trial"
    done
  done
done
