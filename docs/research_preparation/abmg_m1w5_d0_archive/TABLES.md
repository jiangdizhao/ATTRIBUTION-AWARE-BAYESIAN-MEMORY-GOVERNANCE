# D0 numeric supplement

P = porcelain_doll. S = sim_card_set. All changes are M minus B unless a step specifies the order. Full precision aggregate statistics are in [SAFE_AGGREGATES.json](SAFE_AGGREGATES.json).

## Gross error movements

New/fixed counts and percentage points use the same normal or anomaly denominators as the starting cell. Net columns are percentage points.

| Product | Step | FP-count | FP-pp | FN-count | FN-pp | FPR | FNR | BER |
|---|---|---|---|---|---|---|---|---|
| P | 00-10 | 0/18 | 0.0000/7.4689 | 21/6 | 4.0619/1.1605 | -7.4689 | +2.9014 | -2.2838 |
| P | 10-11 | 18/0 | 7.4689/0.0000 | 0/76 | 0.0000/14.7002 | +7.4689 | -14.7002 | -3.6157 |
| P | 00-01 | 31/0 | 12.8631/0.0000 | 0/87 | 0.0000/16.8279 | +12.8631 | -16.8279 | -1.9824 |
| P | 01-11 | 0/31 | 0.0000/12.8631 | 29/3 | 5.6093/0.5803 | -12.8631 | +5.0290 | -3.9170 |
| S | 00-10 | 0/14 | 0.0000/5.6225 | 12/1 | 2.3622/0.1969 | -5.6225 | +2.1654 | -1.7286 |
| S | 10-11 | 6/0 | 2.4096/0.0000 | 0/19 | 0.0000/3.7402 | +2.4096 | -3.7402 | -0.6653 |
| S | 00-01 | 10/0 | 4.0161/0.0000 | 0/26 | 0.0000/5.1181 | +4.0161 | -5.1181 | -0.5510 |
| S | 01-11 | 1/19 | 0.4016/7.6305 | 19/1 | 3.7402/0.1969 | -7.2289 | +3.5433 | -1.8428 |

## Stable endpoints

S-off is a score crossing offset by threshold. T-off is a threshold crossing offset by score. The remaining six columns partition neither crossing. Zeros in the component columns refer to that component alone. Reinforcement means opposite nonzero signs. Same nonzero signs cancel exactly if equal, partially otherwise. No simultaneous crossings.

| Stream | Outcome | N | S-off | T-off | Both-zero | ds-zero | dt-zero | Reinforce | Exact | Partial |
|---|---|---|---|---|---|---|---|---|---|---|
| P | FP-FP | 19 | 9 | 0 | 0 | 1 | 1 | 0 | 0 | 8 |
| P | FN-FN | 110 | 0 | 24 | 4 | 0 | 0 | 12 | 0 | 70 |
| P | TP-TP | 336 | 16 | 0 | 6 | 0 | 7 | 98 | 0 | 209 |
| P | TN-TN | 204 | 0 | 22 | 1 | 0 | 6 | 6 | 0 | 169 |
| S | FP-FP | 20 | 2 | 0 | 2 | 0 | 0 | 2 | 0 | 14 |
| S | FN-FN | 39 | 0 | 9 | 2 | 0 | 0 | 7 | 0 | 21 |
| S | TP-TP | 441 | 2 | 0 | 9 | 2 | 0 | 195 | 0 | 233 |
| S | TN-TN | 213 | 0 | 7 | 12 | 3 | 0 | 18 | 0 | 173 |
| All | FP-FP | 39 | 11 | 0 | 2 | 1 | 1 | 2 | 0 | 22 |
| All | FN-FN | 149 | 0 | 33 | 6 | 0 | 0 | 19 | 0 | 91 |
| All | TP-TP | 777 | 18 | 0 | 15 | 2 | 7 | 293 | 0 | 442 |
| All | TN-TN | 417 | 0 | 29 | 13 | 3 | 6 | 24 | 0 | 342 |

## Signed quartiles

Q1 / median / Q3. dm is the change in score minus threshold margin. Display rounding follows all comparisons.

| Stream | Transition | N | ds | dt | dm |
|---|---|---|---|---|---|
| P | FP-TN | 9 | -0.055089 / -0.050452 / -0.043244 | -0.025190 / -0.024718 / -0.017824 | -0.031816 / -0.025470 / -0.023875 |
| P | FN-TP | 66 | -0.001243 / -0.000031 / +0.000848 | -0.029049 / -0.022068 / -0.020545 | +0.018139 / +0.022128 / +0.028938 |
| P | TN-FP | 9 | -0.001479 / -0.000780 / -0.000359 | -0.026144 / -0.024982 / -0.024982 | +0.021861 / +0.024556 / +0.025364 |
| P | TP-FN | 5 | -0.047397 / -0.037214 / -0.034115 | -0.024182 / -0.023894 / -0.016517 | -0.020697 / -0.020509 / -0.018417 |
| P | FP-FP | 19 | -0.033768 / -0.023051 / -0.001468 | -0.029680 / -0.021218 / -0.015662 | -0.007578 / +0.001923 / +0.007466 |
| P | FN-FN | 110 | -0.018801 / -0.006729 / -0.000278 | -0.027043 / -0.021878 / -0.019180 | +0.003409 / +0.012395 / +0.020941 |
| P | TP-TP | 336 | -0.001313 / -0.000113 / +0.000007 | -0.029680 / -0.022606 / -0.019381 | +0.015139 / +0.021731 / +0.028804 |
| P | TN-TN | 204 | -0.025479 / -0.013300 / -0.003515 | -0.029493 / -0.022218 / -0.017824 | -0.004197 / +0.007920 / +0.018257 |
| S | FP-TN | 12 | -0.055580 / -0.047556 / -0.032664 | -0.017627 / -0.009967 / -0.007343 | -0.046218 / -0.038341 / -0.022227 |
| S | FN-TP | 18 | -0.000182 / +0.000019 / +0.000512 | -0.010466 / -0.006545 / -0.005989 | +0.006055 / +0.007985 / +0.013498 |
| S | TN-FP | 4 | -0.001065 / -0.000382 / +0.001557 | -0.009042 / -0.005497 / -0.005414 | +0.005195 / +0.008333 / +0.012971 |
| S | TP-FN | 10 | -0.045081 / -0.035037 / -0.023954 | -0.010399 / -0.007700 / -0.006605 | -0.034512 / -0.023840 / -0.017195 |
| S | FP-FP | 20 | -0.011610 / -0.003792 / -0.000036 | -0.007411 / -0.006268 / -0.003474 | -0.007243 / +0.000471 / +0.002800 |
| S | FN-FN | 39 | -0.010605 / -0.003002 / +0.000000 | -0.008514 / -0.006629 / -0.004746 | -0.002557 / +0.001105 / +0.006504 |
| S | TP-TP | 441 | -0.000314 / -0.000001 / +0.000072 | -0.009544 / -0.007397 / -0.006189 | +0.005931 / +0.007270 / +0.010792 |
| S | TN-TN | 213 | -0.015920 / -0.005513 / -0.000021 | -0.010127 / -0.007284 / -0.005988 | -0.006370 / +0.001754 / +0.006423 |

## Decision patterns

Bits are 00, 10, 01, 11 in order. Columns split normal and anomalous object counts.

| Bits | P-normal | P-anomaly | S-normal | S-anomaly |
|---|---|---|---|---|
| 0000 | 182 | 86 | 206 | 30 |
| 0001 | 0 | 3 | 1 | 0 |
| 0010 | 22 | 24 | 7 | 9 |
| 0011 | 9 | 57 | 3 | 17 |
| 0100 | 0 | 0 | 0 | 0 |
| 0101 | 0 | 0 | 0 | 1 |
| 0110 | 0 | 0 | 0 | 0 |
| 0111 | 0 | 6 | 0 | 0 |
| 1000 | 0 | 0 | 0 | 0 |
| 1001 | 0 | 0 | 0 | 0 |
| 1010 | 9 | 5 | 12 | 10 |
| 1011 | 9 | 16 | 2 | 2 |
| 1100 | 0 | 0 | 0 | 0 |
| 1101 | 0 | 0 | 0 | 0 |
| 1110 | 0 | 0 | 0 | 0 |
| 1111 | 10 | 320 | 18 | 439 |

## Capacity timing

Number of full C1 banks at prediction. W3 first fills occur after groups 554/595 (P) and 493/493 (S) in B/M order. This split cannot attribute replacements.

| Stream | Full | N | FP-TN | FN-TP | TN-FP | TP-FN | FP-FP | FN-FN | TP-TP | TN-TN |
|---|---|---|---|---|---|---|---|---|---|---|
| P | 0 | 555 | 8 | 51 | 9 | 5 | 13 | 86 | 236 | 147 |
| P | 1 | 41 | 0 | 2 | 0 | 0 | 2 | 3 | 23 | 11 |
| P | 2 | 162 | 1 | 13 | 0 | 0 | 4 | 21 | 77 | 46 |
| S | 0 | 494 | 6 | 12 | 3 | 6 | 16 | 33 | 269 | 149 |
| S | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S | 2 | 263 | 6 | 6 | 1 | 4 | 4 | 6 | 172 | 64 |

## Envelope by paired status

Each triple counts forced positive / forced negative / mutable. A mutable correct case is exposed, a mutable error potentially repairable.

| Transition | P | S | Total-mutable/total |
|---|---|---|---|
| FP-TN | 0 / 2 / 7 | 0 / 8 / 4 | 11/21 |
| FN-TP | 24 / 0 / 42 | 2 / 0 / 16 | 58/84 |
| TN-FP | 7 / 0 / 2 | 2 / 0 / 2 | 4/13 |
| TP-FN | 0 / 1 / 4 | 0 / 4 / 6 | 10/15 |
| FP-FP | 18 / 0 / 1 | 15 / 0 / 5 | 6/39 |
| FN-FN | 0 / 85 / 25 | 0 / 29 / 10 | 35/149 |
| TP-TP | 310 / 0 / 26 | 420 / 0 / 21 | 47/777 |
| TN-TN | 0 / 180 / 24 | 0 / 195 / 18 | 42/417 |

## Necessary conditions

Nonempty FN strata. Q1 / median / Q3 for eligible patch shortfalls and the smallest required share lower bound per eligible object. Zero-cell counts for both score comparisons and all strata are in the JSON.

| Product | Status | Sensitivity | Objects | Eligible | Positions | Shortfall | Share |
|---|---|---|---|---|---|---|---|
| P | TP-FN | both | 5 | 3 | 3 | +0.048940 / +0.050268 / +0.067086 | +0.922244 / +0.928147 / +0.944421 |
| P | FN-FN | M_only | 24 | 17 | 49 | +0.023647 / +0.039075 / +0.055502 | +0.485478 / +0.788179 / +0.868581 |
| P | FN-FN | neither | 86 | 46 | 141 | +0.026990 / +0.045409 / +0.065421 | +0.615130 / +0.790507 / +0.928914 |
| S | TP-FN | both | 10 | 5 | 8 | +0.026164 / +0.044276 / +0.070141 | +0.428799 / +0.938235 / +0.979288 |
| S | FN-FN | M_only | 9 | 4 | 34 | +0.020529 / +0.038419 / +0.066621 | +0.332992 / +0.609301 / +0.819968 |
| S | FN-FN | neither | 30 | 16 | 43 | +0.028892 / +0.048232 / +0.070371 | +0.795951 / +0.882054 / +0.919424 |
| All | TP-FN | both | 15 | 8 | 11 | +0.035855 / +0.047612 / +0.070217 | +0.794455 / +0.933191 / +0.965343 |
| All | FN-FN | M_only | 33 | 21 | 83 | +0.020639 / +0.039044 / +0.060470 | +0.438296 / +0.780306 / +0.868581 |
| All | FN-FN | neither | 116 | 62 | 184 | +0.027825 / +0.046047 / +0.067675 | +0.671029 / +0.852668 / +0.922955 |
