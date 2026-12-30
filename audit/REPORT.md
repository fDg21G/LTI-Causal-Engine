# Forensic audit of LTI-Causal-Engine (Step 1)

Audited: the 12-page PDF on `main` (9dccf52), all 14 commits, and `src/lti_engine.py`. No core file was changed.
Scripts are in `audit/`, their output in `audit/results/`. Run with `python audit/0N_*.py` (needs numpy, scipy, pandas, statsmodels).

**Evidence labels.** *Proven*: follows from the code, git history or printed numbers. *Reproduced*: seen by running the code on real or stated data. *Reconstructed*: seen on generators written for this audit, because the paper's are missing. These show a mechanism exists, not that it produced the paper's number.

## 1. Where the tables come from

| Table | Generating script | Status |
|---|---|---|
| 1 | `experiments/01_toy_physics.py`, row 1 only | Prints 0.520, not 1.041. The data for rows 2-5 is absent |
| 2, 3, 6 | none, in any commit | Not reproducible |
| 4 | `experiments/02_fred_macro.py`, full-series row only | The four sub-windows have no script |
| 5 | none | Not reproducible |
| MEMS, Tuebingen, ANM, IGCI | none | Not reproducible |

*Proven:* the +1.041 in Table 1 comes from the first engine (fe7007a, 30 May), run on the unsmoothed toy series: 1.0409. The current engine gives 0.5205 because 4d1be19 added the factor 1/2 from Theorem 2. Table 1 was never regenerated. The current engine also classifies that pair Q/Q, where the paper prints F/Q.

## 2. Table 2

- *Proven:* with n=5 only multiples of 20% are possible. 25, 70, 75 and 90% need n=20 per family (or a multiple), or fractional credit. So the n column and "20 pairs" do not match the percentages.
- *Proven:* the text (Layer 1 10%, full 60%) and the table (47.5%, 55%) cannot be the same run. At n=5 the table's Step row alone puts Layer 1 at 5/20 = 25% or more. The ablation sentence "55% to 10%" takes one number from each.
- *Proven:* the overall 97.5% for "Layer 2 only" counts the "-" row as 100%. Without it the mean is 96.7%.
- *Proven:* oscillators at 20% full against 100% Layer 2 is impossible under Algorithm 1 if the pairs are Q/Q, as the column header says: the full engine would then equal Layer 2.
- *Reconstructed:* the engines before 1 August ran Layer 1 first, even on Q/Q. On smoothed oscillators (noise 0.05) they score 69% against 100% for the current engine and Layer 2, so an older engine explains the direction of that gap. It does not reproduce 20%.

## 3. Step -> impulse: 100% in Table 2, 1.1% in Table 3

1.1% is 3/270. That is systematic inversion, not failure to detect. *Reconstructed* findings:

1. **Layer 1 inverts by design.** An impulse is the derivative of a step, so "cause resembles the effect's rate of change" selects the impulse as cause. At lag 0-1 after smoothing, Layer 1 scores 0%.
2. **SavGol leaks the impulse backwards.** For a step, the closed area reduces to about mean(Y) minus Y at the step. The 11-point centred filter spreads the impulse up to 5 samples earlier, so Y is already high at the step and the area turns negative. Layer 2 scores 0% at lag 0-1. For a Gaussian pulse (noise 0.05) it recovers to 81% by lag 8; past that it is chance.
3. **Sign handling is a real bug, but a separate one.** A(X,-Y) = -A(X,Y) to 5e-16, so an inhibitory effect always flips Layer 2, while Layer 1 is sign-blind. On step relaxation with SavGol, Layer 2 gets 92% excitatory and 6% inhibitory. For a negative impulse at short lag the two errors cancel, which gives 100%.

The same engine gives Layer 1 0% or 100% on this family depending on lag alone (0-1 against 5 and more, at noise 0.01). A different lag, or the older engine, could therefore explain the two tables. Which one it was needs the original generator.

## 4. FRED 2004-07 logged as Q/Q with "Deriv."

- *Proven:* the row is identical in the 30 May and 11 June PDFs. The Q/Q bypass entered the code on 1 August (08dfe80). Before that, Layer 1 ran on every pair with a fixed 0.05 margin. The row is stale.
- *Reproduced:* smoothed in the window, the old engines give Q/Q, "Deriv.", margin 0.090. But the direction is **UN -> FED**, not the printed FED -> UN. The current engine gives FED -> UN by hysteresis.

Rerunning every window (the paper gives month counts, not dates, so I tried 12 windows with three smoothing choices each):

| Window | Paper | Current engine |
|---|---|---|
| 2004-07 | Deriv., FED -> UN | FED -> UN by Hyst. when smoothed; UN -> FED by Deriv. on raw data |
| 2007-09 | Hyst., FED -> UN | **UN -> FED** in 10 of 12 variants |
| 2015-18 | Hyst., UN -> FED | **FED -> UN** in 9 of 9 variants |
| 2022-23 | Hyst., FED -> UN | FED -> UN in 6 of 6 |
| 2000-23 | Deriv., FED -> UN | FED -> UN, by Hyst. |

The 2015-18 row is the Lucas Critique result. The first engine gives UN -> FED in all 9 variants; the current engine never does. FRED revises UNRATE, so small differences from the original download are possible.

Table 5: the text says Granger agrees in four of five windows. The table shows three agreements, one tie and one disagreement. Jan 2000 to Jan 2023 is 277 months, not 276.

## 5. Table 6 at T=50, sigma=0.05

*Proven:* the anomaly is not in this PDF. The cell reads 100.0%. The 99.8% is one column over (T=50, sigma=0.10), between 99.1% and 100.0%, and every column is monotone.

Two other problems are real:
- *Proven:* Theorem 3 does not give T >= 30. With c=200, sigma=0.2, tau=0.5, delta=0.05 it gives T >= 96. The 30 (32) comes from dropping log(1/delta).
- *Reconstructed:* five plausible first-order setups with 5,000 runs per cell do not match the table. The input signal, time step and noise scaling are not stated.

## 6. Other defects in the current engine

- It never applies the SavGol step of Algorithm 1. A sine with 0.20 noise is Q in about 17% of draws raw and 87% smoothed, so routing depends on the caller.
- The Fisher-Z test is not valid here: it compares maxima over 13 lags of autocorrelated, overlapping series. On independent pairs at alpha 0.05 it fires in 0.1% of white-noise cases and about 22% of smoothed random walks (T=50).
- The closing edge has a small effect here: it flips 2.8% of lagged-integrator signs at T=50 (open 96.4%, closed 94.4%) and almost none elsewhere.
- A constant series paired with an E/F series raises `ZeroDivisionError`.
- `tau_max` is min(12, T-2) in code and min(12, T/2) in the paper.
- README and Appendix B import `lti_engine_v5_final`, which does not exist. `02_fred_macro.py` prints "PASS" whatever the direction, and `statsmodels` is missing from `requirements.txt`.

## 7. What does check out

Table 3 is internally consistent: every percentage is a whole count out of 270, the counts sum to 1,907, and the Section 5.5 layer split gives the same 1,907.
