# Step guide

For each step: the question, what was done (the scripts are in `../analysis/`), what the literature
says, and the decisions it led to ([DECISIONS.md](DECISIONS.md)).

## Step 1. Understand the data

**Question:** what does each number measure, how predictable is it, and how do cameras relate?

**Done:** what `vehicles` counts, from Track A's raw frames; the evening speed step; errors of last
value, last week and the daily profile by horizon; how departures correlate between cameras by site
and distance; what is left after the pattern and how fast it fades; a network-level index; the share
of vehicles moving and unusual days (`step1_*`).

**Literature:**
- Counting from video needs tracking; counters either count objects present in a region or objects
  crossing a line ([National Academies](https://www.nationalacademies.org/read/29214/chapter/4)), and
  video counts are imperfect even when done properly ([Lessard et al., CVPR 2016 workshop](https://openaccess.thecvf.com/content_cvpr_2016_workshops/w25/papers/Lessard_The_CountingApp_or_CVPR_2016_paper.pdf)).
- Darkness changes what cameras see ([Machine Vision and Applications, 2025](https://link.springer.com/article/10.1007/s00138-025-01668-x)).
- Speeds on signalised approaches are disturbed by signal cycles of a few minutes ([arXiv 2412.11095](https://arxiv.org/pdf/2412.11095)),
  so a 5-minute bin holds one or two cycles.
- Most traffic-state work is on freeway loop detectors, not urban cameras ([an urban detector imputation study](https://mdpi.com/2220-9964/11/5/310)).

**Led to:** D6, D7, D8; the finding that cameras share little (D1, D25).

## Step 2. Decide what to trust

**Question:** which automatic rules, also valid on new data, turn raw rows into numbers a model can use?

**Done:** the holiday check, the weekly curve against day types, the dropout rule, unusable speeds,
gaps and partial bins, blind cameras, sustained low volume (`step2_*`, `clean.py`, `tests/test_clean.py`).

**Literature:**
- Flag first, then fill: California's PeMS detects bad detectors from their own data, then imputes
  ([Chen et al., TRR 2003](https://its.berkeley.edu/node/5192)).
- The dangerous faults are the ones that still send data ([Oregon DOT, 2023](https://www.oregon.gov/odot/Programs/ResearchDocuments/SPR837DetectorMalfunctionFinalReport.pdf));
  the dropout is that kind.
- Camera speeds carry camera-specific bias from perspective and viewing angle ([survey, arXiv 2101.06159](https://arxiv.org/pdf/2101.06159),
  [ForeSpeed](https://arxiv.org/pdf/2512.19364)), so each camera having its own scale is expected.

**Led to:** D9-D16.

## Step 3. Design the evaluation, before any model

**Question:** what fixed, honest test does every model, baselines included, go through?

**Done:** the final week held out; the rolling-origin backtest; scores scaled by each camera's median;
the network number; the baselines (`step3_*`, `evaluate.py`, `tests/test_backtest.py`).

**Literature:**
- Rolling origin is the standard for forecast evaluation ([Tashman 2000, via the greybox docs](https://search.r-project.org/CRAN/packages/greybox/vignettes/ro.html);
  [Hewamalage et al.](https://arxiv.org/pdf/2203.10716)).
- Series on different scales need scale-free scores ([Hyndman and Koehler](https://econpapers.repec.org/paper/mshebswps/2005-13.htm)).
- Uncertainty should be as sharp as possible while calibrated ([Gneiting and Raftery](https://apps.dtic.mil/sti/tr/pdf/ADA459827.pdf)).
- Hiding nearby points flatters spatial models; hide whole sites ([Mahoney et al.](https://arxiv.org/pdf/2303.07334)).
- Network-level traffic in the literature is space-mean speed and flow over an area
  ([Geroliminis and Daganzo](https://escholarship.org/uc/item/1b07t4q7)), which needs true flows and km/h.

**Led to:** D17, D18, D19, D24.

## Step 4. Formulate and build the model

**Question:** what is solved for and minimised, and which version of the model?

**Done:** pattern times levels with weights per hour ahead, compared piece by piece on the backtest,
with boosted trees as an outside check (`step4_levels.py`, `model.py`).

**Literature:** five standard formulations were weighed: a state-space model solved as least squares
([Aravkin, Burke, Pillonetto](https://arxiv.org/pdf/1303.1993)); low-rank completion
([LATC, Chen et al.](https://ar5iv.labs.arxiv.org/html/2104.14936)); graph-regularised least squares
([Nie et al.](https://arxiv.org/abs/2210.11780v3)); regression or boosted trees on lags and the daily
profile ([arXiv 2211.00157](https://arxiv.org/pdf/2211.00157)); hierarchical reconciliation
([arXiv 2409.18550](https://arxiv.org/html/2409.18550v2)). At long horizons the repeating pattern
dominates, and modelling what is left after it rivals complex models ([arXiv 2203.02954](https://web3.arxiv.org/pdf/2203.02954)).

**Led to:** D20, D21.

## Step 5. Fill in

**Question:** how to estimate a camera that went dark, and a road that never had a camera?

**Done:** hidden cameras against the leg baseline; hidden stretches and single bins; whether that test
leaks; `fill.py` (`step5_*`, `tests/test_fill.py`).

**Literature:** graph methods spread information along the road network for roads without cameras
([Nie et al.](https://arxiv.org/abs/2210.11780v3)); they need cameras whose departures agree, which
these do not.

**Led to:** D25.

## Step 6. Uncertainty and drift

**Question:** are the intervals calibrated, and how does the model notice and follow a change?

**Done:** seven interval versions compared on the backtest (`step6_intervals.py`).

**Literature:**
- Conformal prediction gives intervals with a coverage guarantee; the adaptive version keeps coverage
  under shift by updating as data arrives ([Gibbs and Candès](https://arxiv.org/pdf/2106.00170)); in a
  traffic comparison it gave the most reliable coverage ([arXiv 2210.16049](https://arxiv.org/pdf/2210.16049)).
- Drift work splits into detection, understanding and adaptation ([Lu et al.](https://ar5iv.labs.arxiv.org/html/2004.05785);
  [Gama et al.](https://core.ac.uk/download/42142475.pdf)); CUSUM and Page-Hinkley test cumulative
  departures ([arXiv 2006.14079](https://arxiv.org/pdf/2006.14079)).

**Led to:** D22, D23.

## Step 7. Final test and results

**Question:** how does the frozen model do on the held-out week, against the baselines, by camera?

**Done:** `step7_results.py` and `step7_cameras.py`, on the backtest and with `--final` on the final
week; the literature's advice is to judge the final model on separate, later data
([arXiv 2502.03480](https://arxiv.org/html/2502.03480v2)).

**Led to:** D17, D19.

## Step 8. Package and write

`forecast.py` and `fill.py` for new data; `reproduce.py` and `results/`; the README; the write-up
(D26).
