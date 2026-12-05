# Group 3

**Methodological soundness: 4/5**
Tuning used an equal budget of 8 configurations per model and variability was reported with five seeds and paired t-tests, but the genre distance and the operating point lambda were chosen on test NDCG.

**Depth of analysis: 5/5**
The disaggregation qualified the headline winner (BPR-MF is best on mid-tier and long-tail items although Mult-VAE wins overall) and the unexpected coverage drop under MMR was investigated with a concrete diagnosis and a tested fix.

**Implementation quality: 3/5**
The repository runs from a single documented command with a configurable data path and per-part options and has a clear structure with a shared model interface, but hyperparameter tuning is kept outside the main command and there is no single configuration file with all parameters.

**Communication: 4/5**
The written report is precise and within the page limit, all of the figures are labeled and readable. However, the presentation slides were overloaded, featuring overlapping text as well as purple text on a black background that was hard to read. On the other hand, the speech was clear and understandable.

**Strongest element**: The investigation of the coverage paradox, where the team noticed that coverage drops although list diversity rises, quantified the concentration on top movies and raised coverage to 41.1%.

**Weakest element**: The distance measure and the operating point were selected on test NDCG, with no intervals, so the selection is not independent of the test data.