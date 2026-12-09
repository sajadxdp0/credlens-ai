# Interview Guide — CredLens AI

Everything below uses the **real numbers from the last training run**
(`artifacts/metrics.json`, regenerated model card). Re-run `python -m app.train`
before an interview so the dashboard and these figures agree.

## The 30-second pitch

“I built CredLens AI, an enterprise credit-risk platform for a demo lender. It
scores loan applicants with a calibrated ML model — test ROC-AUC 0.91 and
PR-AUC 0.70 at a 14.7% default rate — then explains every decision with
reason codes, suggests what-if paths to approval, and monitors its own drift
and fairness. It also has a cited RAG copilot over the credit policy. The
whole thing trains in seconds, runs offline in Docker, and ships with 12 tests.”

## The 2-minute live demo (in this order)

1. **Score** → load *Borderline*, click **Score applicant**. Point at:
   calibrated PD with the threshold marker, decision + demo APR, top risk
   drivers with applicant-vs-typical values. (“Borderline lands ≈29% PD —
   decline/review territory, driven by credit score, delinquencies and DTI.”)
2. **Explain** → “Reason codes come from occlusion: replace each feature with
   the training median and re-score. I report log-odds movement because
   probability-point movement saturates near 0/1 — watch the *Stressed*
   preset, ≈99% PD, where pp-attribution would collapse.” (Click *Stressed*.)
3. **Counterfactual** → **Find paths to approval**: ranked scenarios, none
   flips on a single change for Borderline; combined plans move it most.
   “These are sensitivity analyses for the officer conversation — capped,
   labelled hypothetical, never instructions to misrepresent.”
4. **Governance** → scroll to evidence: candidate table (LR / RF / HistGB,
   validation PR-AUC ≈ 0.65–0.66 — a near-tie worth discussing), test metrics,
   fairness slices (impact ratios 0.98 region / 0.93 age), then **Shifted
   economy** drift → PSI breaches 0.25 → retraining review.
5. **GenAI** → policy copilot: “What DTI needs an exception?” → answer cites
   the *Debt-to-income and affordability* section (43% ceiling). “Retrieval
   is local TF-IDF; an LLM, if configured, only phrases retrieved passages
   and applicant data never enters the prompt.”

## Résumé bullets (pick 3–4, tailor per role)

**Machine Learning Engineer**
- Built an end-to-end credit-risk ML platform (40k synthetic loan book, known ground-truth DGP): leak-free feature contract with audit-only attributes excluded by design, stratified train/val/test with single-touch test evaluation.
- Compared logistic regression, random forest and histogram gradient boosting (validation PR-AUC selection under 14.7% prevalence); winner reached **test ROC-AUC 0.914 / PR-AUC 0.698**, Platt-calibrated to **ECE 0.011**.
- Set the approval threshold by minimising an asymmetric lending cost matrix (FN:FP = 8:1) instead of defaulting to 0.5 (test recall 0.91 at precision 0.37).

**Data Scientist**
- Diagnosed and fixed calibration failure: the balanced logistic model ranked well (ECE 0.176 pre-calibration) but its probabilities were unusable for pricing until Platt scaling on validation (ECE 0.011, Brier 0.073).
- Produced adverse-action-style reason codes via occlusion attributions in log-odds space, plus ranked counterfactual what-ifs for loan-officer conversations.
- Audited fairness on the held-out test set (disparate-impact 0.98 region / 0.93 age band) and built PSI drift monitoring with a simulated regime shift breaching the 0.25 retraining threshold.

**AI / GenAI Engineer**
- Shipped a cited RAG policy copilot: local TF-IDF retrieval over lender credit policy, extractive answers by default, optional OpenAI-compatible synthesis with safe fallback; applicant PII excluded from prompts.
- Productionised with FastAPI, a versioned calibrated model bundle, batch scoring (≤1,000 applicants/request), Pydantic validation, health/readiness probes, Docker (train-in-image) and 12 hermetic tests.

## Hard questions this project answers well

- **“Why PR-AUC, not accuracy/ROC?”** Defaults are 14.7%; accuracy rewards
  approving everyone, ROC-AUC is optimistic under imbalance. Average
  precision focuses on ranking the minority class we actually price. I still
  report ROC-AUC, Brier and ECE so ranking *and* probability quality are visible.
- **“Your LR has ECE 0.18 before calibration — isn't that broken?”** It's the
  expected effect of `class_weight="balanced"`: ranking preserved,
  probabilities shifted. That's exactly why calibration is a separate,
  validation-fitted stage in the bundle — every consumer gets calibrated PDs.
- **“Why did logistic regression tie/beat gradient boosting?”** The ground
  truth is mostly additive in logit space with a few cliffs/interactions, and
  the sample is large and clean — a well-regularised linear model is hard to
  beat and easier to explain. The near-tie (val PR-AUC 0.6605 vs 0.6600) also
  tells you model choice matters less than calibration/threshold/governance here.
- **“How do you know there's no leakage?”** By construction and by test:
  `features.py` is the single contract for train and serve; age/region are
  audit-only and asserted out of `MODEL_FEATURES`; IDs and post-decision
  fields don't exist as features (`tests/test_ml.py` enforces it).
- **“Threshold 0.10 with precision 0.37 — you'd decline good customers?”**
  At an 8:1 cost ratio, yes deliberately: a missed default loses principal +
  servicing; a false decline loses margin. In production the ratio comes from
  LGD, funding cost and risk appetite — here it's a stated demo assumption,
  and the review band (0.10–0.25) exists precisely for borderline files.
- **“Why occlusion instead of SHAP?”** SHAP is the right production choice for
  exact additive attributions; occlusion is model-agnostic, dependency-free
  and auditable in this codebase, with the correlation caveat stated in the
  model card. I report log-odds movement to avoid saturation artefacts.
- **“How would this drift in production?”** PSI per feature vs the training
  reference (dashboard demo: shifted economy breaches 0.25 on credit score);
  calibration ECE/Brier on matured outcomes; fairness slices quarterly.
  Response ladder: recalibrate → retrain → champion/challenger.
- **“Is the RAG safe?”** Retrieval is local; the LLM (optional) receives only
  retrieved policy passages, never applicant data; failures fall back to
  extractive cited answers; every answer carries section citations.
- **“What would you do with real bank data?”** Swap the simulator for the
  warehouse extract; add bureau tradeline aggregates, monotonic constraints
  for adverse-action reasonableness, isotonic calibration if val n allows,
  SHAP reason codes validated against policy, champion/challenger rollout,
  and legal-reviewed fairness testing with counsel. The pipeline, bundle
  format and monitors stay the same.

## Talking about weaknesses (raises, not lowers, your score)

Synthetic absolute metrics don't transfer · occlusion ≈ under correlation ·
coarse fairness slices · demo 8:1 cost ratio · RF/HistGB within noise of LR ·
no macro features (drift monitoring is the mitigation, stated upfront).
