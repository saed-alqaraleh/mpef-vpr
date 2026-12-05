# Evaluation results

## Matching-aware evidence fusion

MPEF was evaluated under the original fixed-candidate matching-aware VPR protocol across MSLS, Tokyo 24/7, Gardens Point, AmsterTime, SPEDTest, and 17-Places. The [archived co-primary inference table](../results/original_evaluation/final_co_primary_inference_v1.csv) preserves the paired statistical contrasts and confidence intervals.

The archived pooled candidate log-loss summary under equal-dataset weighting reports **0.10956** for MPEF and **0.15741** for the calibrated logistic-stacking comparator. These absolute values use common probability clipping at 10^-7. This candidate-level proper-score comparison is distinct from ranking performance and selected-decision reliability.

For ranking, the recorded MPEF-minus-shallow-pairwise-ranker Recall@1 contrast was **−0.00901** (95% confidence interval **[−0.01452, −0.00361]**), indicating that the shallow pairwise comparator ranked more accurately on that endpoint. In the calibrated probability comparison, the recorded logistic-minus-MPEF candidate log-loss contrast was **+0.06598** (95% confidence interval **[0.05798, 0.07433]**), favoring MPEF on that specific historical proper-score comparison, which used clipping at 10^-12. The historical contrast is not the subtraction of the common-clipping absolute values above.

These contrasts concern **different objectives and comparator families**; neither result substitutes for the other. The expanded generic monotone controls are distinct from logistic stacking. At K=100, the earlier convex PWL and later Adam/softplus PWL controls report candidate log losses of 0.108343 and 0.107486, respectively, compared with MPEF's 0.109564 (Supplementary Table S14, common clipping at 10^-7). These are distinct solver/capacity comparisons, not a uniform predictive-superiority claim.

The repository includes original statistical summary CSV files but does not include the complete six-domain raw candidate prediction tables required to rerun those archived model comparisons from scratch.

## Tokyo 24/7: modern retrieval reference

Modern retrieval-only experiments were recorded under the corrected 147-query, 16,140-gallery SUTD protocol with the declared junk handling.

| Method | Query count | Recall@1 | Recall@5 | Recall@10 | Gallery-normalized AP@100 |
| :-- | --: | --: | --: | --: | --: |
| SALAD | 147 | 92.52% | 97.96% | 99.32% | 0.73358 |
| BoQ | 147 | 95.24% | 100.00% | 100.00% | 0.80481 |

These values are independently averaged from the [SALAD](../results/modern_retrieval/tokyo_salad_metrics_by_query.csv) and [BoQ](../results/modern_retrieval/tokyo_boq_metrics_by_query.csv) query-level results using `scripts/verify_release.py`.

**SALAD and BoQ are evaluated here as retrieval-only upstream references.** The table does not represent local geometric verification or MPEF fusion.

## MSLS paired localization

The [MSLS paired 25-m analysis](../results/original_evaluation/MSLS_MPEF_VS_ORIGINAL_POSE_PAIRED.csv) records backend/retriever-specific paired localization summaries on 740 physical queries per condition. These summary metrics are stored separately from the full raw pose outputs.

## Supplementary evidence and scope

The manuscript-associated Supplementary Material S1 contains the full feature dictionary (Table S2), frozen coefficients and complexity (S3–S4), candidate and selected-top1 diagnostics (S7–S8), selective risk and frozen thresholds (S16–S19), modern retrieval across six datasets ([S22 reported table snapshot](../results/reported_supplement/S22_modern_retrieval.csv)), three-domain frozen SALAD–ALIKED transfer (S26–S28), and MSLS spatial evaluation (S29–S32). These are published-facing reported summaries; the repository's numerical replay is currently limited to the archived Tokyo query-level metrics, with original paired inference and 25 m localization summaries stored separately. The S22 CSV is a transcription of the submitted supplementary table at its printed precision, not an original per-query experiment export. The verification script checks its expected keys and cohort counts and its agreement with the independently reaggregated Tokyo K=100 records. The other five domains' reported S22 numbers are not independently replayed here. No end-to-end replay of all experiments is claimed.

## Interpretation

The archived results describe candidate-level probability forecasts, candidate ranking, retrieval-only reference quality and geometric localization under their respective protocols. Coordinatewise monotonicity is guaranteed for the declared feature coordinates with other coordinates fixed; empirical selected-candidate reliability and transferred acceptance risk are not guaranteed by this construction. The files and scripts preserve these distinctions rather than pooling quantities with different definitions.
