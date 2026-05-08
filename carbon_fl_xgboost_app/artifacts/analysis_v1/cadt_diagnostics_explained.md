# CADT Diagnostics

## What These Diagnostics Show

- The reliability plot shows how strong or weak the current CADT training rows look after the reliability scoring step.
- The parameter plots show how the main CADT-lite controls move with validation and final human-only test performance.
- The CSV file stores the extracted trial-level CADT-lite parameter and performance values so the relationships can be checked directly.

## Reliability Distribution

- CADT row-level reliability scores were available from `data/agency_global_train.csv`.
- Current CADT training rows used for the plot: `13250`.
- Observed row-level mean reliability: `0.5736`.
- Current materialized agency split summary reports min/mean/max of `0.4028571428571429`, `0.5736183288409703`, `0.7842857142857144`.

## Which CADT-lite Parameters Look Most Important

- `cadt weight` shows one of the strongest monotonic relationships with final test F1 in the current CADT-lite trials. Its Spearman correlation is `-0.599` (negative).
- `cadt participation rate` shows one of the strongest monotonic relationships with final test F1 in the current CADT-lite trials. Its Spearman correlation is `-0.550` (negative).
- `max cadt rows` shows one of the strongest monotonic relationships with final test F1 in the current CADT-lite trials. Its Spearman correlation is `0.296` (positive).

This does not prove causation, but it shows which knobs are moving together with better or worse human-only test performance in the current search space.

## Simple Reading Guide

- If a point is high on the final test axis, that CADT-lite setting generalized better to human-only test data.
- If lower participation rates or stronger domain filtering sit higher than the others, that means stricter CADT control is helping.
- If larger CADT weights sit lower, that usually means CADT is pushing the model too hard and hurting human-only generalization.
