# Human and CADT sample weights

The policy is defined by `configs/cadt_sample_weighting_v1.json`. Weights are training controls and are prohibited predictive features.

Human class weights use human training labels only. For a class `c`, `w_c = N / (K × n_c)`, where `N` is the number of human training rows, `K` is the number of classes present in human training, and `n_c` is the human count for the class.

The default CADT formula preserves the existing behavior:

`final = human class weight × global CADT influence × teacher-confidence factor × domain factor × reliability × class-distribution adjustment`.

- Teacher confidence is configurable and disabled by default for backward compatibility. When enabled, it is used directly in `[0,1]`.
- Domain factor is `floor + (1-floor) × domain_score`; the existing floor is retained.
- Reliability is used directly in `[0,1]`.
- Optional class adjustment is `human class proportion / CADT class proportion`, clipped to the existing `[0.6,1.5]` bounds.
- The global CADT influence preserves the existing default.

Each factor and the final value is stored separately. Final weights must be finite and strictly positive. The CADT factor relative to its human class weight may not exceed the configured maximum (`1.5` by default); violation fails rather than silently clipping. CADT classes absent from human training fail because no human-derived class weight exists.

Validation and test matrices do not use row weights. If a weighted fitting request contains an explicit non-training split value, it fails.
