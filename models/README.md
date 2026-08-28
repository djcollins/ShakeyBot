# Models

Model files are not tracked in the source repository. They are distributed in GitHub Release packages because the quantized HalfKP files are large.

The current v2.1.0 release model is:

```text
models/halfkp_wp_h512_e6_13b_clip30_quant.txt
```

Place that file in this directory when running a source build with the default `neural_halfkp_quant_accum` backend. The complete Windows and Linux v2.1.0 engine packages already include it.

The previous v2.0.0 release model was:

```text
models/halfkp_wp_h512_e15_500m_clip30_quant.txt
```

Both models use the HalfKP white-POV `40960 -> 512 -> 1` architecture. The v2.1.0 model was trained from about 3.7 billion natural source positions expanded to approximately 13 billion training rows and replaced the 500M model after stronger tournament results.
