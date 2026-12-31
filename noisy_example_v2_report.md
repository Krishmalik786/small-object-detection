# Processing report: example_n14.mp4

## Video

- 848x478, 25.000 fps, 240 frames, 9.60 s
- h264, yuv420p, 8 bit, grayscale
- Noise estimate 10.82 levels (8-bit scale); intensity mean 99.4, spread 30.7
- Scene motion 1.43 px/frame; interface: fixed layout

## Noise adaptation

- Measured noise 10.82 levels: detection averages 5 frame(s) per sample, text masks use a 5-frame screen-fixed median, motion is measured over 8 frame(s)
- Fixed column/row pattern: removed before rebuilding and re-added per pixel (column 3.07, row 0.00 levels)
- Texture in rebuilt pixels comes from real source pixels (no interpolation, no generated noise)
- Panel [611, 24, 199, 94]: un-blending raised noise from 10.66 to 16.91; fine noise scaled by 0.63 to match (features above 4 sigma kept)
- Panel [37, 336, 199, 114]: un-blending raised noise from 10.76 to 15.79; fine noise scaled by 0.68 to match (features above 4 sigma kept)
- Panel [37, 24, 199, 95]: un-blending raised noise from 10.58 to 20.23; fine noise scaled by 0.52 to match (features above 4 sigma kept)
- Panel [611, 334, 199, 115]: un-blending raised noise from 10.82 to 18.04; fine noise scaled by 0.60 to match (features above 4 sigma kept)

## Detected UI

- Panel [611, 24, 199, 94], frames [0, 239]
  - area [611, 24, 199, 14]: translucent, 58% overlay opacity, fit 0.92
  - area [611, 38, 199, 80]: translucent, 33% overlay opacity, fit 0.88
- Panel [37, 336, 199, 114], frames [0, 239]
  - area [37, 336, 199, 13]: translucent, 24% overlay opacity, fit 0.82
  - area [37, 349, 199, 101]: translucent, 34% overlay opacity, fit 0.93
- Panel [37, 24, 199, 95], frames [0, 239]
  - area [37, 24, 199, 14]: translucent, 16% overlay opacity, fit 0.79
  - area [37, 38, 199, 81]: translucent, 50% overlay opacity, fit 0.85
- Panel [611, 334, 199, 115], frames [0, 239]
  - area [611, 334, 199, 14]: translucent, 49% overlay opacity, fit 0.69
  - area [611, 348, 199, 101]: translucent, 34% overlay opacity, fit 0.84
- Panel [324, 24, 199, 57], frames [0, 239]
  - area [324, 24, 199, 14]: opaque
  - area [324, 38, 199, 43]: translucent, 4% overlay opacity, fit 0.67
- line [282, 131, 28, 28], confidence 1.00, frames [0, 239]
- line [537, 131, 28, 28], confidence 1.00, frames [0, 239]
- line [282, 318, 27, 28], confidence 1.00, frames [0, 239]
- line [537, 318, 27, 28], confidence 1.00, frames [0, 239]
- point [423, 236, 5, 5], confidence 0.50, frames [0, 239]
- uncertain [482, 455, 24, 6], confidence 0.34, frames [49, 98]
- uncertain [226, 267, 43, 9], confidence 0.44, frames [74, 123]
- uncertain [135, 262, 44, 10], confidence 0.45, frames [124, 177]
- line [614, 323, 5, 9], confidence 0.60, frames [176, 177]

## Reconstruction

| Method | Share of rebuilt pixels | Mean confidence |
|---|---|---|
| un-blending of translucent panels | 31.8% | 0.85 |
| motion-compensated / inpainted strokes and areas | 68.2% | 0.55 |

## Quality (1.0 = same as surroundings)

- Pixels outside the mask: mean difference 0.0000, largest 0 (measured on the written file: 240 frames compared, largest difference outside mask 0)
- Screen-fixed edges where the UI was: 21.56 before, 2.29 after, natural scene 2.41
- Contrast along mask borders: 1.38 before, 0.99 after
- Frame-to-frame change: 0.96; fine texture: 0.98
- Point-like spots per 10,000 px: 0.10 rebuilt, 0.00 around
- Self-test on hidden clean pixels: mean error 13.47 levels for thin marks, 15.29 for large areas (plain smooth inpainting, all areas: 10.57, noise floor 12.24)

No PSNR or SSIM is given: the true clean scene is unknown.

## Limitations and low-confidence areas

- Panel area [611, 24, 199, 14]: background recovered with moderate certainty (fit 0.92, edge drift 12.1 levels).
- Panel area [611, 38, 199, 80]: background recovered with moderate certainty (fit 0.88, edge drift 6.6 levels).
- Panel area [37, 336, 199, 13]: background recovered with moderate certainty (fit 0.82, edge drift 4.2 levels).
- Panel area [37, 349, 199, 101]: background recovered with moderate certainty (fit 0.93, edge drift 13.2 levels).
- Panel area [37, 24, 199, 14]: background recovered with moderate certainty (fit 0.79, edge drift 4.5 levels).
- Panel area [37, 38, 199, 81]: background recovered with moderate certainty (fit 0.85, edge drift 12.0 levels).
- Panel area [611, 334, 199, 14]: background recovered with moderate certainty (fit 0.69, edge drift 7.4 levels).
- Panel area [611, 348, 199, 101]: background recovered with moderate certainty (fit 0.84, edge drift 15.8 levels).
- Panel area [324, 24, 199, 14] is treated as opaque (no reliable link between inside and outside brightness): whatever never appears in nearby frames is estimated, not recovered.
- Panel area [324, 38, 199, 43]: background recovered with moderate certainty (fit 0.67, edge drift 5.9 levels).
- 1 small dot(s) stay fixed on the screen at [[423, 236, 5, 5]]. This can be a reticle dot, a bad pixel or a target held at the centre by a tracker. See 'ambiguous_points' in the configuration.
- 3 doubtful structure(s) were left in the picture (see detected_regions).

Processed 240 frames in 106.0 s.
