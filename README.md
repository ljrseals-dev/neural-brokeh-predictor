# Neural Bokeh Predictor (C++23)

Takes an image from any diffusion model, predicts foreground / subject / background,
and renders lens-style bokeh (thin-lens circle of confusion, linear light, round discs,
highlight bloom). It is a post-process, not a change to the diffusion model.

    sudo apt-get install cmake g++ zlib1g-dev
    cmake -B build && cmake --build build -j && ctest --test-dir build
    ./build/nbp train weights.bin 1500
    ./build/nbp render in.png out.png --weights weights.bin
    ./build/nbp render in.png out.png --depth depth.pgm      # recommended for real images

## Limits
- The bundled network is tiny and trained only on synthetic shapes. Expect poor masks on
  photographs. Use `--depth` with a monocular depth model (white = near) for real work.
- `--track state.txt` forecasts subject position and focus for the NEXT frame of a sequence.
  It is an alpha-beta filter, not a neural video predictor. Delete the file for a new shot.
- Hidden background behind the subject cannot be recovered, so strong blur can leave halos.
- Depth-to-metre mapping is an assumption (about 0.8 m near, 8 m far).
- Input: 8-bit PNG (non-interlaced), PPM or PGM.

## Next step
Train on real image/mask/depth triples with a larger network.
