# assets

Four sample thermal images for demos and manual testing. They are not read by the application at
startup; you pick them yourself in the UI.

Part of [TDIP](../README.md).

| File | Size | Type | Pixel values |
|---|---|---|---|
| `FLIR_00001.tiff` | 346 KB | 16-bit grayscale, 640 x 512 | 5991 to 7745 |
| `FLIR_00002.tiff` | 304 KB | 16-bit grayscale, 640 x 512 | 6045 to 7882 |
| `FLIR_08865.jpeg` | 152 KB | 8-bit grayscale, 640 x 512 | 0 to 255 |
| `FLIR_08987.jpeg` | 151 KB | 8-bit grayscale, 640 x 512 | 0 to 255 |

The 16-bit values are raw sensor counts, not calibrated temperatures. The app scales them to the
0 to 1 range for processing and restores the original range on download.

## Ways to use them

- **Denoise:** Capture tab, **Denoise image file**. Set **Add test noise** above 0 to treat the file as
  clean, add noise and get PSNR and SSIM against the original.
- **On the 3D stage:** Home tab, **Add image**. Aim the active camera at the panel and press Capture to
  denoise the original image.
- **Inpainting:** Inpaint tab. A generated hole (random pixels, scratches, centre block) gives a
  scored result; an uploaded mask or an image with an embedded mask does not have a clean original.

## Observations recorded so far

`FLIR_00001.tiff` is nearly noise-free: the app estimates its noise at 0.23% of the full range. The
default 1000 denoising steps leave the result visibly softer than the input; 3000 steps recovers most
detail. See [../CHANGELOG.md](../CHANGELOG.md). No systematic benchmark over these four images has been
run yet.

## Origin and license

The file names match frames of the FLIR ADAS thermal dataset, which the notebook in
[../ml-models](../ml-models/README.md) also uses. That origin has not been verified. Check the
dataset's terms of use before sharing these files outside your team.
