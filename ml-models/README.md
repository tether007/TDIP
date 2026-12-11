# ml-models

The owner's research notebook and the weight files it produced. The application does **not** need
these files to run: the recommended denoisers (`skip_plus`, `skip_ref`) and all inpainting recipes
start from random weights for every image. These files only matter for the notebook networks, and
only for the optional "start from saved weights" setting.

Part of [TDIP](../README.md). Used by [../backend/README.md](../backend/README.md).

## Contents

| File | Size | What it is |
|---|---|---|
| `MPP_Preprocessing.ipynb` | 11 MB | The research notebook (164 cells, outputs included). Builds and compares the networks |
| `model_2_unet_lbfgs.pth` | 30.9 MB | `UNetDIP` state dict, fitted with L-BFGS (100 steps) |
| `model_3_attention_resunet_optimized.pth` | 32.6 MB | `AttentionResUNetDIP` state dict, fitted with Adam lr 1e-3 for 1500 steps |

Weights the backend still knows about but that are **not in this folder right now**:
`model_1.pth`, `model_2_unet.pth`, `model_3_attention_resunet.pth`. For those three presets the app
reports `checkpoint_available: false` and disables the warm-start option. Everything else about them
works, because a fresh network is used by default.

## What the notebook does

1. Downloads one 16-bit thermal frame from the FLIR ADAS dataset on Kaggle
   (`deepnewbie/flir-thermal-images-dataset`, `FLIR_ADAS_1_3/train/thermal_16_bit`, first TIFF).
   This needs internet access and a Kaggle-capable environment (paths are for Google Colab).
2. Normalises it to [0, 1], adds Gaussian noise (std 0.02) to simulate a noisy capture, and also
   cuts a rectangular hole (rows 150 to 300, columns 100 to 200) with a matching mask to explore
   inpainting.
3. Builds and trains four networks as Deep Image Prior models, fitting each to that **single** noisy image
   with PSNR and SSIM tracked against the clean one:

   | Model | Network | Optimiser (notebook) |
   |---|---|---|
   | V0 | `SimpleDIP`, a small encoder-decoder (not used by the backend) | Adam 1e-3 |
   | V1 | `DIP_V1`, encoder-decoder | Adam 5e-4, 200 steps |
   | V2 | `UNetDIP`, U-Net with skip connections | Adam 5e-4, 200 steps; also L-BFGS, 100 steps |
   | V3 | `AttentionResUNetDIP`, residual blocks and attention gates | Adam 5e-4, 200 steps; Adam 1e-3, 1500 steps; also L-BFGS, 100 steps |

4. Saves the fitted weights (`torch.save(model.state_dict(), "/content/models_trained/....pth")`),
   profiles parameter counts, latency and memory, and discusses deployment on a small microcontroller.

## Results reported by the notebook

These are the notebook's own numbers, from one image with simulated noise (std 0.02). They are not
re-measured by this project and should not be read as general performance.

| Model | Optimiser | Steps | Peak PSNR | Peak SSIM |
|---|---|---|---|---|
| V1 encoder-decoder | Adam | 200 | 28.06 dB | 0.7721 |
| V2 U-Net | Adam | 200 | 29.97 dB | 0.8480 |
| V2 U-Net | L-BFGS | 100 | 31.52 dB | 0.8283 |
| V3 Attention ResU-Net | Adam (lr 1e-3) | 1500 | 29.67 dB | 0.8693 |
| V3 Attention ResU-Net | L-BFGS | 100 | 30.71 dB | 0.7526 |

Profile, from the notebook: V1 has 19,105 parameters (8.6 ms per pass), V2 7,699,009 parameters
(103.7 ms), V3 8,133,546 parameters (164.0 ms, about 1.5 GB peak GPU memory). The notebook's summary
concludes that L-BFGS reaches its best quality in about 40 to 50 steps where Adam needs 100 to 1000 or
more, and that V3 gives the best structural similarity at the highest cost.

## How the application uses this folder

- `backend/app/architectures.py` contains the three network classes, **copied unchanged** from the
  notebook. Layer names must match the saved state dicts, so they must not be renamed.
- `backend/app/engine.py` registers one preset per saved model and loads the weights with
  `torch.load(..., weights_only=True)` and `load_state_dict(strict=True)` when "Start from saved .pth
  weights" is ticked. The files are looked up by their exact names in this folder.
- **Important:** these weights were fitted to one particular image. A DIP network is not a trained
  denoiser, so starting from them gives a different, usually worse, result than a fresh start on another
  image. The app shows a warning when the option is on.

## Regenerating or replacing weights

1. Open `MPP_Preprocessing.ipynb` in Colab (or adapt the paths) and run the model you want.
2. Copy the saved `.pth` file into this folder with the exact name the preset expects:
   `model_1.pth`, `model_2_unet.pth`, `model_2_unet_lbfgs.pth`, `model_3_attention_resunet.pth` or
   `model_3_attention_resunet_optimized.pth`.
3. Restart the backend. `GET /api/models` then reports `checkpoint_available: true` for it.

The notebook also saves `model_3_attention_resunet_lbfgs.pth`. The backend has no preset for it, so it
is not used.

## Size note

The notebook is large because its saved outputs and embedded images are included. Clear the outputs
before committing if repository size matters.
