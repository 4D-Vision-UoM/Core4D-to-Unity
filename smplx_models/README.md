# SMPL-X Models

This directory should contain the SMPL-X model files required for the CORE4D to Unity converter.

## Required Files

The following files are needed in the `smplx/` subdirectory:
- `SMPLX_FEMALE.npz`
- `SMPLX_MALE.npz` 
- `SMPLX_NEUTRAL.npz`

## How to Obtain

These files are too large for GitHub (>100MB each). Download them from the official SMPL-X website:

1. Visit: https://smpl-x.is.tue.mpg.de/
2. Register and download the models
3. Place the `.npz` files in the `smplx_models/smplx/` directory

## Usage

The converter script `core4d_to_unity.py` will automatically load these models when processing CORE4D data.
