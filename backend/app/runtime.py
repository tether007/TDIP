"""Shared GPU job executor: one job at a time across denoising and inpainting."""
from concurrent.futures import ThreadPoolExecutor

executor = ThreadPoolExecutor(max_workers=1)
