# AGENTS

## Purpose

This repository provides lightweight PyTorch dataset utilities for the Waymo Open Dataset.

## Key Files

- `src/datasets/waymo.py`: streaming dataset + dataloader helpers.
- `pyproject.toml`: project dependencies and metadata.

## Usage Notes

- The dataset reads from GCS paths for train/val/test splits.
- Ensure `gcloud auth login` has been completed before running.
