# dl-with-waymo

PyTorch dataset utilities for streaming Waymo Open Dataset perception frames from GCS.

## Setup

```bash
uv venv
source .venv/bin/activate
uv pip install -e .
```

## Usage

```python
from src.datasets.waymo import create_waymo_dataloaders

loaders = create_waymo_dataloaders(batch_size=2, num_workers=2, shuffle_files=True)
for batch in loaders["train"]:
    frames = batch
```

## Notes

- Data is read from `gs://waymo_open_dataset_v_1_4_3/individual_files`.
- You must authenticate with GCS (`gcloud auth login`) before streaming data.
