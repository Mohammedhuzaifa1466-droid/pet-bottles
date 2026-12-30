# Dataset attribution

This starter dataset is derived from TACO (Trash Annotations in Context), by Pedro F. Proença and Pedro Simões: https://github.com/pedropro/TACO.

Dataset record: https://doi.org/10.5281/zenodo.3587843

Dataset record license: CC BY 4.0. Source image URLs, original per-image license notes, and split/category metadata are listed in `manifest.csv`. The source annotation's license field is preserved as-is; `not specified` means no image-level license was recorded there.

TACO categories `Clear plastic bottle` and `Other plastic bottle` are merged as `plastic_bottle`; `Glass bottle`-only images are included as negatives. TACO does not verify PET resin composition, so this is not PET-specific ground truth. The TACO toolkit source code has its own license; this file documents the dataset license, which is separate.
