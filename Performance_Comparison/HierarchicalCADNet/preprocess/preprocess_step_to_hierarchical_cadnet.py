"""Convert the sheet-metal STEP split to Hierarchical CADNet native H5 files.

This is the comparison-dataset entry point. It writes:
- model_graphs/<split>/*.h5: one hierarchical graph per STEP model
- merged_graphs/<split>_graphs.h5: split-level graph files
- batches/<split>_batches.h5: edge/adj variant inputs
- sub_batches/<split>_sub_batches.h5: sub variant inputs
"""

from preprocess_sheet_metal_10k import main


if __name__ == "__main__":
    raise SystemExit(main())


