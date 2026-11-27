# SM-GNN for sheet metal feature recognition

SM-GNN assigns a manufacturing-feature class to each face of a sheet metal boundary representation (B-Rep). The experiment starts with face-labeled STEP parts, converts each part into the representation used by the chosen network, and evaluates predictions against the face labels. This repository contains the source for SMCAD+ construction, SM-GNN training, baseline comparisons, and the two component ablations.

## Repository layout

| Directory | Contents |
| --- | --- |
| [Data_Construction](Data_Construction/) | Parametric sheet metal generation, STEP labeling, and conversion to HDF5 with and without the symmetry prior |
| [Model_Training](Model_Training/) | Full SM-GNN encoder, classification head, objective, and training entry point |
| [Performance_Comparison](Performance_Comparison/) | Native STEP preprocessing and training for BRepNet, UV-Net, Hierarchical-CADNet, and SheetMetalNet, plus cross-run metric aggregation |
| [Ablation_Experiments](Ablation_Experiments/) | Training and model definitions for the symmetry-prior and EdgeEnhancedGAT ablations |

## Running the experiments

1. Follow the [dataset instructions](Data_Construction/) to prepare face-labeled STEP models. Keep the split membership fixed across methods. The manuscript split contains 7,000 training, 1,500 validation, and 1,500 test parts. Six externally collected models form part of that split. Reproducing those exact inputs requires the corresponding STEP files.
2. Convert the STEP partitions to HDF5 for SM-GNN. The full network uses the symmetry-enabled representation. Each face has 13 manual input channels and a sampled surface grid. For each physical edge, the network concatenates eight manual channels (including the edge-type flag) and 16 learned curve channels. Directed symmetry relations supply the node pairs for gated fusion.
3. Run the [full model](Model_Training/) and convert the same STEP partitions with the native preprocessors for [BRepNet](Performance_Comparison/BRepNet/), [UV-Net](Performance_Comparison/UVNet/), [Hierarchical-CADNet](Performance_Comparison/HierarchicalCADNet/), and [SheetMetalNet](Performance_Comparison/SheetMetalNet/). The manuscript comparison uses the Sub variant of Hierarchical-CADNet.
4. Run the full model and the two reduced models with five matched seeds. Use a fresh output directory for the revised protocol.

Run the following commands from the repository root in the appropriate environment. Paths under `data/` refer to locally prepared inputs and outputs. Provide the six collected STEP models in `data/My_Collected_Model_labeled/` for the original data-generation protocol.

```sh
python Data_Construction/generation/main.py --part_num 10000 --num_workers 8
python Data_Construction/conversion/upgrade_full_model_h5_edge_counts.py --source_mode step_manifest --num_workers 8
python Model_Training/Train.py --run_five_seeds --epochs 100
python Ablation_Experiments/Train.py --ablation_type all --run_five_seeds --epochs 100
```

For native baseline preprocessing, provide the same split manifest and labeled STEP files for each method. The manifest must resolve to the STEP paths on the current machine. The SheetMetalNet preprocessor can instead scan the three split directories directly.

```sh
python Performance_Comparison/SheetMetalNet/preprocess_step_to_sheetmetalnet_native.py --scan_split_folders --num_workers 8
python Performance_Comparison/BRepNet/preprocess_step_to_brepnet.py --manifest data/SM_CAD_Model/split_records/split_manifest.csv --num_workers 8
python Performance_Comparison/UVNet/preprocess_step_to_uvnet.py --manifest data/SM_CAD_Model/split_records/split_manifest.csv --num_workers 8
python Performance_Comparison/HierarchicalCADNet/preprocess/preprocess_step_to_hierarchical_cadnet.py --manifest data/SM_CAD_Model/split_records/split_manifest.csv --num_workers 8
python Performance_Comparison/SheetMetalNet/Train.py --run_five_seeds --epochs 100
python Performance_Comparison/BRepNet/Train.py --run_five_seeds --epochs 100
python Performance_Comparison/UVNet/Train.py --run_five_seeds --epochs 100
python Performance_Comparison/HierarchicalCADNet/Run_All_Comparison_Experiments.py --variants sub --epochs 100
```

The scripts also expose input and output path arguments. Consult each entry point's `--help` before using an existing dataset directory. The conversion script supports resuming from its temporary files and can replace existing HDF5 outputs.
