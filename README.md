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

## Software and optimization

The full-model environment inspected for this release uses Python 3.10.16, pythonocc-core 7.9.0, PyTorch 2.11.0+cu128, PyTorch Geometric 2.6.1, NumPy 1.26.4, h5py 3.13.0, and scikit-learn 1.6.1. Use a PyTorch build compatible with the training device. The baseline directories describe their own dependencies. Hierarchical-CADNet uses TensorFlow.

Training configuration defaults are defined in each experiment's entry point.

SM-GNN uses class-weighted cross-entropy with label smoothing of 0.02. The symmetry-consistency coefficient increases to 0.2 over the first ten epochs. The six-layer EdgeEnhancedGAT backbone operates on physical adjacency edges, followed by residual mean blending across depths and gated fusion of paired faces.

The ablation variants use Adam with cosine annealing and the same learning rate, weight decay, and batch size as SM-GNN. Hierarchical-CADNet applies coupled weight decay to the gradients before its Adam update.

In the domain-knowledge ablation, virtual symmetry edges, gated symmetry fusion, and the symmetry-consistency loss are removed. The EdgeEnhancedGAT ablation replaces the attention backbone with a GCN backbone and also removes its residual mean blending. Each ablation therefore assesses the combined changes in the corresponding variant.

## Evaluation protocol

The training budget is 100 epochs. The revised comparison and ablation commands use seeds 1234 through 1238. Within each run, validation overall accuracy (OA) determines the checkpoint for test evaluation. Report the mean and sample standard deviation of face-level test OA and macro F1 across the complete set of seeds. For the ablation learning curves, compute statistics across matched runs at each epoch. Normalized validation AULC is the arithmetic mean of the 100 epoch values within a run.

To aggregate your own run directories, replace the directory pattern below with your experiment path. Keep the literal `{seed}` in the pattern. The utility reads each run's configuration and test metrics. In ablation mode it also checks the 100-epoch validation history.

```sh
python Performance_Comparison/summarize_runs.py "runs/my_method_seed{seed}"
python Performance_Comparison/summarize_runs.py "runs/my_variant_seed{seed}" --protocol ablation
```

## Data and third-party code

The distribution contains source code and static configuration. Generated parts, collected CAD models, training histories, evaluation results, and trained weights are external to this repository. Regenerating synthetic samples may also depend on the CAD kernel version and generator configuration.

The source export was checked for Python syntax and documented entry points. End-to-end training and preprocessing were not rerun during packaging.

The baseline implementations and CAD construction code build on the respective upstream projects. Their license and attribution notices apply to those components. BRepNet carries CC BY-NC-SA 4.0 terms, UV-Net and Hierarchical-CADNet carry MIT notices, and Hierarchical-BRep-Graphs carries an MIT No Attribution notice. The SheetMetalNet and SMCAD sources carry MIT notices.
