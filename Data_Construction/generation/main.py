import argparse
import os

from Create_dataset import Create_dataset
from Create_dataset_mine import Create_dataset_mine


"""
Generate labelled STEP sheet-metal models.

The default path now writes models directly under:
  SM_CAD_Model/train
  SM_CAD_Model/validate
  SM_CAD_Model/test
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate labelled sheet-metal STEP models with topology-disjoint train/validate/test splits."
    )
    parser.add_argument("--part_num", type=int, default=10000)
    parser.add_argument(
        "--output_root",
        default=str(Path(__file__).resolve().parents[2] / 'data' / 'SM_CAD_Model'),
        help="Output root. STEP files are written under train/validate/test subfolders.",
    )
    parser.add_argument(
        "--split_ratios",
        default="7,1.5,1.5",
        help="Train, validate, test ratios. Example: 7,1.5,1.5",
    )
    parser.add_argument(
        "--collected_root",
        default=str(Path(__file__).resolve().parents[2] / 'data' / 'My_Collected_Model_labeled'),
    )
    parser.add_argument(
        "--disable_collected",
        action="store_true",
        help="Generate only synthetic models; do not copy fixed collected test models.",
    )
    parser.add_argument(
        "--difficulty",
        choices=["standard", "hard"],
        default="hard",
        help="standard keeps the conservative generator; hard broadens base and feature dimensions.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Parallel STEP candidate workers. 0 selects an automatic multi-core worker count.",
    )
    parser.add_argument("--random_seed", type=int, default=1234)
    parser.add_argument("--max_attempts_per_combination", type=int, default=10)
    parser.add_argument("--max_total_attempts", type=int, default=None)
    parser.add_argument("--keep_existing_output", action="store_true")
    parser.add_argument(
        "--disable_train_label_coverage",
        action="store_true",
        help="Skip the final check that train contains all labels 0..12. Useful for tiny smoke datasets.",
    )
    parser.add_argument("--test_flag", type=int, default=1)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    part_num = args.part_num
    if args.num_workers <= 0:
        cpu_count = os.cpu_count() or 1
        args.num_workers = max(1, min(16, cpu_count - 2))
    # parts = Create_dataset(part_num)
    parts = Create_dataset_mine(
        part_num,
        output_root=args.output_root,
        overwrite_output=not args.keep_existing_output,
        random_seed=args.random_seed,
        max_attempts_per_combination=args.max_attempts_per_combination,
        max_total_attempts=args.max_total_attempts,
        split_ratios=args.split_ratios,
        collected_root="" if args.disable_collected else args.collected_root,
        require_train_all_labels=not args.disable_train_label_coverage,
        difficulty=args.difficulty,
        num_workers=args.num_workers,
    )

    if args.test_flag == 0:
        parts.create_part_test()
    elif args.test_flag == 1:
        parts.create_parts_with_h5_labels()
    elif args.test_flag == 2:
        parts.show_part()
    elif args.test_flag == 3:
        parts.show_feature(13)


