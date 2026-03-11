#!/usr/bin/env python
"""
Data preprocessing script for image captioning.
Prepares dataset files for training, validation, and testing.
"""
import sys
import os
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.data_utils import create_input_files


def main():
    parser = argparse.ArgumentParser(description='Preprocess image captioning dataset')
    parser.add_argument('--dataset', type=str, default='coco',
                        choices=['coco', 'flickr8k', 'flickr30k'],
                        help='Dataset to preprocess')
    parser.add_argument('--karpathy_json', type=str, required=True,
                        help='Path to Karpathy JSON file with splits and captions')
    parser.add_argument('--image_folder', type=str, required=True,
                        help='Folder with downloaded images')
    parser.add_argument('--output_folder', type=str, required=True,
                        help='Folder to save processed files')
    parser.add_argument('--captions_per_image', type=int, default=5,
                        help='Number of captions to sample per image')
    parser.add_argument('--min_word_freq', type=int, default=5,
                        help='Minimum word frequency threshold')
    parser.add_argument('--max_len', type=int, default=100,
                        help='Maximum caption length')

    args = parser.parse_args()

    create_input_files(
        dataset=args.dataset,
        karpathy_json_path=args.karpathy_json,
        image_folder=args.image_folder,
        captions_per_image=args.captions_per_image,
        min_word_freq=args.min_word_freq,
        output_folder=args.output_folder,
        max_len=args.max_len
    )

    print(f"\nPreprocessing complete. Files saved to: {args.output_folder}")


if __name__ == '__main__':
    main()
