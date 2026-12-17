import os

from typing import Dict, Any
from fsspec.core import get_compression
from torch.utils.data import Dataset
import pandas as pd
import PIL.Image as Image
import torch
from torchvision.io import read_image
from torchvision.transforms import v2
from torchvision import transforms
import dask.array as da
from tqdm import tqdm
from transformers import DataCollatorForLanguageModeling, AutoTokenizer
from utils.generic import get_supported_text_modalities, get_text_modalities


def extract_normalize_info(transform):
    if isinstance(transform, v2.Compose):
        for t in transform.transforms:
            if isinstance(t, v2.Normalize):
                return True, {"mean": t.mean, "std": t.std}
    return False, None


def create_labels(metadata, label_names) -> pd.DataFrame:
    labels = metadata[label_names].copy()
    labels = labels.fillna(0)
    labels.replace(-1, 0, inplace=True)
    assert all((labels == 0) | (labels == 1))
    return labels


def merge_and_get_metadata_split(fn_metadata, fn_metadata_text, split, debug, num_train_sample=0):
    metadata = pd.read_csv(fn_metadata)
    metadata_text = pd.read_csv(fn_metadata_text)

    # Process 'study' column in fn_metadata_text to match 'study_id' format (no 's' in the beginning)
    metadata_text["study_id"] = metadata_text["study"].str[1:].astype(int)

    # Check if "impression_plus_findings" is available for backward compatitibility
    if "impression_plus_findings" in metadata_text.columns:
        metadata = metadata.merge(
            metadata_text[["study_id", "findings", "impression", "impression_plus_findings"]], on="study_id", how="left"
        )
    else:
        # Merge metadata_text into metadata based on study_id
        metadata = metadata.merge(
            metadata_text[["study_id", "findings", "impression"]], on="study_id", how="left"
        )

    # Filter by split
    metadata_split = metadata[metadata["split"] == split]

    if split != 'train' and debug:
        raise Exception("DEBUG SHOULD BE SET TO TRUE ONLY ON THE TRAINING SET")

    if debug:
        metadata_split = metadata_split[:num_train_sample]

    return metadata_split


def get_metadata_split(fn_metadata, split, debug, num_train_sample=0):
    metadata = pd.read_csv(fn_metadata)
    if split != 'train' and debug:
        raise Exception("DEBUG SHOULD BE SET TO TRUE ONLY ON THE TRAINING SET")
    if debug:
        metadata = metadata[:num_train_sample]
    metadata_split = metadata[metadata["split"] == split]
    return metadata_split


def get_transform_dask_basic(img_size):
    # TODO fix
    transform = v2.Compose(
        [
            v2.ToTensor(),
            v2.ToPILImage(),
            v2.Resize(
                size=(img_size, img_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            v2.ToTensor(),
        ]
    )
    return transform


def get_transform_folder_basic(
    img_size: int,
    normalize: bool,
    normalize_kwargs: Dict[str, Any]
):
    tfs = [
        v2.Grayscale(num_output_channels=1),
        v2.Resize(
            size=(img_size, img_size),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ]
    if normalize:
        tfs.append(v2.Normalize(**normalize_kwargs))

    tf = v2.Compose(tfs)
    return tf



def get_transform_folder_mae(
    img_size: int,
    resize_crop: bool,
    resize_crop_kwargs: Dict[str, Any],
    rotation: bool,
    rotation_kwargs: Dict[str, Any],
    horizontal_flip: bool,
    normalize: bool,
    normalize_kwargs: Dict[str, Any],
    jitter: bool,
    jitter_kwargs: Dict[str, Any]
):
    tfs = []
    tfs.append(v2.Grayscale(num_output_channels=1))
    if resize_crop:
        tfs.append(v2.RandomResizedCrop(**resize_crop_kwargs))
    else:
        tfs.append(v2.Resize(size=(img_size, img_size)))
    if rotation:
        tfs.append(v2.RandomRotation(**rotation_kwargs))
    if horizontal_flip:
        tfs.append(v2.RandomHorizontalFlip())
    if jitter:
        tfs.append(v2.RandomApply([v2.ColorJitter(**jitter_kwargs)], p=0.8))
    tfs.append(v2.ToImage())
    tfs.append(v2.ToDtype(torch.float32, scale=True))
    if normalize:
        tfs.append(v2.Normalize(**normalize_kwargs))
    tf = v2.Compose(tfs)
    return tf


class MimicCXRDatasetFolder(Dataset):

    def __init__(
        self,
        transform,
        dir_data,
        fn_metadata,
        fn_metadata_text,
        img_size,
        target_list,
        split,
        debug,
        num_train_sample,
        modality_names,
        tokenizer,
    ):
        self.num_train_sample = num_train_sample
        self.dir_data = dir_data
        self.img_size = img_size
        self.transform = transform
        normalize, normalize_kwargs = extract_normalize_info(self.transform )
        self.transform_basic = get_transform_folder_basic(img_size, normalize, normalize_kwargs)
        self.fn_metadata = fn_metadata
        self.fn_metadata_text = fn_metadata_text
        self.modality_names = modality_names
        self.text_modalities = get_text_modalities(modality_names)

        assert all(tm in get_supported_text_modalities() for tm in self.text_modalities)

        self.metadata = merge_and_get_metadata_split(
            fn_metadata, self.fn_metadata_text, split, debug, self.num_train_sample
        )
        self.split = split

        self.label_names = target_list
        self.labels = create_labels(self.metadata, self.label_names)

        # Tokenizer Setup
        self.tokenizer_config = tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_config.pretrained_model_name
        )
        self.max_len = self.tokenizer_config.max_len
        self.truncation = self.tokenizer_config.truncation

        # Text Modalities Processing
        self.ids_default, self.attention_mask_default = self.encode_lines(["default"])
        self.ids = {}
        self.attention_mask = {}
        text_modalities_pbar = tqdm(self.text_modalities)
        for tm in text_modalities_pbar:
            text_modalities_pbar.set_description("Processing " + tm + " " + split)
            if tm in self.metadata.columns:
                self.ids[tm], self.attention_mask[tm] = self.encode_lines(
                    self.metadata[tm].fillna("").tolist()
                )
            else:
                raise Exception("Requested Text Modality not available in dataset")

    def encode_lines(self, lines):
        batch_encoding = self.tokenizer(
            lines,
            add_special_tokens=True,
            max_length=self.max_len,
            truncation=self.truncation,
            padding="max_length",
        )
        return batch_encoding["input_ids"], batch_encoding["attention_mask"]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        label_values = self.labels.iloc[index]
        metadata = self.metadata.iloc[index]
        patient_id = str(metadata["subject_id"])
        study_id = str(metadata["study_id"])
        frontal_id = str(metadata["frontal_id"])
        lateral_id = str(metadata["lateral_id"])
        fn_frontal = os.path.join(
            self.dir_data,
            "p" + patient_id[:2],
            "p" + patient_id,
            "s" + study_id,
            frontal_id + ".jpg",
        )
        fn_lateral = os.path.join(
            self.dir_data,
            "p" + patient_id[:2],
            "p" + patient_id,
            "s" + study_id,
            lateral_id + ".jpg",
        )

        sample = {
            "frontal": torch.zeros([1, self.img_size, self.img_size]),
            "lateral": torch.zeros([1, self.img_size, self.img_size]),
        }

        avail_mod = {
            "frontal": False,
            "lateral": False,
        }

        for tm in self.text_modalities:
            sample[tm] = {
                "input_ids": torch.tensor(self.ids_default[0], dtype=torch.long),
                "attention_mask": torch.tensor(
                    self.attention_mask_default[0], dtype=torch.int
                ),
            }
            avail_mod[tm] = False

        label = torch.tensor(label_values.values.astype(int)).float()

        if os.path.exists(fn_frontal):
            img_frontal = read_image(fn_frontal)
            if self.split == "train":
                img_frontal = self.transform(img_frontal)
            else:
                img_frontal = self.transform_basic(img_frontal)
            sample["frontal"] = img_frontal
            avail_mod["frontal"] = 1.0
        if os.path.exists(fn_lateral):
            img_lateral = read_image(fn_lateral)
            if self.split == "train":
                img_lateral = self.transform(img_lateral)
            else:
                img_lateral = self.transform_basic(img_lateral)
            sample["lateral"] = img_lateral
            avail_mod["lateral"] = 1.0

        for tm in self.text_modalities:
            if tm in metadata and pd.notna(metadata[tm]) and metadata[tm].strip():
                sample[tm] = {
                    "input_ids": torch.tensor(self.ids[tm][index], dtype=torch.long),
                    "attention_mask": torch.tensor(
                        self.attention_mask[tm][index], dtype=torch.int
                    ),
                }
                avail_mod[tm] = True

        return sample, label, avail_mod
