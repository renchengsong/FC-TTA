"""Main entry for FC-TTA: Frequency Calibration Test-Time Adaptation for rPPG."""

import argparse
import random

import numpy as np
import torch
from config import get_config
from dataset import data_loader
from neural_methods import trainer
from torch.utils.data import DataLoader

RANDOM_SEED = 100
torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed_all(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

general_generator = torch.Generator()
general_generator.manual_seed(RANDOM_SEED)
train_generator = torch.Generator()
train_generator.manual_seed(RANDOM_SEED)

SUPPORTED_DATASETS = {
    "UBFC-rPPG": data_loader.UBFCrPPGLoader.UBFCrPPGLoader,
    "PURE": data_loader.PURELoader.PURELoader,
    "MMPD": data_loader.MMPDLoader.MMPDLoader,
}


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def add_args(parser):
    parser.add_argument(
        "--config_file",
        required=False,
        default="configs/infer_configs/PURE_UBFC-rPPG_FAN.yaml",
        type=str,
        help="Path to experiment yaml.",
    )
    return parser


def build_trainer(config, data_loader_dict, mode):
    name = config.MODEL.NAME
    if name == "FAN":
        cls = trainer.FANTrainer_TTT.FANTrainer
    elif name == "RhythmMamba":
        cls = trainer.RhythmMambaTrainer_TTT.RhythmMambaTrainer
    else:
        raise ValueError(f"Unsupported model: {name}. Use FAN or RhythmMamba.")
    return cls(config, data_loader_dict)


def build_loader(config_data, name):
    if config_data.DATASET not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unsupported dataset {config_data.DATASET}. "
            f"Supported: {list(SUPPORTED_DATASETS.keys())}"
        )
    loader_cls = SUPPORTED_DATASETS[config_data.DATASET]
    return loader_cls(name=name, data_path=config_data.DATA_PATH, config_data=config_data)


def train_and_test(config, data_loader_dict):
    model_trainer = build_trainer(config, data_loader_dict, "train_and_test")
    model_trainer.train(data_loader_dict)
    model_trainer.test(data_loader_dict)


def test(config, data_loader_dict):
    model_trainer = build_trainer(config, data_loader_dict, "only_test")
    model_trainer.test(data_loader_dict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser = add_args(parser)
    parser = trainer.BaseTrainer.BaseTrainer.add_trainer_args(parser)
    parser = data_loader.BaseLoader.BaseLoader.add_data_loader_args(parser)
    args = parser.parse_args()

    config = get_config(args)
    print("Configuration:")
    print(config, end="\n\n")

    data_loader_dict = {}

    if config.TOOLBOX_MODE == "train_and_test":
        if config.TRAIN.DATA.DATASET and config.TRAIN.DATA.DATA_PATH:
            train_data = build_loader(config.TRAIN.DATA, "train")
            data_loader_dict["train"] = DataLoader(
                dataset=train_data,
                num_workers=8,
                batch_size=config.TRAIN.BATCH_SIZE,
                shuffle=True,
                worker_init_fn=seed_worker,
                generator=train_generator,
            )
        else:
            data_loader_dict["train"] = None

        if (
            config.VALID.DATA.DATASET
            and config.VALID.DATA.DATA_PATH
            and not config.TEST.USE_LAST_EPOCH
        ):
            valid_data = build_loader(config.VALID.DATA, "valid")
            data_loader_dict["valid"] = DataLoader(
                dataset=valid_data,
                num_workers=8,
                batch_size=config.TRAIN.BATCH_SIZE,
                shuffle=False,
                worker_init_fn=seed_worker,
                generator=general_generator,
            )
        else:
            data_loader_dict["valid"] = None

    if config.TOOLBOX_MODE in ("train_and_test", "only_test"):
        if config.TEST.DATA.DATASET and config.TEST.DATA.DATA_PATH:
            test_data = build_loader(config.TEST.DATA, "test")
            data_loader_dict["test"] = DataLoader(
                dataset=test_data,
                num_workers=8,
                batch_size=config.INFERENCE.BATCH_SIZE,
                shuffle=False,
                worker_init_fn=seed_worker,
                generator=general_generator,
            )
        else:
            data_loader_dict["test"] = None

    if config.TOOLBOX_MODE == "train_and_test":
        train_and_test(config, data_loader_dict)
    elif config.TOOLBOX_MODE == "only_test":
        test(config, data_loader_dict)
    else:
        raise ValueError("TOOLBOX_MODE must be train_and_test or only_test.")
