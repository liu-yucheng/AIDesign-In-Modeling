"""Shared helpers for weight-space programming tests."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import pathlib
import shutil

import torch


def prepare_test_model(tmp_path: pathlib.Path, family: str, name: str = "source") -> pathlib.Path:
    """Create a temporary model folder with a saved current state checkpoint.

    Args:
        tmp_path (pathlib.Path): Temporary test directory.
        family (str): Model family name.
        name (str): Output folder name under the temporary test directory.

    Returns:
        pathlib.Path: Prepared model folder path.
    """
    destination = tmp_path / name
    repository_path = pathlib.Path(__file__).resolve().parents[3]
    source = repository_path / "aid_in_default_configs" / "test_data" / family / "test_model"
    shutil.copytree(source, destination)

    if family == "gan":
        from aid_in.libs.gan import configs, modelers

        configuration = configs.ModelersConfig.verify(configs.ModelersConfig.load_from_path(destination))
        configs.ModelersConfig.save_to_path(configuration, destination)
        torch.manual_seed(101)
        generator = modelers.GenModeler(
            destination,
            configuration["generator"],
            torch.device("cpu"),
            0,
            train=False,
        )
        generator.save(epoch_number=0, reset_history=True)
        torch.manual_seed(102)
        discriminator = modelers.DiscModeler(
            destination,
            configuration["discriminator"],
            torch.device("cpu"),
            0,
            train=False,
        )
        discriminator.save(epoch_number=0, reset_history=True)
    elif family == "ddpm":
        from aid_in.libs.ddpm import configs, modelers

        configuration = configs.ModelersConfig.verify(configs.ModelersConfig.load_from_path(destination))
        configs.ModelersConfig.save_to_path(configuration, destination)
        torch.manual_seed(101)
        modeler = modelers.DenoiserModeler(
            destination,
            configuration["denoiser"],
            torch.device("cpu"),
            0,
            train=False,
        )
        modeler.save(epoch_number=0, reset_history=True)
    elif family == "dit":
        from aid_in.libs.dit import configs, modelers

        configuration = configs.ModelersConfig.verify(configs.ModelersConfig.load_from_path(destination))
        configs.ModelersConfig.save_to_path(configuration, destination)
        torch.manual_seed(101)
        modeler = modelers.DenoiserModeler(
            destination,
            configuration["denoiser"],
            torch.device("cpu"),
            0,
            train=False,
        )
        modeler.save(epoch_number=0, reset_history=True)
    else:
        from aid_in.libs.fm import configs, modelers

        configuration = configs.ModelersConfig.verify(configs.ModelersConfig.load_from_path(destination))
        configs.ModelersConfig.save_to_path(configuration, destination)
        torch.manual_seed(101)
        modeler = modelers.DenoiserModeler(
            destination,
            configuration["denoiser"],
            torch.device("cpu"),
            0,
            train=False,
        )
        modeler.save(epoch_number=0, reset_history=True)

    return destination
