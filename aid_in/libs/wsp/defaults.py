"""Default values for weight-space programming helpers."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

PROGRAM_FILE_NAME = "wsp_program.json"
"""Weight-space program file name in a programmed model folder."""

PROGRAMS_HISTORY_FILE_NAME = "wsp_programs.json"
"""Accepted weight-space program history file name in a programmed model folder."""

REPORT_FILE_NAME = "wsp_report.json"
"""Weight-space programming report file name in a programmed model folder."""

RESULTS_FOLDER_NAME = "WSP-Results"
"""Weight-space programming evaluation results folder name in a model folder."""

DEFAULT_PROGRAM_VERSION = 1
"""Default weight-space program schema version."""

SUPPORTED_PROGRAM_VERSIONS = (1,)
"""Supported weight-space program schema versions."""

WEIGHT_TYPE_AUTO = "auto"
"""Weight type name for selecting every available weight slot."""

WEIGHT_TYPE_MODEL = "model"
"""Weight type name for the raw model weights."""

WEIGHT_TYPE_EMA = "ema"
"""Weight type name for the exponential moving average weights."""

WEIGHT_TYPE_NAMES = (WEIGHT_TYPE_AUTO, WEIGHT_TYPE_MODEL, WEIGHT_TYPE_EMA)
"""Allowed weight type names."""

DEFAULT_WEIGHT_TYPE = WEIGHT_TYPE_AUTO
"""Default weight type name."""

DEFAULT_PART_NAMES = ("denoiser", "generator")
"""Preferred model part names when a command does not select a part."""

GAN_FAMILY = "gan"
"""GAN model family name."""

DDPM_FAMILY = "ddpm"
"""DDPM model family name."""

DIT_FAMILY = "dit"
"""DiT model family name."""

FM_FAMILY = "fm"
"""FM model family name."""

MODEL_FAMILY_NAMES = (GAN_FAMILY, DDPM_FAMILY, DIT_FAMILY, FM_FAMILY)
"""Supported model family names."""

MODELERS_CONFIGURATION_NAME = "modelers_config.json"
"""Modelers configuration file name in a model folder."""

COORDINATORS_CONFIGURATION_NAME = "coords_config.json"
"""Coordinators configuration file name in a model folder."""

MODEL_SAVES_FOLDER_NAME = "model_saves"
"""Model saves folder name in a model folder."""

CHECKPOINT_COMPRESS_LEVEL = 5
"""Zip compression level of a model state archive."""

DEFAULT_LANGUAGE_MODEL_BASE_URL = "https://api.openai.com/v1"
"""Default OpenAI-compatible language model service base URL."""

DEFAULT_LANGUAGE_MODEL_NAME = "gpt-4o-mini"
"""Default OpenAI-compatible language model name."""

DEFAULT_LANGUAGE_MODEL_TIMEOUT_SECONDS = 120.0
"""Default language model request timeout in seconds."""

LANGUAGE_MODEL_BASE_URL_ENVIRONMENT_NAME = "AID_IN_WSP_LLM_BASE_URL"
"""Environment variable name for the language model service base URL."""

LANGUAGE_MODEL_API_KEY_ENVIRONMENT_NAME = "AID_IN_WSP_LLM_API_KEY"
"""Environment variable name for the language model service API key."""

LANGUAGE_MODEL_NAME_ENVIRONMENT_NAME = "AID_IN_WSP_LLM_MODEL"
"""Environment variable name for the language model name."""

LANGUAGE_MODEL_TIMEOUT_ENVIRONMENT_NAME = "AID_IN_WSP_LLM_TIMEOUT_SECONDS"
"""Environment variable name for the language model request timeout."""

DEFAULT_MAX_TENSOR_COUNT = 200
"""Default maximum number of tensor catalog entries in a language model prompt."""

DEFAULT_MAX_ITERATION_COUNT = 3
"""Default maximum iteration count of the closed-loop programming agent."""
