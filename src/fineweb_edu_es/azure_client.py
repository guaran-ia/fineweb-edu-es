import os
from functools import lru_cache
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv
from openai import AzureOpenAI


_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"

_REQUIRED_AZURE_VARS = (
    "AZURE_ENDPOINT",
    "AZURE_API_KEY",
    "AZURE_API_VERSION",
    "AZURE_DEPLOYMENT",
)


def load_environment() -> None:
    """
    Load environment variables from the project root .env file.

    Existing system environment variables take precedence over values
    contained in the .env file.
    """

    if _ENV_PATH.exists():
        load_dotenv(
            dotenv_path=_ENV_PATH,
            override=False,
        )


@lru_cache(maxsize=1)
def get_azure_config() -> Dict[str, str]:
    """
    Load and validate the Azure OpenAI configuration.

    Returns:
        Dictionary containing the required Azure configuration.

    Raises:
        RuntimeError:
            If one or more required environment variables are missing.
    """

    load_environment()

    config = {
        variable: os.getenv(variable, "").strip()
        for variable in _REQUIRED_AZURE_VARS
    }

    missing_vars = [
        variable
        for variable, value in config.items()
        if not value
    ]

    if missing_vars:
        raise RuntimeError(
            "Missing Azure environment variables: "
            + ", ".join(missing_vars)
        )

    return config


def create_azure_client() -> AzureOpenAI:
    """Create and return an authenticated Azure OpenAI client."""

    config = get_azure_config()

    return AzureOpenAI(
        azure_endpoint=config["AZURE_ENDPOINT"],
        api_key=config["AZURE_API_KEY"],
        api_version=config["AZURE_API_VERSION"],
    )


def get_deployment_name() -> str:
    """Return the Azure deployment used for document refinement."""

    return get_azure_config()["AZURE_DEPLOYMENT"]