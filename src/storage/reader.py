"""Read-only storage interface for the analysis pipeline.

The analysis pipeline only reads experiment results, never writes them.
This is a deliberate separation from the training pipeline's StorageRepository
which has save/load/exists. Analysis gets read-only access: load() and list().

The same S3-compatible implementation works against MinIO (local), AWS S3,
and Azure Blob Storage. The endpoint_url in the config is the only thing
that changes between them.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import boto3
from botocore.config import Config as BotoConfig

from src.config import AnalysisConfig

logger = logging.getLogger(__name__)


class MetricsReader(ABC):
    """Read-only interface for pulling experiment results from object storage.

    Single responsibility: fetch bytes by key from a specific bucket.
    The ResultsLoader (in results/loader.py) handles JSON parsing and
    type conversion on top of this.
    """

    @abstractmethod
    def load(self, bucket: str, key: str) -> bytes:
        """Fetch raw bytes for a given key in a given bucket."""
        ...

    @abstractmethod
    def list_keys(self, bucket: str, prefix: str) -> list[str]:
        """List all keys under a prefix in a bucket."""
        ...


class S3MetricsReader(MetricsReader):
    """Reads from any S3-compatible backend (MinIO, AWS S3, Azure via gateway).

    Constructed once from the AnalysisConfig and reused for all reads.
    Uses unsigned payload to work with MinIO which does not support
    chunked transfer encoding on all endpoints.
    """

    def __init__(self, config: AnalysisConfig) -> None:
        self._client = boto3.client(
            "s3",
            endpoint_url=config.endpoint_url,
            aws_access_key_id=config.access_key,
            aws_secret_access_key=config.secret_key,
            config=BotoConfig(signature_version="s3v4"),
        )

    def load(self, bucket: str, key: str) -> bytes:
        response = self._client.get_object(Bucket=bucket, Key=key)
        return response["Body"].read()

    def list_keys(self, bucket: str, prefix: str) -> list[str]:
        keys: list[str] = []
        paginator = self._client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                keys.append(obj["Key"])
        return keys


def build_reader(config: AnalysisConfig) -> MetricsReader:
    """Factory: constructs the appropriate reader from config.

    Currently only S3-compatible storage is supported. If Azure Blob
    native SDK support is needed later, add an AzureBlobMetricsReader
    implementing the same MetricsReader interface and route here based
    on a config field. Nothing else in the codebase changes.
    """
    return S3MetricsReader(config)
