import os
import json
import tempfile
from typing import Optional, Iterable

from azure.storage.blob import BlobServiceClient
from azure.core.exceptions import ResourceNotFoundError

# If you don't want to use connection strings in Batch, set AZURE_STORAGE_ACCOUNT_URL and enable Managed Identity.
# This code supports either:
#  - AZURE_STORAGE_CONNECTION_STRING
#  - or account_url + DefaultAzureCredential (if azure-identity is installed and MSI is enabled)
try:
    from azure.identity import DefaultAzureCredential  # type: ignore
except Exception:  # pragma: no cover
    DefaultAzureCredential = None  # type: ignore


def _get_bsc(account_url: str, connection_string: str) -> BlobServiceClient:
    if connection_string:
        return BlobServiceClient.from_connection_string(connection_string)
    if not account_url:
        raise ValueError("Provide AZURE_STORAGE_CONNECTION_STRING or AZURE_STORAGE_ACCOUNT_URL")
    if DefaultAzureCredential is None:
        raise ValueError("azure-identity not available; install it or use a connection string.")
    cred = DefaultAzureCredential(exclude_interactive_browser_credential=True)
    return BlobServiceClient(account_url=account_url, credential=cred)


def list_videos(account_url: str, connection_string: str, container: str, prefix: str) -> list[str]:
    bsc = _get_bsc(account_url, connection_string)
    cc = bsc.get_container_client(container)
    names: list[str] = []
    for blob in cc.list_blobs(name_starts_with=prefix):
        if blob.name.lower().endswith(".mp4"):
            names.append(blob.name)
    return names


def download_video(account_url: str, connection_string: str, container: str, blob_name: str, *, tag: str = "") -> str:
    bsc = _get_bsc(account_url, connection_string)
    bc = bsc.get_blob_client(container=container, blob=blob_name)

    base = os.path.basename(blob_name)
    suffix = f".{tag}" if tag else ""
    fd, local_path = tempfile.mkstemp(prefix=f"video_{base}{suffix}_", suffix=".mp4")
    os.close(fd)

    with open(local_path, "wb") as f:
        stream = bc.download_blob(max_concurrency=4)
        stream.readinto(f)
    return local_path


def upload_results(
    account_url: str,
    connection_string: str,
    container: str,
    prefix: str,
    video_id: str,
    results: list[dict],
) -> str:
    bsc = _get_bsc(account_url, connection_string)
    bc = bsc.get_blob_client(container=container, blob=f"{prefix}{video_id}.json")

    payload = json.dumps(results).encode("utf-8")
    bc.upload_blob(payload, overwrite=True, content_type="application/json")
    return bc.blob_name


def _default_checkpoint_prefix(output_prefix: str) -> str:
    if not output_prefix.endswith("/"):
        output_prefix += "/"
    return f"{output_prefix}_checkpoints/"


def checkpoint_blob_name(video_id: str, output_prefix: str, checkpoint_prefix: str = "") -> str:
    cp = checkpoint_prefix or _default_checkpoint_prefix(output_prefix)
    if not cp.endswith("/"):
        cp += "/"
    return f"{cp}{video_id}.done"


def checkpoint_exists(
    account_url: str,
    connection_string: str,
    container: str,
    *,
    video_id: str,
    output_prefix: str,
    checkpoint_prefix: str = "",
) -> bool:
    bsc = _get_bsc(account_url, connection_string)
    name = checkpoint_blob_name(video_id, output_prefix, checkpoint_prefix)
    bc = bsc.get_blob_client(container=container, blob=name)
    try:
        bc.get_blob_properties()
        return True
    except ResourceNotFoundError:
        return False


def write_checkpoint(
    account_url: str,
    connection_string: str,
    container: str,
    *,
    video_id: str,
    output_prefix: str,
    checkpoint_prefix: str = "",
) -> None:
    bsc = _get_bsc(account_url, connection_string)
    name = checkpoint_blob_name(video_id, output_prefix, checkpoint_prefix)
    bc = bsc.get_blob_client(container=container, blob=name)
    bc.upload_blob(b"done", overwrite=True, content_type="text/plain")
