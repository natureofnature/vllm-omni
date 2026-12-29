# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import hashlib
import os
from pathlib import Path


def atomic_chunk_entries(root: Path, scope: str) -> list[str]:
    """List unread chunks in one live test deployment, including hashed request keys."""
    digest = hashlib.sha256(scope.encode()).hexdigest()[:24]
    directory = root / f"omni_shm_visible_{os.getuid()}_{digest}_locked_chunks"
    # Fail closed if the scope was dropped or the connector layout changed.
    assert directory.is_dir(), f"Expected live atomic SHM directory {directory}"
    return [path.relative_to(root).as_posix() for path in directory.iterdir()]


def locked_chunk_entries(root: Path, scope: str) -> list[str]:
    """List both payloads and lock files for this deployment's hashed keys."""
    digest = hashlib.sha256(scope.encode()).hexdigest()[:24]
    prefix = f"omni_shm_v1_{os.getuid()}_{digest}_"
    return [path.name for path in root.iterdir() if path.name.startswith((prefix, f"shm_{prefix}"))]
