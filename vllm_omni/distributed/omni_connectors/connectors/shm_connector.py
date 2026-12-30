# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import errno
import fcntl
import glob
import hashlib
import os
import select
import stat
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext, suppress
from multiprocessing import shared_memory as shm_pkg
from typing import Any

from vllm_omni.entrypoints.stage_utils import shm_read_bytes, shm_write_bytes

from ..utils.logging import get_connector_logger
from ..utils.serialization import OmniSerde
from .base import OmniConnectorBase, PermanentTransferError

logger = get_connector_logger(__name__)


def _wakeup_enabled() -> bool:
    return os.environ.get("VLLM_OMNI_SHM_WAKEUP", "1") == "1"


def _close_fd(fd: int) -> None:
    # Never retry close(2) on Linux. The descriptor number may already be reused.
    try:
        os.close(fd)
    except OSError as exc:
        logger.warning("Failed to close SHM descriptor: %s", exc)


def _write_all(fd: int, payload: memoryview) -> None:
    offset = 0
    while offset < len(payload):
        n = os.write(fd, payload[offset:])
        if not n:
            raise OSError("Short write to shared memory")
        offset += n


def _claim_bytes(path: str, *, atomic: bool = False) -> bytes:
    """The one reader that unlinks the path owns the bytes, even on failure."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if atomic:
            # Claim and inode-checked cleanup must agree on the old inode.
            # After taking its lock a detached reader cannot unlink a new key.
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not os.fstat(fd).st_nlink:
                raise FileNotFoundError(path)
        os.unlink(path)
        try:
            with os.fdopen(fd, "rb", closefd=False) as src:
                return src.read()
        except Exception as exc:
            raise PermanentTransferError(f"Failed to read claimed SHM payload {path}: {exc}") from exc
    finally:
        _close_fd(fd)


class SharedMemoryConnector(OmniConnectorBase):
    """Key-addressed local shared-memory connector.

    SHM is a local-only transport: it reads/writes POSIX shared memory
    segments identified purely by *key*.  It does **not** understand
    remote-transport metadata such as ``source_host`` / ``source_port``
    (that is the RDMA connector's job).  When such metadata is passed in,
    the connector silently falls back to key-based lookup.

    Arrival wakeups: each receiving connector owns a unique named FIFO. A
    ``put`` broadcasts one byte to every FIFO for the destination stage, so the receive loop blocks in
    ``wait_for_change`` until data arrives instead of re-polling on a fixed
    interval. Wakeups are hints: a stage that cannot reach the FIFO (another
    deployment layout, or ``VLLM_OMNI_SHM_WAKEUP=0``) keeps the timed poll.
    """

    shm_directory = "/dev/shm"

    def _shm_name(self, key: str) -> str:
        """Map a logical key to an OS segment name."""
        if self._atomic_dir:
            return os.path.basename(self._atomic_dir) + "/" + hashlib.sha256(key.encode()).hexdigest()
        if self._segment_prefix:
            return self._segment_prefix + hashlib.sha256(key.encode()).hexdigest()
        # Legacy names are single POSIX components. Never interpret a key as
        # a relative path or as another deployment's segment or lock.
        if (
            not key
            or key in (".", "..")
            or "/" in key
            or "\0" in key
            or key.startswith("omni_shm_")
            or (key.startswith("shm_") and key.endswith("_lockfile.lock"))
        ):
            raise PermanentTransferError(f"Invalid unscoped SHM key: {key!r}")
        return key

    def _shm_exists(self, key: str) -> bool:
        """Return True while a published payload remains unread.

        Override when segments are not files under ``shm_directory``.
        """
        return os.path.exists(f"{self.shm_directory}/{self._shm_name(key)}")

    def _wakeup_directory(self) -> str:
        # Stage engine processes of one deployment share their launching parent.
        return f"{self.shm_directory}/omni_shm_wake_{os.getuid()}_{os.getppid()}"

    def _lock_file(self, name: str) -> str:
        return f"{self.shm_directory}/shm_{name}_lockfile.lock"

    def _write_bytes(self, payload: bytes | bytearray | memoryview, name: str) -> dict[str, Any]:
        """Legacy platform hook called under the segment lock."""
        return shm_write_bytes(payload, name=name)

    def _read_bytes(self, metadata: dict[str, Any]) -> bytes:
        """Read logical payload bytes and unlink under the segment lock."""
        if type(self) is not SharedMemoryConnector:
            return shm_read_bytes(metadata)
        return _claim_bytes(f"{self.shm_directory}/{metadata['name']}")

    def _unlink_segment(self, name: str) -> None:
        """Unlink a segment by its OS name; raise FileNotFoundError if absent."""
        if type(self) is SharedMemoryConnector:
            os.unlink(f"{self.shm_directory}/{name}")
            return
        seg = shm_pkg.SharedMemory(name=name)
        seg.close()
        seg.unlink()

    def get_with_deadline(self, from_stage, to_stage, get_key, metadata=None, *, deadline):
        if time.monotonic() >= deadline:
            return None
        if self._batch_claim is not None:
            return self.get(from_stage, to_stage, get_key, metadata, deadline=deadline)
        return self.get(from_stage, to_stage, get_key, metadata)

    def __init__(self, config: dict[str, Any]):
        self._publication_lock = threading.RLock()
        self._closed = False
        self.config = config
        self._batch_claim: Callable[[str, float | None], bytes | None] | None = None
        self.stage_id = config.get("stage_id", -1)
        # load_omni_transfer_config puts the scope in the edge's extra, which
        # the factory passes as this config.
        scope = config.get("wakeup_scope")
        self._wake_directory = (
            f"{self.shm_directory}/omni_shm_wake_{os.getuid()}_{hashlib.sha256(str(scope).encode()).hexdigest()[:24]}"
            if scope is not None
            else self._wakeup_directory()
        )
        self._segment_prefix = ""
        self._wire_mode = b""
        if scope is not None and type(self) is SharedMemoryConnector:
            self._wire_mode = b"atomic-v1" if config.get("atomic_chunk_shm") else b"locked-v2"
            digest = hashlib.sha256(str(scope).encode()).hexdigest()[:24]
            self._segment_prefix = f"omni_shm_v1_{os.getuid()}_{digest}_"
        self._pending_keys: OrderedDict[str, int | None] = OrderedDict()
        self._pending_keys_lock = threading.Lock()
        self._uncertain_keys: set[str] = set()
        self._serde = OmniSerde()
        self._encode_buffer = threading.local()
        self._metrics = {
            "puts": 0,
            "gets": 0,
            "bytes_transferred": 0,
        }
        # Receiver side: FIFO read end (plus a write end of our own, so the
        # FIFO never reports EOF when no sender has it open) and a counter of
        # drained wakeups. Each receiver owns its path, including across restarts.
        self._wake_lock = threading.Lock()
        self._wake_read_fd: int | None = None
        self._wake_hold_fd: int | None = None
        self._wake_path: str | None = None
        self._wake_generation = 0
        self._wake_closed = False
        self._endpoint_id = uuid.uuid4().hex
        self._visibility_fd: int | None = None
        self._visibility_path: str | None = None
        self._visibility_error: str | None = None
        self._atomic_dir: str | None = None
        self._scope_dir: str | None = None
        self._scope_fd: int | None = None
        if config.get("atomic_chunk_shm") and type(self) is SharedMemoryConnector:
            self._atomic_dir = self._visibility_directory() + "_locked_chunks"
            self._scope_dir = self._atomic_dir
            logger.info("Atomic SHM chunks enabled for stage %s", self.stage_id)
        elif self._segment_prefix:
            self._scope_dir = self._visibility_directory() + "_posix_v1"
        if self._scope_dir:
            # A restart can reuse the exact scope of a killed deployment.
            self._retire_chunk_scope(self._scope_dir)
            self._scope_fd = self._join_chunk_scope(self._scope_dir)
            pattern = f"{self.shm_directory}/omni_shm_visible_{os.getuid()}_" + "[0-9a-f]" * 24
            for suffix in ("_locked_chunks", "_posix_v1"):
                for path in glob.iglob(pattern + suffix):
                    if path != self._scope_dir:
                        self._retire_chunk_scope(path)
            self._sweep_endpoints(pattern)
        self._publish_visibility()

    @staticmethod
    def _join_chunk_scope(path: str) -> int:
        while True:
            os.makedirs(path, mode=0o700, exist_ok=True)
            try:
                fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            except FileNotFoundError:
                continue
            try:
                fcntl.flock(fd, fcntl.LOCK_SH)
                info = os.fstat(fd)
                if info.st_uid != os.getuid() or info.st_mode & 0o077:
                    raise PermissionError(f"Unsafe SHM scope {path}")
                if info.st_nlink:
                    return fd
            except OSError:
                os.close(fd)
                raise
            os.close(fd)

    @staticmethod
    def _retire_posix_segments(path: str) -> None:
        """Remove only exact segment and lock names under the exclusive scope lock."""
        root, guard = os.path.split(path)
        digest = guard.removeprefix(f"omni_shm_visible_{os.getuid()}_").removesuffix("_posix_v1")
        if len(digest) != 24 or not all(c in "0123456789abcdef" for c in digest):
            return
        prefix = f"omni_shm_v1_{os.getuid()}_{digest}_"
        with os.scandir(root) as entries:
            for entry in entries:
                name = entry.name
                if name.startswith("shm_") and name.endswith("_lockfile.lock"):
                    name = name.removeprefix("shm_").removesuffix("_lockfile.lock")
                if not name.startswith(prefix):
                    continue
                key = name[len(prefix) :]
                if len(key) != 64 or not all(c in "0123456789abcdef" for c in key):
                    continue
                info = entry.stat(follow_symlinks=False)
                if info.st_uid == os.getuid() and stat.S_ISREG(info.st_mode):
                    os.unlink(entry.path)

    @staticmethod
    def _retire_chunk_scope(path: str) -> None:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                info = os.fstat(fd)
                if not info.st_nlink or info.st_uid != os.getuid() or info.st_mode & 0o077:
                    return
                if path.endswith("_posix_v1"):
                    SharedMemoryConnector._retire_posix_segments(path)
                else:
                    for key in os.listdir(fd):
                        if len(key) == 64 and all(c in "0123456789abcdef" for c in key):
                            os.unlink(key, dir_fd=fd)
                os.rmdir(path)
            finally:
                os.close(fd)
        except (FileNotFoundError, BlockingIOError):
            return
        except OSError as exc:
            logger.warning("Cannot retire SHM chunk scope %s: %s", path, exc)

    def _visibility_directory(self) -> str:
        # Key by deployment, as the wakeup directory does: an unrelated
        # deployment under the same UID may reuse these stage ids in this
        # namespace, and its markers must not count as our peer.
        scope = self.config.get("wakeup_scope")
        key = str(scope) if scope is not None else f"ppid_{os.getppid()}"
        digest = hashlib.sha256(key.encode()).hexdigest()[:24]
        return f"{self.shm_directory}/omni_shm_visible_{os.getuid()}_{digest}"

    def _publish_visibility(self) -> None:
        """Leave a file in this process's IPC namespace so peers can see us.

        A connector in another container has its own ``/dev/shm``. Its ``put``
        still succeeds locally, and the receiver polls an empty namespace with
        no error. Publishing here lets the sender refuse that transfer.
        """
        try:
            stage = int(self.stage_id)
        except (TypeError, ValueError):
            return
        if stage < 0:
            return
        try:
            directory = self._visibility_directory()
            # One file per connector. Two connectors for this stage in this
            # process must not share a name: closing one would hide the other.
            path = f"{directory}/{stage}_{os.getpid()}_{self._endpoint_id}"
            if self._wire_mode:
                # Lock the anonymous marker before making it discoverable.
                fd = os.open(self.shm_directory, os.O_TMPFILE | os.O_RDWR, 0o600)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                    _write_all(fd, memoryview(self._wire_mode))
                    # A retiring peer can remove the empty directory
                    # between mkdir and link. Retry only this race.
                    for attempt in range(8):
                        os.makedirs(directory, mode=0o700, exist_ok=True)
                        try:
                            os.link(f"/proc/self/fd/{fd}", path, src_dir_fd=fd, follow_symlinks=True)
                            break
                        except FileNotFoundError:
                            if attempt == 7:
                                raise
                except BaseException:
                    _close_fd(fd)
                    raise
                self._visibility_fd = fd
            else:
                os.makedirs(directory, mode=0o700, exist_ok=True)
                with open(path, "xb"):
                    pass
        except OSError as exc:
            self._visibility_error = str(exc)
            logger.error("SharedMemoryConnector could not publish visibility for stage %s: %s", stage, exc)
            return
        self._visibility_path = path

    def _live_marker(self, directory: str, name: str, wake_directory: str) -> bool:
        """Reap an unlocked endpoint without relying on PID reuse or liveness."""
        parts = name.split("_")
        if len(parts) != 3 or not parts[0].isdigit() or not parts[1].isdigit():
            return False
        stage, _, endpoint = parts
        if len(endpoint) != 32 or not all(c in "0123456789abcdef" for c in endpoint):
            return False
        path = f"{directory}/{name}"
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                info = os.fstat(fd)
                if info.st_uid != os.getuid() or not stat.S_ISREG(info.st_mode):
                    return False
                mode = os.read(fd, 16)
                if mode not in (b"locked-v2", b"atomic-v1"):
                    return False
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return mode == self._wire_mode
                if os.fstat(fd).st_nlink:
                    fifo = f"{wake_directory}/{stage}_{endpoint}"
                    try:
                        entry = os.lstat(fifo)
                        if stat.S_ISFIFO(entry.st_mode) and entry.st_uid == os.getuid():
                            os.unlink(fifo)
                    except FileNotFoundError:
                        pass
                    os.unlink(path)
            finally:
                _close_fd(fd)
        except FileNotFoundError:
            pass
        return False

    def _sweep_endpoints(self, pattern: str) -> None:
        for directory in glob.iglob(pattern):
            try:
                info = os.lstat(directory)
                if info.st_uid != os.getuid() or not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o077:
                    continue
                wake = f"{self.shm_directory}/omni_shm_wake_{os.getuid()}_{directory[-24:]}"
                for name in os.listdir(directory):
                    self._live_marker(directory, name, wake)
            except OSError as exc:
                logger.debug("Cannot sweep SHM endpoint %s: %s", directory, exc)

    def _peer_visible(self, to_stage: str) -> bool:
        """True when this connector is not a staged sender, or the peer's file is here."""
        try:
            stage = int(to_stage)
            own = int(self.stage_id)
        except (TypeError, ValueError):
            return True
        if own < 0:
            return True
        try:
            names = os.listdir(self._visibility_directory())
        except FileNotFoundError:
            return False
        prefix = f"{stage}_"
        for name in names:
            if not name.startswith(prefix):
                continue
            if not self._wire_mode or self._live_marker(self._visibility_directory(), name, self._wake_directory):
                return True
        return False

    def _drop_visibility(self) -> None:
        path = self._visibility_path
        self._visibility_path = None
        if path is None:
            return
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        finally:
            if self._visibility_fd is not None:
                _close_fd(self._visibility_fd)
                self._visibility_fd = None
                # rmdir cannot remove a directory containing a live peer.
                for directory in (self._visibility_directory(), self._wake_directory):
                    with suppress(OSError):
                        os.rmdir(directory)

    def _thread_encode_buffer(self) -> bytearray:
        """Return this thread's reusable encode buffer."""
        buffer = getattr(self._encode_buffer, "value", None)
        if buffer is None:
            buffer = bytearray()
            self._encode_buffer.value = buffer
        return buffer

    def _open_wakeup_receiver(self) -> bool:
        if self._wake_closed:
            return False
        if self._wake_read_fd is not None:
            return True
        if not _wakeup_enabled():
            return False
        try:
            if int(self.stage_id) < 0:
                return False
            path = f"{self._wake_directory}/{int(self.stage_id)}_{self._endpoint_id}"
        except (TypeError, ValueError):
            return False
        read_fd = hold_fd = None
        created = False
        try:
            os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
            os.mkfifo(path, 0o600)
            created = True
            read_fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            hold_fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as e:
            for fd in (read_fd, hold_fd):
                if fd is not None:
                    os.close(fd)
            if created:
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
            logger.debug("SHM wakeup FIFO unavailable at %s: %s", path, e)
            return False
        self._wake_read_fd, self._wake_hold_fd, self._wake_path = read_fd, hold_fd, path
        return True

    def get_wakeup_generation(self) -> int | None:
        """Snapshot before polling; a later arrival changes it (see ``wait_for_change``).

        ``None`` when this stage has no wakeup FIFO: the caller keeps its timed poll.
        """
        with self._wake_lock:
            return self._wake_generation if self._open_wakeup_receiver() else None

    def wait_for_change(self, generation: int, *, timeout: float) -> bool:
        """Block until a ``put`` to this stage since ``generation``, or ``timeout``."""
        with self._wake_lock:
            read_fd = self._wake_read_fd
            if self._wake_closed or read_fd is None:
                return False
        if self._wake_generation == generation:
            try:
                readable, _, _ = select.select([read_fd], [], [], timeout)
            except (OSError, ValueError):
                return False
            if not readable:
                return False
            with self._wake_lock:
                if self._wake_closed or self._wake_read_fd != read_fd:
                    return False
                try:
                    while os.read(read_fd, 4096):
                        pass
                except BlockingIOError:
                    pass
                except OSError:
                    return False
                self._wake_generation += 1
        return self._wake_generation != generation

    def _wake_receiver(self, to_stage: Any) -> None:
        if not _wakeup_enabled():
            return
        try:
            pattern = f"{self._wake_directory}/{int(to_stage)}_*"
        except (TypeError, ValueError):
            return  # non-numeric stage names use the ordinary polling path
        with self._wake_lock:
            if self._wake_closed:
                return
            # Discover every replica, including newly restarted receivers. Do
            # not cache writers across receiver lifetimes or unlink peers' paths.
            for path in glob.iglob(pattern):
                fd = None
                try:
                    fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
                    if stat.S_ISFIFO(os.fstat(fd).st_mode):
                        os.write(fd, b"\0")
                except OSError:
                    # Missing reader/file or full pipe: timed polling remains
                    # the correctness fallback. A full FIFO already has hints.
                    pass
                finally:
                    if fd is not None:
                        os.close(fd)

    def _close_wakeups(self) -> None:
        with self._wake_lock:
            self._wake_closed = True
            for fd in (self._wake_read_fd, self._wake_hold_fd):
                if fd is not None:
                    os.close(fd)
            self._wake_read_fd = self._wake_hold_fd = None
            if self._wake_path is not None:
                try:
                    os.unlink(self._wake_path)
                except FileNotFoundError:
                    pass
                self._wake_path = None
                try:
                    os.rmdir(self._wake_directory)
                except OSError:
                    # Other receivers may still own FIFOs in this deployment.
                    pass

    @contextmanager
    def _segment_lock(self, path: str, *, writer: bool) -> Iterator[None]:
        flags = os.O_RDWR | os.O_NOFOLLOW
        fd = os.open(path, flags | os.O_CREAT if writer else flags, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX if writer else fcntl.LOCK_EX | fcntl.LOCK_NB)
            # A previous holder can retire this lock while we wait. Never
            # access a replacement segment through the retired lock.
            if not os.fstat(fd).st_nlink:
                raise FileNotFoundError(path)
            yield
        finally:
            _close_fd(fd)

    def _publish_atomic(self, name: str, payload: memoryview, commit: Callable[[int], None]) -> None:
        path = f"{self.shm_directory}/{name}"
        fd = os.open(self.shm_directory, os.O_TMPFILE | os.O_WRONLY, 0o600)
        try:
            _write_all(fd, payload)
            inode = os.fstat(fd).st_ino
            try:
                os.link(f"/proc/self/fd/{fd}", path, src_dir_fd=fd, follow_symlinks=True)
            except Exception as exc:
                if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EEXIST, errno.EDQUOT):
                    raise
                # Absence of the name cannot establish non-publication: the
                # peer might already have claimed it.
                raise PermanentTransferError(f"Uncertain SHM publication {name}: {exc}") from exc
            commit(inode)
        finally:
            _close_fd(fd)

    def put(
        self,
        from_stage: str,
        to_stage: str,
        put_key: str,
        data: Any,
    ) -> tuple[bool, int, dict[str, Any] | None]:
        return self.put_with_commit(
            from_stage=from_stage, to_stage=to_stage, put_key=put_key, data=data, on_commit=None
        )

    def _track_publication(self, key: str, name: str, inode: int | None) -> None:
        # An atomic reader can claim even before our link returns. Only
        # adopt the writer's inode. Locked writes still hold the lock here.
        with self._pending_keys_lock:
            if type(self) is not SharedMemoryConnector:
                self._pending_keys[key] = None
                return
            if inode is not None and key not in self._pending_keys:
                self._pending_keys[key] = inode
                return
            try:
                live = os.stat(f"{self.shm_directory}/{name}", follow_symlinks=False).st_ino
            except FileNotFoundError:
                return
            if inode is None or live == inode:
                self._pending_keys[key] = live

    def put_with_commit(
        self,
        *,
        from_stage: str,
        to_stage: str,
        put_key: str,
        data: Any,
        on_commit: Callable[[], None] | None,
        record_delivery: Callable[[], None] | None = None,
    ) -> tuple[bool, int, dict[str, Any] | None]:
        """Record the deadline decision at link. Notify cleanup-capable callers after unlock."""
        with self.publication_lease():
            return self._put(to_stage, put_key, data, on_commit, record_delivery=record_delivery)

    @contextmanager
    def publication_lease(self) -> Iterator[None]:
        with self._publication_lock:
            if self._closed:
                raise PermanentTransferError("Cannot publish on a closed SHM connector")
            yield

    def _put(
        self,
        to_stage: str,
        put_key: str,
        data: Any,
        on_commit: Callable[[], None] | None,
        *,
        in_batch: bool = False,
        record_delivery: Callable[[], None] | None = None,
    ) -> tuple[bool, int, dict[str, Any] | None]:
        committed = False

        def published(inode: int | None) -> None:
            nonlocal committed
            committed = True
            try:
                try:
                    if record_delivery is not None:
                        record_delivery()
                finally:
                    self._track_publication(put_key, name, inode)
            finally:
                if self._atomic_dir and on_commit is not None:
                    on_commit()

        name = self._shm_name(put_key)
        with self._pending_keys_lock:
            if put_key in self._uncertain_keys:
                raise PermanentTransferError(f"Uncertain SHM key {put_key!r} cannot be reused")
        try:
            if not in_batch:
                if not self._peer_visible(to_stage):
                    logger.error("Cannot see a compatible SHM receiver for stage %s, key %s", to_stage, put_key)
                    return False, 0, None
                self.reap_consumed(max_keys=4)
            buffer = self._thread_encode_buffer()
            size = self._serde.serialize_into(data, buffer)
            with memoryview(buffer)[:size] as payload:
                lock_file = None if self._atomic_dir else self._lock_file(name)
                try:
                    with self._segment_lock(lock_file, writer=True) if lock_file else nullcontext():
                        try:
                            if type(self) is SharedMemoryConnector:
                                # Both formats link a fully written temporary file.
                                # Keep the POSIX key lock until tracking completes.
                                meta = {"name": name, "size": size}
                                self._publish_atomic(name, payload, published)
                            else:
                                meta = self._write_bytes(payload, name)
                                published(None)
                        except Exception:
                            if lock_file and not committed and not self._shm_exists(put_key):
                                self._remove_lock(lock_file)
                            raise
                finally:
                    if lock_file and committed and on_commit is not None:
                        on_commit()
        except Exception as exc:
            if not committed:
                if isinstance(exc, PermanentTransferError):
                    with self._pending_keys_lock:
                        self._uncertain_keys.add(put_key)
                    raise
                logger.error("SharedMemoryConnector put failed for req %s: %s", put_key, exc)
                return False, 0, None
            logger.warning("Error after SHM publication for %s: %s", put_key, exc)

        self._metrics["puts"] += 1
        self._metrics["bytes_transferred"] += size
        if not in_batch:
            self._notify_committed(to_stage)
        return True, size, {"shm": meta, "size": size}

    def _notify_committed(self, to_stage: str) -> None:
        try:
            self._wake_receiver(to_stage)
        except Exception as exc:
            logger.warning("Failed to wake SHM reader at stage %s after commit: %s", to_stage, exc)

    @staticmethod
    def _remove_lock(lock_file: str) -> None:
        try:
            os.unlink(lock_file)
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("Cannot remove SHM lock %s: %s", lock_file, exc)

    def _get_data_with_lock(self, lock_file: str, shm_handle: dict[str, Any]) -> bytes:
        with self._segment_lock(lock_file, writer=False):
            try:
                raw = self._read_bytes(shm_handle)
            except PermanentTransferError:
                self._remove_lock(lock_file)
                raise
            self._remove_lock(lock_file)
            return raw

    def get(
        self,
        from_stage: str,
        to_stage: str,
        get_key: str,
        metadata=None,
        *,
        deadline: float | None = None,
    ) -> tuple[Any, int] | None:
        name = self._shm_name(get_key)
        if isinstance(metadata, dict) and get_key in metadata:
            metadata = metadata[get_key]
        handle = metadata["shm"] if isinstance(metadata, dict) and "shm" in metadata else {"name": name}
        if not isinstance(handle, dict) or handle.get("name") != name:
            raise PermanentTransferError(f"SHM handle does not match key {get_key!r} in this deployment")

        try:
            if self._batch_claim is not None:
                claimed = self._batch_claim(name, deadline)
                if claimed is None:
                    return None
                raw = claimed
            elif self._atomic_dir:
                raw = _claim_bytes(f"{self.shm_directory}/{name}", atomic=True)
            else:
                raw = self._get_data_with_lock(self._lock_file(name), handle)
        except (BlockingIOError, FileNotFoundError):
            return None
        except OSError as exc:
            logger.warning("Failed to open SHM key %s before claim: %s", get_key, exc)
            return None
        except PermanentTransferError:
            self._forget_claim(get_key)
            raise

        self._forget_claim(get_key)
        try:
            obj = self._serde.deserialize(raw)
        except Exception as exc:
            raise PermanentTransferError(f"Failed to decode claimed SHM key {get_key}: {exc}") from exc
        self._metrics["gets"] += 1
        return obj, len(raw)

    def _forget_claim(self, key: str) -> None:
        with self._pending_keys_lock:
            if key in self._pending_keys and not self._shm_exists(key):
                self._pending_keys.pop(key, None)

    def cleanup(self, request_id: str) -> bool:
        """Unlink the exact key passed to ``put()``, never a request-id prefix.

        Returns True when an unconsumed segment was actually unlinked.
        """
        with self._pending_keys_lock:
            return self._cleanup_locked(request_id, self._pending_keys.get(request_id))

    def _cleanup_locked(self, key: str, generation: int | None) -> bool:
        name = self._shm_name(key)
        if key not in self._pending_keys or self._pending_keys[key] != generation:
            return False
        path = f"{self.shm_directory}/{name}"
        # Atomic readers take this same inode lock before unlinking. In
        # locked mode the per-key lock covers both check and removal.
        lock_file = path if self._atomic_dir else self._lock_file(name)
        try:
            with self._segment_lock(lock_file, writer=False):
                removed = generation is None or os.stat(path, follow_symlinks=False).st_ino == generation
                if removed:
                    self._unlink_segment(name)
                    if not self._atomic_dir:
                        self._remove_lock(lock_file)
        except FileNotFoundError:
            removed = False
        except OSError as exc:
            logger.debug("cleanup: failed to unlink SHM segment %s: %s", key, exc)
            return False
        self._pending_keys.pop(key, None)
        return removed

    def cleanup_prefix(self, key_prefix: str) -> int:
        """Unlink every tracked key of the form ``{key_prefix}{chunk_id}``.

        Only keys still in ``_pending_keys`` are considered, and the suffix
        must be a bare integer chunk id, so another request whose id merely
        shares the prefix is never matched. Returns the unlinked count.
        """
        with self._pending_keys_lock:
            keys = [
                (k, gen)
                for k, gen in self._pending_keys.items()
                if k.startswith(key_prefix) and k[len(key_prefix) :].isdigit()
            ]
        removed = 0
        for key, generation in keys:
            with self._pending_keys_lock:
                removed += self._cleanup_locked(key, generation)
        return removed

    def _fence_publications(self, *, scoped_only: bool = False) -> bool:
        with self._publication_lock:
            if self._closed or (scoped_only and (not self._wire_mode or self._scope_fd is None)):
                return False
            self._closed = True
            return True

    def _release_chunk_scope(self) -> None:
        if self._scope_fd is not None and self._scope_dir:
            _close_fd(self._scope_fd)
            self._scope_fd = None
            self._retire_chunk_scope(self._scope_dir)

    def _detach_kv_sender(self) -> None:
        """After fencing, leave unread keys to peers holding this layout's shared scope lock.

        Retire the scope now if already exclusive. A later joiner, even one
        arriving during the rest of runner shutdown, has no retention guarantee.
        """
        try:
            self._close_wakeups()
        finally:
            try:
                self._drop_visibility()
            finally:
                self._release_chunk_scope()

    def close(self) -> None:
        """Fence new publications before surrendering the scope lease."""
        if not self._fence_publications():
            return
        with self._pending_keys_lock:
            keys = list(self._pending_keys.items())
        for key, generation in keys:
            with self._pending_keys_lock:
                self._cleanup_locked(key, generation)
        self._close_wakeups()
        self._drop_visibility()
        self._release_chunk_scope()

    def reap_consumed(self, *, max_keys: int = 64) -> None:
        """Bounded round-robin sweep; receivers unlink SHM in another process."""
        with self._pending_keys_lock:
            for _ in range(min(max_keys, len(self._pending_keys))):
                key, generation = self._pending_keys.popitem(last=False)
                if self._shm_exists(key):
                    self._pending_keys[key] = generation

    def health(self) -> dict[str, Any]:
        if self._visibility_error is not None:
            return {"status": "unhealthy", "error": self._visibility_error, **self._metrics}
        return {"status": "healthy", **self._metrics}
