"""X25519 identity keys, base64url helpers, and ``psk_id`` derivation."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import secrets
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import x25519

from .constants import PSK_ID_LABEL

logger = logging.getLogger(__name__)

# Sizes (bytes).
PSK_SIZE: Final[int] = 32
X25519_KEY_SIZE: Final[int] = 32

# Length of a base64url-encoded peer identifier (32-byte X25519 public key,
# no padding).
PEER_ID_SIZE: Final[int] = 43


def b64url_encode(data: bytes) -> str:
    """Return ``data`` base64url-encoded with no trailing ``=`` padding."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64url_decode(value: str) -> bytes:
    """Base64url-decode ``value``, tolerating missing ``=`` padding."""
    pad = (-len(value)) % 4
    return base64.urlsafe_b64decode(value + "=" * pad)


def psk_id_for(psk: bytes) -> str:
    """Return the base64url-encoded ``psk_id`` for ``psk``."""
    if len(psk) != PSK_SIZE:
        msg = f"PSK must be {PSK_SIZE} bytes, got {len(psk)}"
        raise ValueError(msg)
    digest = hashlib.sha256(PSK_ID_LABEL + psk).digest()
    return b64url_encode(digest)


def generate_psk() -> bytes:
    """Return a fresh 32-byte PSK from a cryptographically secure RNG."""
    return secrets.token_bytes(PSK_SIZE)


@dataclass(frozen=True, slots=True)
class Identity:
    """Sendspin static identity — a long-term X25519 keypair."""

    private_bytes: bytes = field(repr=False)
    public_bytes: bytes

    @classmethod
    def generate(cls) -> Identity:
        """Return a new randomly generated identity."""
        return cls._from_priv_obj(x25519.X25519PrivateKey.generate())

    @classmethod
    def from_private_bytes(cls, private_bytes: bytes) -> Identity:
        """Reconstruct an identity from its 32-byte raw private key."""
        if len(private_bytes) != X25519_KEY_SIZE:
            msg = f"X25519 private key must be {X25519_KEY_SIZE} bytes"
            raise ValueError(msg)
        priv = x25519.X25519PrivateKey.from_private_bytes(private_bytes)
        return cls._from_priv_obj(priv)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Identity:
        """Read an identity from the key file at ``path``.

        The file is a JSON object whose ``"private_key"`` member is the base64url-encoded
        (unpadded) 32-byte private key, as written by ``load_or_create()``. Other members
        are ignored. This does blocking file I/O.

        Raises ``FileNotFoundError`` when there is no such file, and ``ValueError`` when
        the file does not hold a valid key. The file is never modified.
        """
        path = Path(path)
        raw = path.read_bytes()
        if sys.platform != "win32" and path.stat().st_mode & 0o077:
            logger.warning("Identity file %s is accessible to other users", path)
        return cls._from_file_content(raw, path)

    @classmethod
    def load_or_create(cls, path: str | os.PathLike[str]) -> Identity:
        """Return the identity stored at ``path``, generating and storing one if it is absent.

        A new file is created with mode 0600 (best effort on Windows), and only becomes
        visible at ``path`` once its content is fully written and synced, so a concurrent
        reader or creator never sees a partial key. Missing parent directories are created.
        When several callers race to create the file, one identity wins and all of them
        return it. An existing file is never overwritten: one that does not hold a valid
        key raises ``ValueError`` instead of being replaced, since a new identity would
        change the peer id. This does blocking file I/O.
        """
        path = Path(path)
        try:
            return cls.load(path)
        except FileNotFoundError:
            pass
        identity = cls.generate()
        if _create_file_exclusive(path, identity._file_content()):  # noqa: SLF001
            return identity
        # Another caller published a key between the check and the create.
        return cls.load(path)

    @classmethod
    def _from_file_content(cls, raw: bytes, path: Path) -> Identity:
        """Parse the content of a key file, raising ``ValueError`` when it is not a key."""
        msg = f"identity file {path} does not hold a valid private key"
        try:
            encoded = json.loads(raw)["private_key"]
            identity = cls.from_private_bytes(b64url_decode(encoded))
        except (ValueError, KeyError, TypeError) as err:  # ValueError covers undecodable input
            raise ValueError(msg) from err
        # The decoder skips characters outside the alphabet; accept only canonical text.
        if identity.private_b64u != encoded.rstrip("="):
            raise ValueError(msg)
        return identity

    def _file_content(self) -> bytes:
        return json.dumps({"private_key": self.private_b64u}).encode("ascii")

    @classmethod
    def _from_priv_obj(cls, priv: x25519.X25519PrivateKey) -> Identity:
        pub = priv.public_key()
        return cls(
            private_bytes=priv.private_bytes(
                encoding=serialization.Encoding.Raw,
                format=serialization.PrivateFormat.Raw,
                encryption_algorithm=serialization.NoEncryption(),
            ),
            public_bytes=pub.public_bytes(
                encoding=serialization.Encoding.Raw,
                format=serialization.PublicFormat.Raw,
            ),
        )

    @property
    def peer_id(self) -> str:
        """The base64url public key — i.e. the Sendspin ``client_id``/``server_id``."""
        return b64url_encode(self.public_bytes)

    @property
    def private_b64u(self) -> str:
        """Return the base64url-encoded private key (for persistence)."""
        return b64url_encode(self.private_bytes)


def _create_file_exclusive(path: Path, content: bytes) -> bool:
    """Create ``path`` holding ``content``, owner-readable only, unless it already exists.

    Returns False, leaving ``path`` untouched, when it already exists. The content is
    written and synced to a private file next to ``path``, which is then published under
    ``path`` in one step that cannot replace an existing file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # mkstemp creates a new 0600 file under a random name with O_CREAT | O_EXCL.
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        try:
            _publish_new_file(tmp, path)
        except FileExistsError:
            return False
    finally:
        tmp.unlink(missing_ok=True)
    if sys.platform != "win32":
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    return True


def _publish_new_file(source: Path, target: Path) -> None:
    """Make ``source``'s content appear at ``target``; raise FileExistsError if it exists."""
    if sys.platform == "win32":
        # Renaming onto an existing file fails on Windows rather than replacing it.
        source.rename(target)
    else:
        # A hard link, unlike a rename, fails when ``target`` exists.
        os.link(source, target)
