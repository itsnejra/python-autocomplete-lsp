"""
GitHub data collection for Python ML code.

Downloads Python source files from top ML repositories via GitHub API,
filters for files that use the target ML libraries, and structures the
dataset into domain-labelled splits.
"""

from __future__ import annotations

import os
import time
import json
import hashlib
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Iterator

import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)

ML_LIBRARY_IMPORTS = {
    "numpy":      ["import numpy", "from numpy"],
    "pandas":     ["import pandas", "from pandas"],
    "sklearn":    ["import sklearn", "from sklearn", "from sklearn"],
    "torch":      ["import torch", "from torch"],
    "tensorflow": ["import tensorflow", "from tensorflow"],
    "keras":      ["import keras", "from keras"],
    "scipy":      ["import scipy", "from scipy"],
    "matplotlib": ["import matplotlib", "from matplotlib"],
}

DOMAIN_GROUPS = {
    "general":        [],                                             # no specific ML imports
    "numpy_pandas":   ["numpy", "pandas", "scipy", "matplotlib"],
    "torch_sklearn":  ["torch", "tensorflow", "keras", "sklearn"],
}


@dataclass
class CodeSample:
    repo: str
    filepath: str
    content: str
    domain: str
    sha: str = ""
    star_count: int = 0
    detected_libraries: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "repo": self.repo,
            "filepath": self.filepath,
            "content": self.content,
            "domain": self.domain,
            "sha": self.sha,
            "star_count": self.star_count,
            "detected_libraries": self.detected_libraries,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CodeSample":
        return cls(**d)


class GitHubCollector:
    """Fetches Python files from GitHub repositories using the REST API."""

    BASE_URL = "https://api.github.com"

    def __init__(self, token: str | None = None, cache_dir: str = "data/raw"):
        self.session = requests.Session()
        if token:
            self.session.headers["Authorization"] = f"token {token}"
        self.session.headers["Accept"] = "application/vnd.github.v3+json"
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def collect_repository(
        self,
        repo: str,
        max_files: int = 500,
    ) -> list[CodeSample]:
        """Return up to *max_files* Python samples from *repo* (owner/name)."""
        logger.info("Collecting from %s (max %d files)", repo, max_files)
        star_count = self._get_star_count(repo)
        samples: list[CodeSample] = []
        for filepath, content in self._iter_python_files(repo, max_files):
            libs = detect_libraries(content)
            domain = assign_domain(libs)
            samples.append(CodeSample(
                repo=repo,
                filepath=filepath,
                content=content,
                domain=domain,
                sha=hashlib.sha1(content.encode()).hexdigest()[:12],
                star_count=star_count,
                detected_libraries=libs,
            ))
        logger.info("  → %d samples collected", len(samples))
        return samples

    def collect_all(
        self,
        repos: list[str],
        max_files_per_repo: int = 500,
    ) -> list[CodeSample]:
        all_samples: list[CodeSample] = []
        for repo in repos:
            try:
                samples = self.collect_repository(repo, max_files_per_repo)
                all_samples.extend(samples)
            except Exception as exc:
                logger.warning("Failed to collect %s: %s", repo, exc)
        logger.info("Total samples: %d", len(all_samples))
        return all_samples

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_star_count(self, repo: str) -> int:
        try:
            resp = self._get(f"/repos/{repo}")
            return resp.get("stargazers_count", 0)
        except Exception:
            return 0

    def _iter_python_files(self, repo: str, max_files: int) -> Iterator[tuple[str, str]]:
        """Yield (filepath, content) for Python files in the default branch."""
        tree_url = f"/repos/{repo}/git/trees/HEAD?recursive=1"
        data = self._get(tree_url)
        py_blobs = [
            item for item in data.get("tree", [])
            if item.get("type") == "blob" and item.get("path", "").endswith(".py")
        ][:max_files]

        for blob in tqdm(py_blobs, desc=f"  {repo}", leave=False):
            try:
                content = self._fetch_file(repo, blob["path"])
                if content and len(content.splitlines()) >= 20:
                    yield blob["path"], content
                time.sleep(0.05)          # stay within rate limits
            except Exception as exc:
                logger.debug("Skip %s/%s: %s", repo, blob["path"], exc)

    def _fetch_file(self, repo: str, path: str) -> str | None:
        cache_key = hashlib.md5(f"{repo}/{path}".encode()).hexdigest()
        cache_path = self.cache_dir / f"{cache_key}.py"
        if cache_path.exists():
            return cache_path.read_text(encoding="utf-8", errors="ignore")

        url = f"https://raw.githubusercontent.com/{repo}/HEAD/{path}"
        resp = requests.get(url, timeout=10)
        if resp.status_code != 200:
            return None
        content = resp.text
        cache_path.write_text(content, encoding="utf-8")
        return content

    def _get(self, endpoint: str) -> dict:
        url = self.BASE_URL + endpoint
        resp = self.session.get(url, timeout=15)
        resp.raise_for_status()
        return resp.json()


# ---------------------------------------------------------------------------
# Domain detection helpers
# ---------------------------------------------------------------------------

def detect_libraries(code: str) -> list[str]:
    """Return list of ML library names found in *code* via import statements."""
    detected = []
    for lib, patterns in ML_LIBRARY_IMPORTS.items():
        if any(p in code for p in patterns):
            detected.append(lib)
    return detected


def assign_domain(libraries: list[str]) -> str:
    """Map detected libraries to one of the three training domains."""
    lib_set = set(libraries)
    torch_sklearn_libs = set(DOMAIN_GROUPS["torch_sklearn"])
    numpy_pandas_libs  = set(DOMAIN_GROUPS["numpy_pandas"])

    if lib_set & torch_sklearn_libs:
        return "torch_sklearn"
    if lib_set & numpy_pandas_libs:
        return "numpy_pandas"
    return "general"


# ---------------------------------------------------------------------------
# Dataset builder (persistence layer)
# ---------------------------------------------------------------------------

class DatasetBuilder:
    """Saves and loads collected samples; builds train/val/test splits."""

    def __init__(self, output_dir: str = "data/processed"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save(self, samples: list[CodeSample], name: str = "dataset") -> Path:
        path = self.output_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for s in samples:
                fh.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")
        logger.info("Saved %d samples → %s", len(samples), path)
        return path

    def load(self, name: str = "dataset") -> list[CodeSample]:
        path = self.output_dir / f"{name}.jsonl"
        samples = []
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                samples.append(CodeSample.from_dict(json.loads(line)))
        return samples

    def split(
        self,
        samples: list[CodeSample],
        train: float = 0.8,
        val: float = 0.1,
        seed: int = 42,
    ) -> tuple[list[CodeSample], list[CodeSample], list[CodeSample]]:
        import random
        rng = random.Random(seed)
        shuffled = samples[:]
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(n * train)
        n_val   = int(n * val)
        return (
            shuffled[:n_train],
            shuffled[n_train : n_train + n_val],
            shuffled[n_train + n_val :],
        )
