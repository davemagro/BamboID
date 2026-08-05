"""GitHub-backed gallery sync.

Export: serialize all registered species embeddings → push gallery.json to a
        GitHub repo via the Contents API.
Import: fetch gallery.json from any public repo → merge embeddings into the
        local DB (metadata only written for species not already registered).
"""

import base64
import json
from datetime import datetime, timezone

import numpy as np
import requests


class GithubGallery:
    _API = "https://api.github.com"
    _RAW = "https://raw.githubusercontent.com"

    def __init__(self, token: str, repo_url: str):
        self._token = token.strip()
        self._owner, self._repo = self._parse_repo(repo_url)

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export(self, db) -> str:
        """Push gallery.json to GitHub. Returns the repo URL on success."""
        species_list = db.get_all_species()
        if not species_list:
            raise ValueError("No species registered — nothing to export.")

        entries = []
        for sp in species_list:
            proto = db.get_prototype(sp["id"])
            if proto is None:
                continue
            entries.append({
                "scientific_name": sp["scientific_name"],
                "common_name":     sp.get("common_name", ""),
                "origin":          sp.get("origin", ""),
                "description":     sp.get("description", ""),
                "uses":            sp.get("uses", ""),
                "propagation":     sp.get("propagation", ""),
                "embeddings":      proto.tolist(),
            })

        if not entries:
            raise ValueError("No species with embeddings — nothing to export.")

        gallery = {
            "version":     1,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "species":     entries,
        }
        content_bytes = json.dumps(gallery, indent=2).encode()
        content_b64   = base64.b64encode(content_bytes).decode()

        sha     = self._get_file_sha("gallery.json")
        payload = {
            "message": f"Update gallery ({len(entries)} species)",
            "content": content_b64,
        }
        if sha:
            payload["sha"] = sha

        url  = f"{self._API}/repos/{self._owner}/{self._repo}/contents/gallery.json"
        resp = requests.put(url, json=payload, headers=self._headers(), timeout=30)
        if resp.status_code == 401:
            raise PermissionError("Invalid GitHub token — check your token and try again.")
        if resp.status_code == 404:
            raise FileNotFoundError(
                f"Repo not found: github.com/{self._owner}/{self._repo}\n"
                "Make sure the repo exists and your token has 'Contents: write' access."
            )
        resp.raise_for_status()

        # Push README.md alongside gallery.json
        readme_content   = self._build_readme(self._owner, self._repo, entries, gallery["exported_at"])
        readme_b64        = base64.b64encode(readme_content.encode()).decode()
        readme_sha        = self._get_file_sha("README.md")
        readme_payload    = {
            "message": f"Update gallery README ({len(entries)} species)",
            "content": readme_b64,
        }
        if readme_sha:
            readme_payload["sha"] = readme_sha
        readme_url = f"{self._API}/repos/{self._owner}/{self._repo}/contents/README.md"
        requests.put(readme_url, json=readme_payload, headers=self._headers(), timeout=30).raise_for_status()

        return f"https://github.com/{self._owner}/{self._repo}"

    def _get_file_sha(self, filename: str) -> "str | None":
        url  = f"{self._API}/repos/{self._owner}/{self._repo}/contents/{filename}"
        resp = requests.get(url, headers=self._headers(), timeout=15)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json().get("sha")

    @staticmethod
    def _build_readme(owner: str, repo: str, entries: list, exported_at: str) -> str:
        n = len(entries)
        date_str = exported_at[:10]  # YYYY-MM-DD

        lines = [
            f"# BamboID Gallery — {owner}/{repo}",
            "",
            f"**{n} species** · Exported {date_str}",
            "",
            f"To import into BamboID: open the drawer → **Sync Gallery** → paste `github.com/{owner}/{repo}`",
            "",
            "---",
            "",
            "## Species",
            "",
            "| # | Scientific Name | Common Name | Support Embeddings |",
            "|---|----------------|-------------|-------------------|",
        ]
        for i, entry in enumerate(entries, 1):
            n_support = len(entry["embeddings"])
            lines.append(
                f"| {i} | {entry['scientific_name']} "
                f"| {entry['common_name'] or '—'} "
                f"| {n_support} |"
            )

        lines += ["", "---", "", "## Species Details", ""]

        for entry in entries:
            lines += [
                f"### {entry['scientific_name']}",
                f"**Common Name:** {entry['common_name'] or '—'}  ",
                f"**Origin:** {entry['origin'] or '—'}  ",
                f"**Description:** {entry['description'] or '—'}  ",
                f"**Uses:** {entry['uses'] or '—'}  ",
                f"**Propagation:** {entry['propagation'] or '—'}  ",
                "",
            ]

        return "\n".join(lines)

    def _headers(self) -> dict:
        return {
            "Authorization": f"token {self._token}",
            "Accept": "application/vnd.github.v3+json",
        }

    # ------------------------------------------------------------------
    # Import (static — no token needed for public repos)
    # ------------------------------------------------------------------

    @staticmethod
    def import_from_url(repo_url: str, db) -> dict:
        """Fetch gallery.json from a public repo and merge into local DB.

        For each species in the imported gallery:
          - If the species does not exist locally, create it with the imported metadata.
          - If it already exists, skip metadata and only merge embeddings.

        Returns {"new_species": int, "merged_species": int, "embeddings_added": int}
        """
        owner, repo = GithubGallery._parse_repo(repo_url)

        gallery = None
        for branch in ("main", "master"):
            url  = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/gallery.json"
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200:
                gallery = resp.json()
                break

        if gallery is None:
            raise FileNotFoundError(
                f"gallery.json not found in {repo_url}\n"
                "Make sure the repo is public and has been exported at least once."
            )

        new_species      = 0
        merged_species   = 0
        embeddings_added = 0

        for entry in gallery.get("species", []):
            sci_name = entry.get("scientific_name", "").strip()
            if not sci_name:
                continue

            raw = entry.get("embeddings", [])
            if not raw:
                continue
            embeddings = np.array(raw, dtype=np.float32)
            if embeddings.ndim == 1:
                embeddings = embeddings.reshape(1, -1)

            existing = db.get_species_by_scientific_name(sci_name)
            if existing is None:
                species_id = db.add_species(
                    scientific_name = sci_name,
                    common_name     = entry.get("common_name", ""),
                    origin          = entry.get("origin", ""),
                    description     = entry.get("description", ""),
                    uses            = entry.get("uses", ""),
                    propagation     = entry.get("propagation", ""),
                )
                new_species += 1
            else:
                species_id = existing["id"]
                merged_species += 1

            added = db.merge_prototype(species_id, embeddings)
            embeddings_added += added

        return {
            "new_species":      new_species,
            "merged_species":   merged_species,
            "embeddings_added": embeddings_added,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_repo(repo_url: str) -> "tuple[str, str]":
        """Extract (owner, repo) from a variety of URL formats."""
        url = repo_url.strip().rstrip("/")
        # Strip .git suffix
        if url.endswith(".git"):
            url = url[:-4]
        # Strip protocol + host
        if "github.com/" in url:
            url = url.split("github.com/", 1)[1]
        # Drop any trailing path segments beyond owner/repo
        parts = [p for p in url.split("/") if p]
        if len(parts) < 2:
            raise ValueError(
                f"Cannot parse GitHub repo from: {repo_url!r}\n"
                "Expected format: github.com/owner/repo"
            )
        return parts[0], parts[1]
