"""ISIC Archive REST API v2 Crawler.

Collects verified dermoscopic skin lesion images and clinical metadata from
the official ISIC Archive API (https://api.isic-archive.com/api/v2/),
automatically excluding HAM10000 duplicates and validating downloaded images.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

from src.config import (
    DEFAULT_API_QUOTAS,
    ISIC_API_BASE_URL,
    ISIC_API_CLASS_QUERIES,
    LOCALIZATION_NORMALIZE_MAP,
)


def _normalize_localization(clinical_meta: Dict[str, Any]) -> str:
    """Extract and normalize anatomical localization from ISIC clinical metadata."""
    for key in ("anatom_site_3", "anatom_site_2", "anatom_site_1", "anatom_site_general"):
        raw = clinical_meta.get(key)
        if isinstance(raw, str) and raw.strip():
            norm = raw.strip().lower()
            if norm in LOCALIZATION_NORMALIZE_MAP:
                return LOCALIZATION_NORMALIZE_MAP[norm]
            # Fuzzy fallback for common ISIC anatomical site strings
            if "head" in norm or "neck" in norm or "face" in norm:
                return "face"
            if "upper" in norm or "arm" in norm:
                return "upper extremity"
            if "lower" in norm or "leg" in norm:
                return "lower extremity"
            if "posterior" in norm or "back" in norm:
                return "back"
            if "trunk" in norm or "torso" in norm or "abdomen" in norm:
                return "trunk"
            return norm
    return "unknown"


class ISICAPICrawler:
    """Downloads dermoscopic images and metadata from ISIC Archive API v2."""

    def __init__(
        self,
        output_dir: Path,
        exclude_ids: Optional[Set[str]] = None,
        exclude_ham_attribution: bool = True,
        timeout: int = 20,
        max_workers: int = 6,
        request_delay: float = 0.2,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.images_dir = self.output_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)

        self.exclude_ids: Set[str] = set(exclude_ids) if exclude_ids else set()
        self.exclude_ham_attribution = exclude_ham_attribution
        self.timeout = timeout
        self.max_workers = max_workers
        self.request_delay = request_delay

        self.session = requests.Session()
        self.session.headers.update(
            {"User-Agent": "AcademicSkinLesionResearch/1.0 (Educational Project)"}
        )

    def _is_excluded(self, item: Dict[str, Any]) -> bool:
        """Check whether an ISIC record overlaps with HAM10000 or already seen IDs."""
        isic_id = item.get("isic_id", "")
        if not isic_id or isic_id in self.exclude_ids:
            return True
        if self.exclude_ham_attribution:
            attribution = str(item.get("attribution", "")).lower()
            if "ham10000" in attribution or "vidir" in attribution:
                return True
        return False

    def _fetch_metadata_for_query(
        self,
        query: str,
        dx_code: str,
        limit_needed: int,
        seen_ids: Set[str],
    ) -> List[Dict[str, Any]]:
        """Paginate through ISIC API v2 search results until `limit_needed` valid records are gathered."""
        collected: List[Dict[str, Any]] = []
        url: Optional[str] = ISIC_API_BASE_URL
        params: Optional[Dict[str, Any]] = {"query": query, "limit": 100}

        while url and len(collected) < limit_needed:
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                resp.raise_for_status()
                payload = resp.json()
            except Exception as exc:
                print(f"[WARN] API request failed for query='{query}': {exc}")
                break

            results = payload.get("results", [])
            if not results:
                break

            for item in results:
                if len(collected) >= limit_needed:
                    break
                if self._is_excluded(item):
                    continue

                isic_id = item["isic_id"]
                if isic_id in seen_ids:
                    continue

                img_url = (item.get("files") or {}).get("full", {}).get("url")
                if not img_url:
                    continue

                clinical = (item.get("metadata") or {}).get("clinical") or {}
                lesion_id = clinical.get("lesion_id") or f"ISIC_API_{isic_id}"
                sex = str(clinical.get("sex") or "unknown").strip().lower()
                age = clinical.get("age_approx", None)
                localization = _normalize_localization(clinical)

                seen_ids.add(isic_id)
                collected.append(
                    {
                        "image_id": isic_id,
                        "lesion_id": lesion_id,
                        "dx": dx_code,
                        "age": age,
                        "sex": sex if sex in ("male", "female") else "unknown",
                        "localization": localization,
                        "data_source": "isic_api_v2",
                        "license": item.get("copyright_license", "unknown"),
                        "attribution": item.get("attribution", "unknown"),
                        "download_url": img_url,
                        "image_path": str(self.images_dir / f"{isic_id}.jpg"),
                    }
                )

            url = payload.get("next")
            params = None  # `next` URL already contains cursor & query params
            time.sleep(self.request_delay)

        return collected

    def _download_single_image(self, record: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        """Download and verify a single image file; skip if already downloaded and valid."""
        dest_path = Path(record["image_path"])
        if dest_path.exists() and dest_path.stat().st_size > 1024:
            if self._verify_image(dest_path):
                return True, record

        try:
            resp = self.session.get(record["download_url"], timeout=self.timeout)
            resp.raise_for_status()
            dest_path.write_bytes(resp.content)
            if self._verify_image(dest_path):
                return True, record
            dest_path.unlink(missing_ok=True)
            return False, record
        except Exception:
            dest_path.unlink(missing_ok=True)
            return False, record

    @staticmethod
    def _verify_image(path: Path) -> bool:
        """Verify that the image can be opened by Pillow and is non-trivial in size."""
        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                w, h = img.size
            return w >= 64 and h >= 64
        except Exception:
            return False

    def crawl(
        self,
        class_quotas: Optional[Dict[str, int]] = None,
    ) -> pd.DataFrame:
        """Collect metadata and download images for each target class according to `class_quotas`."""
        quotas = class_quotas or DEFAULT_API_QUOTAS
        all_candidates: List[Dict[str, Any]] = []
        seen_ids: Set[str] = set()

        print("=" * 68)
        print("STAGE 1 — ISIC Archive REST API v2 Collection")
        print("=" * 68)

        for dx_code, quota in quotas.items():
            if quota <= 0:
                continue
            queries = ISIC_API_CLASS_QUERIES.get(dx_code, [])
            if not queries:
                print(f"[WARN] No ISIC API query configured for class '{dx_code}'. Skipping.")
                continue

            class_records: List[Dict[str, Any]] = []
            for q in queries:
                remaining = quota - len(class_records)
                if remaining <= 0:
                    break
                fetched = self._fetch_metadata_for_query(
                    query=q,
                    dx_code=dx_code,
                    limit_needed=remaining,
                    seen_ids=seen_ids,
                )
                class_records.extend(fetched)

            print(f"  [Class {dx_code:>5}] Found {len(class_records):>4} / {quota} candidates")
            all_candidates.extend(class_records)

        if not all_candidates:
            print("[WARN] No candidate images found.")
            return pd.DataFrame()

        print(f"\nDownloading & verifying {len(all_candidates)} images ({self.max_workers} threads)...")
        valid_records: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = [executor.submit(self._download_single_image, rec) for rec in all_candidates]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="ISIC API Download"):
                ok, rec = fut.result()
                if ok:
                    valid_records.append(rec)

        df = pd.DataFrame(valid_records)
        if not df.empty:
            df = df.drop(columns=["download_url"], errors="ignore")
            meta_csv = self.output_dir / "external_isic_api_metadata.csv"
            df.to_csv(meta_csv, index=False)
            print(f"\n[DONE] Saved {len(df)} verified images & metadata to: {meta_csv}")
            print(df["dx"].value_counts().to_string())

        return df

