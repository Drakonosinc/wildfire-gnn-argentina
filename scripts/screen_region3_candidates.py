"""Stage 1: Data-driven 3rd-biome FIRMS screening and Brys et al. (2025) metadata check (runs on Colab CPU)."""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd


YEARS = [2018, 2019, 2020, 2021, 2022, 2023, 2024]
GRID_N = 25

# Non-overlapping 3.5 deg (lat) x 3.0 deg (lon) Argentine boxes matching Region 1 & Region 2 geometry.
CANDIDATES: dict[str, dict[str, float | str]] = {
    "ref_corrientes": {
        "label": "Corrientes / Esteros del Ibera (Ref R2)",
        "lat_min": -30.0,
        "lat_max": -26.5,
        "lon_min": -59.0,
        "lon_max": -56.0,
    },
    "chaco_seco": {
        "label": "Gran Chaco Seco (Salta/SdE/Chaco/Formosa)",
        "lat_min": -27.5,
        "lat_max": -24.0,
        "lon_min": -64.5,
        "lon_max": -61.5,
    },
    "delta_parana": {
        "label": "Delta del Parana / Litoral (ER/SF)",
        "lat_min": -34.5,
        "lat_max": -31.0,
        "lon_min": -61.5,
        "lon_max": -58.5,
    },
    "yungas_noa": {
        "label": "Yungas / Chaco Occidental (Salta/Jujuy/Tucuman)",
        "lat_min": -26.0,
        "lat_max": -22.5,
        "lon_min": -66.0,
        "lon_max": -63.0,
    },
    "chaco_oriental": {
        "label": "Chaco Oriental / Formosa",
        "lat_min": -26.5,
        "lat_max": -23.0,
        "lon_min": -61.5,
        "lon_max": -58.5,
    },
    "misiones_selva": {
        "label": "Misiones / Selva Paranaense",
        "lat_min": -28.5,
        "lat_max": -25.0,
        "lon_min": -56.0,
        "lon_max": -53.0,
    },
    "patagonia_andina": {
        "label": "Patagonia Andina (RN/Chubut/Neuquen)",
        "lat_min": -43.0,
        "lat_max": -39.5,
        "lon_min": -72.0,
        "lon_max": -69.0,
    },
}


def download_with_retry(url: str, dest: Path, retries: int = 3) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
                out.write(resp.read())
            return dest
        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(f"Failed downloading {url}: {exc}") from exc
            time.sleep(2.0 * attempt)
    return dest


def assign_grid_cell(
    lats: np.ndarray,
    lons: np.ndarray,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    grid_n: int = GRID_N,
) -> np.ndarray:
    """Exact grid-binning formula matching src/wildfire_gnn/data.py."""
    dlat = (lat_max - lat_min) / grid_n
    dlon = (lon_max - lon_min) / grid_n
    r = np.clip(np.floor((lat_max - lats) / dlat).astype(np.int64), 0, grid_n - 1)
    c = np.clip(np.floor((lons - lon_min) / dlon).astype(np.int64), 0, grid_n - 1)
    return r * grid_n + c


def fetch_brys_metadata(out_path: Path) -> dict:
    doi = "10.1007/s12145-024-01690-z"
    result: dict = {"doi": doi, "crossref": None, "openalex": None, "errors": []}

    # 1) Crossref
    try:
        url = f"https://api.crossref.org/works/{doi}"
        req = urllib.request.Request(url, headers={"User-Agent": "WildfireBenchmark/1.0 (mailto:research@example.org)"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            d = json.loads(resp.read().decode("utf-8"))["message"]
        result["crossref"] = {
            "title": d.get("title"),
            "authors": [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in d.get("author", [])],
            "container_title": d.get("container-title"),
            "volume": d.get("volume"),
            "issue": d.get("issue"),
            "page": d.get("page"),
            "article_number": d.get("article-number"),
            "published": d.get("published"),
            "abstract": d.get("abstract"),
        }
    except Exception as exc:
        result["errors"].append(f"crossref: {exc}")

    # 2) OpenAlex fallback (often returns reconstructed abstract & confirms fields)
    try:
        url = f"https://api.openalex.org/works/https://doi.org/{doi}"
        req = urllib.request.Request(url, headers={"User-Agent": "WildfireBenchmark/1.0 (mailto:research@example.org)"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            oa = json.loads(resp.read().decode("utf-8"))
        inv = oa.get("abstract_inverted_index") or {}
        abstract_text = None
        if inv:
            max_pos = max(p for positions in inv.values() for p in positions)
            words = [""] * (max_pos + 1)
            for word, positions in inv.items():
                for p in positions:
                    words[p] = word
            abstract_text = " ".join(words)
        biblio = oa.get("biblio") or {}
        result["openalex"] = {
            "title": oa.get("title"),
            "publication_year": oa.get("publication_year"),
            "authors": [a.get("author", {}).get("display_name") for a in oa.get("authorships", [])],
            "source": (oa.get("primary_location") or {}).get("source", {}).get("display_name"),
            "volume": biblio.get("volume"),
            "issue": biblio.get("issue"),
            "first_page": biblio.get("first_page"),
            "last_page": biblio.get("last_page"),
            "abstract": abstract_text,
        }
    except Exception as exc:
        result["errors"].append(f"openalex: {exc}")

    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    cache_dir = Path("/content/firms_screen_cache")
    out_dir = Path("/content/stage1_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Downloading NASA FIRMS Argentina annual CSVs (2018-2024) ===", flush=True)
    frames = []
    for y in YEARS:
        for sensor in ("modis", "viirs-snpp"):
            url = f"https://firms.modaps.eosdis.nasa.gov/data/country/{sensor}/{y}/{sensor}_{y}_Argentina.csv"
            dest = cache_dir / f"{sensor}_{y}_Argentina.csv"
            download_with_retry(url, dest)
            df = pd.read_csv(
                dest,
                usecols=["latitude", "longitude", "acq_date"],
                dtype={"latitude": np.float64, "longitude": np.float64, "acq_date": str},
                low_memory=False,
            )
            df["sensor"] = sensor
            frames.append(df)
            print(f"  loaded {dest.name}: {len(df):,} rows", flush=True)

    all_firms = pd.concat(frames, ignore_index=True)
    all_firms["year"] = pd.to_datetime(all_firms["acq_date"], errors="coerce").dt.year
    all_firms = all_firms.dropna(subset=["latitude", "longitude", "year"]).copy()
    all_firms["year"] = all_firms["year"].astype(np.int32)
    print(f"\nTotal national FIRMS rows (2018-2024): {len(all_firms):,}", flush=True)

    print("\n=== Screening candidate 25x25 biomes ===", flush=True)
    rows = []
    for cid, spec in CANDIDATES.items():
        lat_min = float(spec["lat_min"])
        lat_max = float(spec["lat_max"])
        lon_min = float(spec["lon_min"])
        lon_max = float(spec["lon_max"])

        sub = all_firms[
            all_firms["latitude"].between(lat_min, lat_max)
            & all_firms["longitude"].between(lon_min, lon_max)
        ].copy()
        if len(sub) == 0:
            print(f"  [WARN] {cid}: 0 detections", flush=True)
            continue

        sub["cell_id"] = assign_grid_cell(
            sub["latitude"].to_numpy(),
            sub["longitude"].to_numpy(),
            lat_min,
            lat_max,
            lon_min,
            lon_max,
            GRID_N,
        )
        n_cells_active = int(sub["cell_id"].nunique())
        daily = sub.groupby(["year", "acq_date"])["cell_id"].nunique().reset_index(name="active_cells")

        wf = daily[daily["year"].isin([2022, 2023, 2024])]
        d30_by_year = {
            f"d30_{y}": int(((daily["year"] == y) & (daily["active_cells"] >= 30)).sum())
            for y in YEARS
        }
        wf_d30 = int((wf["active_cells"] >= 30).sum())
        wf_d30_vals = [d30_by_year["d30_2022"], d30_by_year["d30_2023"], d30_by_year["d30_2024"]]
        wf_max_year_share = (max(wf_d30_vals) / wf_d30) if wf_d30 > 0 else np.nan

        row = {
            "candidate_id": cid,
            "label": str(spec["label"]),
            "bbox": f"[{lat_min},{lat_max}]x[{lon_min},{lon_max}]",
            "total_detections_2018_2024": int(len(sub)),
            "active_cells_of_625": n_cells_active,
            "active_cell_pct": round(100.0 * n_cells_active / 625.0, 1),
            "days_ge20_all": int((daily["active_cells"] >= 20).sum()),
            "days_ge30_all": int((daily["active_cells"] >= 30).sum()),
            "days_ge40_all": int((daily["active_cells"] >= 40).sum()),
            "wf_days_ge20": int((wf["active_cells"] >= 20).sum()),
            "wf_days_ge30": wf_d30,
            "wf_days_ge40": int((wf["active_cells"] >= 40).sum()),
            "wf_max_year_share": round(float(wf_max_year_share), 3) if np.isfinite(wf_max_year_share) else None,
            **d30_by_year,
        }
        rows.append(row)

    df_out = pd.DataFrame(rows)
    csv_path = out_dir / "region3_biome_screening.csv"
    df_out.to_csv(csv_path, index=False)
    print("\n=== REGION 3 BIOME SCREENING SUMMARY ===", flush=True)
    cols_show = [
        "candidate_id",
        "total_detections_2018_2024",
        "active_cells_of_625",
        "days_ge30_all",
        "wf_days_ge20",
        "wf_days_ge30",
        "wf_days_ge40",
        "d30_2022",
        "d30_2023",
        "d30_2024",
        "wf_max_year_share",
    ]
    print(df_out[cols_show].to_string(index=False), flush=True)

    print("\n=== Fetching Brys et al. (2025) metadata ===", flush=True)
    brys_path = out_dir / "brys2025_crossref.json"
    brys = fetch_brys_metadata(brys_path)
    print(json.dumps(brys, indent=2, ensure_ascii=False), flush=True)
    print(f"\nSaved outputs to {csv_path} and {brys_path}", flush=True)


if __name__ == "__main__":
    main()
