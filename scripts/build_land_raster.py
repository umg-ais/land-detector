"""
Buduje raster ląd/morze z pliku GDEM (.tif) → data/dist_raster.npz.

Uruchomienie jednorazowe:
    python scripts/build_land_raster.py <sciezka_do_gdem.tif>

Wynik trafia do ./data/dist_raster.npz, skąd czyta go detektor
(zmapowane do /app/data/dist_raster.npz w kontenerze).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt


def build_from_gdem(tif_path: str, raster_out: str = "data/dist_raster.npz") -> None:
    with rasterio.open(tif_path) as src:
        data      = src.read(1)
        transform = src.transform
        height, width = src.height, src.width

    # rasterio czyta GeoTIFF north-up (row 0 = lat_max). classify_points
    # indeksuje south-up (row 0 = lat_min), więc flipujemy tu, żeby konwencje
    # się zgadzały. Bez tego Kopenhaga (55°N) trafia na wiersz 55°S (Ocean
    # Południowy) i pokazuje "sea" z dist_land=1017 km.
    mask_land = np.flipud(data > 0)

    lat_max = transform.f
    lon_min = transform.c
    res_lon = transform.a
    res_lat = abs(transform.e)
    lat_min = lat_max - height * res_lat

    print(f"Rozdzielczość: {res_lat:.4f}° (~{res_lat * 111:.1f} km)")
    print(f"Zakres: lat {lat_min:.1f}..{lat_max:.1f}, "
          f"lon {lon_min:.1f}..{lon_min + width * res_lon:.1f}")
    print(f"Ląd:  {mask_land.sum() / 1e6:.1f}M px ({mask_land.mean() * 100:.1f}%)")
    print(f"Woda: {(~mask_land).sum() / 1e6:.1f}M px")

    # Konwencja (zgodna z classify_points):
    #   dist_land[i,j]  — "jak głęboko w lądzie jesteś"  (0 dla wody, rośnie w głąb lądu)
    #   dist_ocean[i,j] — "jak głęboko w oceanie jesteś" (0 dla lądu, rośnie w głąb oceanu)
    # distance_transform_edt(x) dla każdego niezerowego piksela zwraca odległość
    # do najbliższego zerowego — czyli "jak głęboko w foreground jesteś".
    print("Liczę distance transform...")
    dist_land  = distance_transform_edt(mask_land)  * res_lat
    dist_ocean = distance_transform_edt(~mask_land) * res_lat

    Path(raster_out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        raster_out,
        mask=mask_land,
        dist_land=dist_land.astype(np.float32),
        dist_ocean=dist_ocean.astype(np.float32),
        meta=np.array([lat_min, lon_min, res_lat]),
    )
    print(f"Zapisano: {raster_out}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Użycie: python scripts/build_land_raster.py <gdem.tif>")
        sys.exit(1)
    build_from_gdem(sys.argv[1])
