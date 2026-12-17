"""Table tops and room light for --vary, beyond ClothDojo's own 17 table materials: Poly Haven's (CC0).

FoldNet++ (arXiv 2609.12433, section 3.4) swaps 268 Poly Haven table materials and 976 indoor environment maps, 214 of
them Poly Haven's. looks.json beside this file is our list: every Poly Haven texture a table top could be made of,
and every indoor environment map, each with the hash of its files on the day it was listed. twin.py draws from it.

  uv run sim/looks.py catalog      anywhere with a network: ask Poly Haven's API and write looks.json again
  .venv/bin/python ~/piper-clothdojo/sim/looks.py fetch
                                   on the VM, from ClothDojo's root: download the listed files (about 1 GB at 1k) into
                                   data/visual-assets/stch-looks, each checked against Poly Haven's MD5. Safe to re-run.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILE = HERE / "looks.json"
RESOLUTION = "1k"                      # the cameras are 640 x 480; ClothDojo's own set is 2k
FOLDER = "stch-looks"                  # in ClothDojo's data/visual-assets
# A texture is a table top if it is in one of TABLE's categories and in none of NOT's (Poly Haven's own categories).
TABLE = {"wood", "plaster-concrete", "concrete", "plaster", "metal", "tiles", "fabric", "leather"}
NOT = {"terrain", "bark", "sand", "road", "asphalt", "roofing", "cobblestone", "brick", "gravel", "snow", "aerial", "rock",
       "fur", "collection: moon"}


def listed():
    """looks.json: {"tables": [{"id", "size_mm"}], "maps": [id], "files_hash": {id: hash}, ...}"""
    if not FILE.exists(): raise FileNotFoundError(f"{FILE} is missing: uv run sim/looks.py catalog")
    return json.loads(FILE.read_text())


def catalog():
    """looks.json as ClothDojo's own catalogue type, so that its downloader and its material binder take it."""
    from clothdojo.assets.materials import LightingAsset, MaterialAsset, MaterialCatalog
    c = listed()
    return MaterialCatalog(materials=tuple(MaterialAsset(t["id"], "table", ("Diffuse",), tuple(t["size_mm"])) for t in c["tables"]),
                           lighting=tuple(LightingAsset(m, 0.0) for m in c["maps"]),
                           source_files_hashes=tuple(sorted(c["files_hash"].items())), resolution=c["resolution"])


def root():
    """Where the files are on this VM. Raises with what to run when any is missing."""
    import clothdojo.data.isaac_render as ir
    from clothdojo.assets.materials import require_polyhaven_assets
    folder = Path(ir.__file__).resolve().parents[3] / "data/visual-assets" / FOLDER
    try:
        return require_polyhaven_assets(folder, catalog())
    except FileNotFoundError as e:
        raise FileNotFoundError(f"{e}. Run once on this VM, from ClothDojo's root: .venv/bin/python {Path(__file__).resolve()} fetch") from None


def api(path):
    request = urllib.request.Request("https://api.polyhaven.com/" + path, headers={"User-Agent": "stch-bots piper-clothdojo looks"})
    for attempt in range(4):
        try:
            return json.load(urllib.request.urlopen(request, timeout=60))
        except OSError:
            if attempt == 3: raise
            time.sleep(2 ** attempt)


def write_catalog():
    textures, tables, hashes = api("assets?t=textures"), [], {}
    for asset_id, t in sorted(textures.items()):
        cats = set(t.get("categories", []))
        if not cats & TABLE or cats & NOT: continue
        files = api(f"files/{asset_id}")
        if not all(RESOLUTION in files.get(ch, {}) and "jpg" in files[ch][RESOLUTION] for ch in ("Diffuse", "nor_gl", "Rough")):
            print("  left out, a map is missing:", asset_id, flush=True); continue
        size = t.get("dimensions") or [1000, 1000]
        tables.append({"id": asset_id, "size_mm": [float(size[0]), float(size[1])]})
        hashes[asset_id] = t["files_hash"]
        if len(tables) % 25 == 0: print(f"  {len(tables)} table tops", flush=True)
    maps = sorted(k for k, m in api("assets?t=hdris").items() if "indoor" in m.get("categories", []))
    hashes.update({k: api(f"info/{k}")["files_hash"] for k in maps})
    FILE.write_text(json.dumps({
        "about": "Poly Haven table tops and indoor environment maps for twin.py --vary (sim/looks.py catalog wrote this)",
        "source": {"name": "Poly Haven", "license": "CC0", "license_url": "https://polyhaven.com/license", "selected_on": time.strftime("%Y-%m-%d")},
        "resolution": RESOLUTION, "table_categories": sorted(TABLE), "left_out_categories": sorted(NOT),
        "tables": tables, "maps": maps, "files_hash": dict(sorted(hashes.items()))}, indent=1) + "\n")
    print(f"wrote {FILE}: {len(tables)} table tops, {len(maps)} indoor environment maps")


def fetch():
    """ClothDojo's prepare_polyhaven_assets, sixteen assets at a time (one at a time it takes over an hour): the same
    folders, the same check of each asset's files hash against the catalogue and of each file against its MD5."""
    from concurrent.futures import ThreadPoolExecutor

    import clothdojo.data.isaac_render as ir
    from clothdojo.assets.materials import _download_verified, _file_entry, require_polyhaven_assets
    out = Path(ir.__file__).resolve().parents[3] / "data/visual-assets" / FOLDER
    c, listing = catalog(), listed()

    def one(asset):
        asset_id, table = asset
        if api(f"info/{asset_id}").get("files_hash") != listing["files_hash"][asset_id]:
            return f"{asset_id}: Poly Haven's files changed since looks.json was written (sim/looks.py catalog writes it again)"
        files = api(f"files/{asset_id}")
        wanted = ([("Diffuse", "jpg", table.directory(out) / "base_color.jpg"), ("nor_gl", "jpg", table.directory(out) / "normal_gl.jpg"),
                   ("Rough", "jpg", table.directory(out) / "roughness.jpg")] if table else [("hdri", "hdr", out / "lighting" / f"{asset_id}.hdr")])
        try:
            for channel, kind, target in wanted: _download_verified(_file_entry(files, channel, c.resolution, kind), target)
        except (OSError, RuntimeError) as e:
            return f"{asset_id}: {e}"

    assets = [(m.id, m) for m in c.materials] + [(m.id, None) for m in c.lighting]
    with ThreadPoolExecutor(16) as pool:
        failed = [r for r in pool.map(one, assets) if r]
    for line in failed: print(" ", line)
    if failed: raise SystemExit(f"LOOKS_FAILED: {len(failed)} of {len(assets)} assets; run it again")
    require_polyhaven_assets(out, c)
    print("LOOKS_DONE", len(c.materials), "table tops and", len(c.lighting), "environment maps in", out)


if __name__ == "__main__":
    {"catalog": write_catalog, "fetch": fetch}[sys.argv[1] if len(sys.argv) > 1 else ""]()
