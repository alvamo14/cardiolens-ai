"""Descarga idempotente de PTB-XL desde PhysioNet."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

from src.utils.config import Config, parse_config_arg
from src.utils.seed import set_seed

_CHUNK = 1 << 20
_METADATA_FILES = ("ptbxl_database.csv", "scp_statements.csv")


def _remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req) as resp:
        return int(resp.headers["Content-Length"])


def _download_with_resume(url: str, dest: Path) -> None:
    """Descarga `url` a `dest`, reanudando si existe un fichero parcial."""
    total = _remote_size(url)
    done = dest.stat().st_size if dest.exists() else 0
    if done == total:
        return
    if done > total:
        dest.unlink()
        done = 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
    with urllib.request.urlopen(req) as resp, open(dest, "ab" if done else "wb") as out:
        if done and resp.status != 206:  # servidor ignora Range: reiniciar
            out.close()
            dest.unlink()
            return _download_with_resume(url, dest)
        last_pct = -1
        while chunk := resp.read(_CHUNK):
            out.write(chunk)
            done += len(chunk)
            pct = int(100 * done / total)
            if pct != last_pct and pct % 5 == 0:
                print(f"  descargado {pct}% ({done / 1e6:.0f}/{total / 1e6:.0f} MB)", flush=True)
                last_pct = pct


def _extract(zip_path: Path, data_dir: Path, sampling_rate: int) -> None:
    """Extrae metadatos y solo los registros de la frecuencia pedida, sin carpeta raíz."""
    wanted_prefix = f"records{sampling_rate}/"
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            rel = member.filename.split("/", 1)[1] if "/" in member.filename else member.filename
            if rel in _METADATA_FILES or rel.startswith(wanted_prefix):
                target = data_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def is_complete(data_dir: Path, sampling_rate: int) -> bool:
    return (data_dir / f".complete_{sampling_rate}").exists()


def download_ptbxl(cfg: Config) -> Path:
    """Descarga y extrae PTB-XL. No hace nada si ya está completo."""
    data_dir = Path(cfg["paths"]["data_dir"])
    fs = int(cfg["data"]["sampling_rate"])
    if is_complete(data_dir, fs):
        print(f"PTB-XL ({fs} Hz) ya presente en {data_dir}; nada que hacer.")
        return data_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir.parent / "ptb-xl.zip"
    print(f"Descargando PTB-XL desde PhysioNet a {zip_path} ...")
    _download_with_resume(cfg["data"]["url"], zip_path)
    print("Extrayendo ...")
    _extract(zip_path, data_dir, fs)
    (data_dir / f".complete_{fs}").touch()
    if not cfg["data"]["keep_zip"]:
        zip_path.unlink()
    print("Listo.")
    return data_dir


if __name__ == "__main__":
    config = parse_config_arg("Descarga PTB-XL")
    set_seed(config["seed"])
    download_ptbxl(config)
