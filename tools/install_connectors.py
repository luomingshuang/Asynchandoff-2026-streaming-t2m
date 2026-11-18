"""Install only the hash-verified author checkpoints into reference paths."""

from pathlib import Path
import hashlib, json, shutil
from asynchandoff.paths import ROOT, resolve_path


def main():
    manifest = json.loads((ROOT / "checkpoints/manifest.json").read_text())
    targets = {
        "base_connector.pt": "research_v216_semantic_connector/semantic_no_attention/best.pt",
        "jerk_aware_connector.pt": "research_v248_jerk_connector/loss_only/best.pt",
    }
    for row in manifest["checkpoints"]:
        source = ROOT / "checkpoints" / row["filename"]
        expected = row["sha256"]
        actual = hashlib.sha256(source.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError("Checkpoint hash mismatch: " + row["filename"])
        dest = resolve_path("workspace", targets[row["filename"]])
        if dest.exists():
            if hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
                raise RuntimeError(
                    "Existing checkpoint differs; refusing overwrite: " + str(dest)
                )
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
        print(row["filename"], expected, "installed")


if __name__ == "__main__":
    main()
