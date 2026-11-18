"""Static source/import and accidental-asset audit; does not execute experiments."""

from pathlib import Path
import ast, json, re, hashlib

ROOT = Path(__file__).resolve().parents[1]


def main():
    files = list((ROOT / "asynchandoff").rglob("*.py")) + list(
        (ROOT / "reference").rglob("*.py")
    )
    for p in files:
        ast.parse(p.read_text(), filename=str(p))
    bad = []
    for p in ROOT.rglob("*"):
        if not p.is_file() or any(
            x in p.parts for x in [".git", "__pycache__", ".pytest_cache"]
        ):
            continue
        if p.suffix in [".pt", ".pth", ".ckpt"]:
            bad.append(str(p.relative_to(ROOT)))
        if p.suffix in [".py", ".md", ".json"]:
            if re.search(
                r"(?:gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,}|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----)",
                p.read_text(errors="replace"),
            ):
                bad.append(str(p.relative_to(ROOT)))
    if bad:
        raise RuntimeError(bad)
    print(
        json.dumps(
            {
                "python_files_parsed": len(files),
                "bundled_model_weights": False,
                "credential_scan": "passed",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
