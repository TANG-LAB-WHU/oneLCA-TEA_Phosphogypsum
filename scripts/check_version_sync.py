import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def extract_first(pattern: str, text: str, file_label: str) -> str:
    match = re.search(pattern, text, flags=re.MULTILINE)
    if not match:
        raise ValueError(f"Could not find version in {file_label}")
    return match.group(1)


def main() -> int:
    pyproject_text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    settings_text = (ROOT / "config" / "settings.yaml").read_text(encoding="utf-8")
    init_text = (ROOT / "pgloop" / "__init__.py").read_text(encoding="utf-8")
    dashboard_text = (ROOT / "pgloop" / "visualization" / "dashboard.py").read_text(
        encoding="utf-8"
    )
    readme_text = (ROOT / "README.md").read_text(encoding="utf-8")

    pyproject_version = extract_first(
        r'^version\s*=\s*"([^"]+)"',
        pyproject_text,
        "pyproject.toml",
    )
    bumpversion_current = extract_first(
        r'^current_version\s*=\s*"([^"]+)"',
        pyproject_text,
        "pyproject.toml [tool.bumpversion]",
    )
    settings_version = extract_first(
        r'^\s*version:\s*"([^"]+)"',
        settings_text,
        "config/settings.yaml",
    )
    init_version = extract_first(
        r'^__version__\s*=\s*"([^"]+)"',
        init_text,
        "pgloop/__init__.py",
    )
    readme_version = extract_first(
        r"version-v([0-9]+\.[0-9]+\.[0-9]+)-green\.svg",
        readme_text,
        "README.md",
    )

    # dashboard.py either imports __version__ dynamically from pgloop or embeds a literal version
    if re.search(r"from\s+pgloop\s+import\s+[^\n]*__version__", dashboard_text):
        dashboard_version = init_version
    else:
        dashboard_version = extract_first(
            r"PG-LCA-TEA v([0-9]+\.[0-9]+\.[0-9]+)",
            dashboard_text,
            "pgloop/visualization/dashboard.py",
        )

    versions = {
        "pyproject.toml": pyproject_version,
        "pyproject.toml [tool.bumpversion]": bumpversion_current,
        "config/settings.yaml": settings_version,
        "pgloop/__init__.py": init_version,
        "pgloop/visualization/dashboard.py": dashboard_version,
        "README.md": readme_version,
    }

    unique_versions = set(versions.values())
    if len(unique_versions) == 1:
        version = unique_versions.pop()
        print(f"Version sync check passed: {version}")
        return 0

    print("Version mismatch detected:")
    for file_name, version in versions.items():
        print(f"- {file_name}: {version}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
