"""Export versioned JSON schemas from Pydantic models."""

from pathlib import Path

from cubesat_edge.schemas import export_json_schemas


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    paths = export_json_schemas(repo_root / "schemas")
    for name, path in paths.items():
        print(f"Exported {name}: {path}")


if __name__ == "__main__":
    main()
