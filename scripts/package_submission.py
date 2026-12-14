"""Build a checksummed Q-RAG handoff from committed, allow-listed files."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--team-report",type=Path,help="Local directory with personalized PDF and student-ids.tex")
    args = parser.parse_args()
    archive = subprocess.check_output(["git","archive","--format=zip","HEAD"],cwd=ROOT)
    checksums = []
    with ZipFile(BytesIO(archive)) as source, ZipFile(args.output,"x",compression=ZIP_DEFLATED) as output:
        for name in sorted(source.namelist()):
            if name.endswith("/") or not (
                name.startswith(("qrag/","scripts/","tests/","docs/","submission/",
                                 "results/reproduced/","results/experiment", ".streamlit/"))
                or name in ("README.md","LICENSE","requirements.txt","FACTS.md","CHANGELOG.md",
                            "SECURITY.md",".gitignore",".env.example")
            ):
                continue
            data = source.read(name)
            if args.team_report and name == "submission/manuscripts/Q-RAG_University_Report.pdf":
                data = (args.team_report / "Q-RAG_University_Report.pdf").read_bytes()
            output.writestr(name,data)
            checksums.append(f"{sha256(data).hexdigest()}  {name}")
        if args.team_report:
            name = "submission/manuscripts/student-ids.tex"
            data = (args.team_report / "student-ids.tex").read_bytes()
            output.writestr(name,data)
            checksums.append(f"{sha256(data).hexdigest()}  {name}")
        output.writestr("SHA256SUMS.txt","\n".join(checksums)+"\n")

    with ZipFile(args.output) as output:
        assert output.testzip() is None
        names = set(output.namelist())
        listed = set()
        for line in output.read("SHA256SUMS.txt").decode().splitlines():
            digest, name = line.split("  ",1)
            assert sha256(output.read(name)).hexdigest() == digest
            listed.add(name)
        assert names == listed | {"SHA256SUMS.txt"}
        assert not any(name.startswith(("cache/","data/","ALL DOCS/")) or "local-responses" in name for name in names)
    print(f"{args.output}: {len(checksums)} verified files, {args.output.stat().st_size:,} bytes")

if __name__ == "__main__":
    main()
