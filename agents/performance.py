import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from agents.paths import CHECKPOINTS, REPORTS


class PerformanceReport:
    def __init__(self, path, mode):
        path = Path(path)
        if mode == "Training":
            folder = REPORTS if path.parent.resolve() == CHECKPOINTS else path.parent
            path = folder / (path.stem + "_performance.html")
        self.html_path = path.with_suffix(".html")
        self.csv_path = path.with_suffix(".csv")
        self.rows = []
        self._payload = bytearray(b"[")
        template = Path(__file__).with_name("performance.html").read_text(encoding="utf-8")
        script = Path(__file__).with_name("performance.js").read_text(encoding="utf-8")
        template = template.replace("@@SCRIPT@@", script).replace("@@MODE@@", mode)
        self._header, self._footer = template.encode("utf-8").split(b"@@ROWS@@")

    def record(self, cycle, episodes):
        if not episodes:
            return
        start = len(self.rows)
        for episode in episodes:
            row = {"episode": len(self.rows) + 1, "cycle": cycle, **episode}
            self.rows.append({key: round(val, 6) if isinstance(val, float) else val
                              for key, val in row.items()})

        batch = self.rows[start:]
        encoded = json.dumps(batch, allow_nan=False, separators=(",", ":"))
        if start:
            self._payload.extend(b",")
        self._payload.extend(encoded[1:-1].replace("<", "\\u003c").encode("ascii"))
        if not start:
            self.html_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("a" if start else "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.rows[0].keys())
            if not start:
                writer.writeheader()
            writer.writerows(batch)

        with NamedTemporaryFile(mode="wb", delete=False,
                                dir=self.html_path.parent, suffix=".tmp") as file:
            file.write(self._header)
            file.write(self._payload)
            file.write(b"]")
            file.write(self._footer)
        Path(file.name).replace(self.html_path)
