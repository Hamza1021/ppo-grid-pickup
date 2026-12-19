"""CSV loader and explicitly synthetic example data; no original data are bundled."""
import argparse
import csv
from pathlib import Path
import numpy as np

SPLITS = {"training": "training", "validation": "validation", "testing": "test"}
RESTRICTED_CELLS = ((0,0),(0,2),(0,3),(0,4),(1,0),(1,2),(1,4),(2,0),(2,2),(2,4),
                    (3,0),(3,1),(3,2),(3,4),(4,0),(4,1),(4,2),(4,4))


def eligible_cells(variant):
    if variant not in (0, 1, 2, 3):
        raise ValueError("variant must be 0, 1, 2 or 3")
    return tuple((v, h) for v in range(5) for h in range(5)) if variant in (0, 1) else RESTRICTED_CELLS


class EpisodeDataset:
    """Original CSV layout, with split validation and lazy episode caching."""
    def __init__(self, data_dir, variant):
        self.root = Path(data_dir) / f"variant_{variant}"
        self.cells = set(eligible_cells(variant))
        self.splits = {}
        seen = set()
        for mode, tag in SPLITS.items():
            path = self.root / f"{tag}_episodes.csv"
            with path.open(newline="", encoding="utf-8-sig") as f:
                rows = csv.DictReader(f)
                if f"{tag}_episodes" not in (rows.fieldnames or []):
                    raise ValueError(f"Missing {tag}_episodes column: {path}")
                ids = tuple(int(r[f"{tag}_episodes"]) for r in rows)
            if not ids or len(ids) != len(set(ids)) or seen.intersection(ids):
                raise ValueError(f"Empty, duplicate or overlapping episode IDs in {path}")
            seen.update(ids)
            self.splits[mode] = ids
        self._cache = {}

    def episode(self, episode_id):
        if episode_id not in self._cache:
            path = self.root / "episode_data" / f"episode_{episode_id:03d}.csv"
            events = {}
            with path.open(newline="", encoding="utf-8-sig") as f:
                rows = csv.DictReader(f)
                required = {"step", "vertical_idx", "horizontal_idx"}
                if not required.issubset(rows.fieldnames or []):
                    raise ValueError(f"Missing episode columns: {path}")
                for r in rows:
                    step = int(r["step"])
                    loc = int(r["vertical_idx"]), int(r["horizontal_idx"])
                    if not (0 <= step <= 200) or loc not in self.cells:
                        raise ValueError(f"Invalid event in {path}: step={step}, location={loc}")
                    events.setdefault(step, []).append(loc)
            self._cache[episode_id] = events
        return self._cache[episode_id]


def generate_demo(data_dir, variant=0, seed=7, counts=(12, 4, 4)):
    """Generate synthetic arrivals for a runnable demonstration, not research replication."""
    if len(counts) != 3 or min(counts) < 1:
        raise ValueError("Need positive counts for training, validation and testing.")
    cells = eligible_cells(variant)
    root = Path(data_dir) / f"variant_{variant}"
    # Never overwrite course data or an existing demo silently.
    root.mkdir(parents=True, exist_ok=False)
    (root / "episode_data").mkdir()
    rng = np.random.default_rng(seed)
    start = 0
    for (_, tag), count in zip(SPLITS.items(), counts):
        ids = range(start, start + count)
        with (root / f"{tag}_episodes.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([f"{tag}_episodes"])
            writer.writerows([i] for i in ids)
        for i in ids:
            with (root / "episode_data" / f"episode_{i:03d}.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["step", "vertical_idx", "horizontal_idx"])
                for step in range(1, 201):
                    if rng.random() < 0.24:
                        v, h = cells[int(rng.integers(len(cells)))]
                        writer.writerow([step, v, h])
        start += count
    (root / "SYNTHETIC_DATA.txt").write_text(f"Generated demonstration data; seed={seed}; counts={counts}.\n")
    return root


def main():
    p = argparse.ArgumentParser(description="Generate synthetic pickup-and-delivery episodes.")
    p.add_argument("--data-dir", default="data/demo")
    p.add_argument("--variant", type=int, default=0)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    print(generate_demo(args.data_dir, args.variant, args.seed))


if __name__ == "__main__":
    main()
