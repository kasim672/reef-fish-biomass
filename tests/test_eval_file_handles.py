"""evaluate_loader must not keep tensors shared by DataLoader workers (each holds an open file handle)."""
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CODE = textwrap.dedent('''
    import resource
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Dataset
    from src.video.evaluate import evaluate_loader
    from src.video.registry import collate, make_sample

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, hard))

    class DS(Dataset):
        def __len__(self):
            return 600

        def __getitem__(self, i):
            return make_sample(np.zeros((8, 8, 3), np.uint8), [[1, 1, 4, 4]], [1], {"index": i})

    class Model(torch.nn.Module):
        def forward(self, images):
            return [{"boxes": torch.tensor([[1.0, 1.0, 4.0, 4.0]]), "scores": torch.tensor([0.9]),
                     "labels": torch.tensor([1])} for _ in images]

    loader = DataLoader(DS(), batch_size=4, num_workers=2, collate_fn=collate)
    print("map50", evaluate_loader(Model(), loader, "cpu", 0.5)["map50"])
''')


def test_evaluate_loader_releases_worker_file_handles():
    out = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, cwd=ROOT, timeout=300)
    assert out.returncode == 0, out.stderr[-1500:]
