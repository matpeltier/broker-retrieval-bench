import random

from broker_retrieval_bench import paths, rng
from broker_retrieval_bench.models import SourceSystem


def test_make_rng_is_deterministic():
    a = rng.make_rng(42)
    b = rng.make_rng(42)
    assert [a.randint(0, 1000) for _ in range(20)] == [b.randint(0, 1000) for _ in range(20)]


def test_paths_layout():
    assert paths.WORKSPACE_DIR == "synthetic_workspace"
    assert paths.MANIFEST_PATH == "manifests/workspace_manifest.yaml"
    assert paths.source_dir(SourceSystem.GMAIL) == "synthetic_workspace/gmail"
    assert paths.source_dir(SourceSystem.CARRIER_PORTAL) == "synthetic_workspace/carrier_portal"
    assert paths.client_folder("client_acme") == "synthetic_workspace/drive/clients/acme"
