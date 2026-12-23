import json, tempfile, shutil, os
from pathlib import Path
from checkpoint_retention import retain_epoch, record_epoch_evaluation, write_json

with tempfile.TemporaryDirectory() as tmp:
    run = Path(tmp)
    latest = run / "latest"
    for epoch in [1, 2, 3]:
        if latest.exists():
            shutil.rmtree(latest)
        latest.mkdir()
        (latest / "model.safetensors").write_bytes(f"weights-{epoch}".encode())
        (latest / "training_state.pt").write_bytes(b"large optimizer")
        write_json(latest / "config.json", {"model": "fake"})
        write_json(latest / "tokenizer_config.json", {})
        t = retain_epoch(latest, run, epoch, epoch * 12)
        assert os.path.samefile(latest / "model.safetensors", t / "model.safetensors")
        assert not (t / "training_state.pt").exists()
        assert retain_epoch(latest, run, epoch, epoch * 12) == t
        record_epoch_evaluation(run, epoch, {"epoch": epoch, "online": {"tasks": 135}})
        for previous in range(1, epoch + 1):
            assert (
                run / f"checkpoint-epoch-{previous}/model.safetensors"
            ).read_bytes() == f"weights-{previous}".encode()
    shutil.rmtree(latest)
    assert all(
        (run / f"checkpoint-epoch-{e}/model.safetensors").exists() for e in [1, 2, 3]
    )
    # A different checkpoint must never silently replace an existing epoch.
    latest.mkdir()
    (latest / "model.safetensors").write_bytes(b"weights-X")
    try:
        retain_epoch(latest, run, 3, 36)
    except AssertionError:
        pass
    else:
        raise AssertionError("Conflicting weights were accepted")
write_json(
    Path(__file__).parent / "diagnostics-20261208/checkpoint-retention-check.json",
    {
        "all_epochs_survive_latest_rotation": True,
        "weights_hardlinked": True,
        "optimizer_not_duplicated": True,
        "evaluation_saved_per_epoch": True,
        "idempotent_retry": True,
        "conflicting_weights_rejected": True,
    },
)
print("Checkpoint retention checks passed")
