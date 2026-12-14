"""Integrated codec tests on synthetic images (Phase 7 gates 8-9). Short CPU training only."""
import numpy as np
import pytest
import torch

from p3.aead import AuthenticationError, Sealer
from p3.codec import LearnedCodec, Packager
from p3.config import Config
from p3.data import synthetic_dataset
from p3.train import Trainer

torch.set_num_threads(2)


@pytest.fixture(scope="module", params=[("A", 1, True), ("A", 3, True), ("B", 1, True), ("B", 1, False)])
def trained(request, tmp_path_factory):
    arch, C, lat = request.param
    cfg = Config(name="t", arch=arch, dataset="octmnist" if C == 1 else "dermamnist", use_latent=lat,
                 warmup_epochs=1, rate_epochs=1, adv_epochs=1, eval_every=1, batch=32,
                 val_bytes_subset=8, calib_images=64)
    data = synthetic_dataset(C, 96, 16, 12, seed=C)
    tr = Trainer(cfg, data, tmp_path_factory.mktemp("run"), device="cpu", log=lambda s: None)
    tr.fit()
    return tr.freeze(), data


def test_encrypted_exact_roundtrip(trained):
    art, data = trained
    codec = LearnedCodec(art, digest=True)
    pk = Packager(Sealer(), True, (1, 2, 3), True)
    for img in data["test"][0]:
        pt, _ = codec.encode(img)
        _, pt2 = pk.unpack(pk.pack("arch_a", pt, *img.shape, art.model_id()), art.model_id())
        assert np.array_equal(codec.decode(pt2), img)


def test_batched_equals_single(trained):
    art, data = trained
    codec = LearnedCodec(art)
    x = data["test"][0]
    batch = codec.encode_batch(x, batch=5)
    single = [codec.encode(im)[0] for im in x]
    assert batch == single
    assert all(np.array_equal(a, b) for a, b in zip(codec.decode_batch(batch, batch=5), x))


def test_integer_engines_agree(trained):
    art, data = trained
    rng = np.random.default_rng(0)
    z = None if art.latent_shape is None else torch.from_numpy(2 * rng.integers(0, 256, (6,) + art.latent_shape) - 255)
    c = None if art.arch == "A" else torch.from_numpy(2 * rng.integers(0, 256, (6, art.C, 32, 32)) - 255)
    a = art.int_decoder.run_torch(z, c).numpy()
    b = art.int_decoder.run_numpy(None if z is None else z.numpy(), None if c is None else c.numpy())
    assert np.array_equal(a, b)
    assert max(art.int_decoder.bound_report.values()) < 2 ** 52


def test_model_mismatch_and_tamper_rejected(trained):
    art, data = trained
    codec = LearnedCodec(art)
    pk = Packager(Sealer(), True)
    img = data["test"][0][0]
    pkg = pk.pack("arch_a", codec.encode(img)[0], *img.shape, art.model_id())
    with pytest.raises(ValueError):
        pk.unpack(pkg, expected_model_id=b"zzzz")
    bad = bytearray(pkg); bad[30] ^= 1
    with pytest.raises(AuthenticationError):
        pk.unpack(bytes(bad))


def test_artifact_save_load(trained, tmp_path):
    from p3.codec import Artifact
    from p3.models import Encoder
    art, data = trained
    p = tmp_path / "a.pt"
    art.save(p)
    enc = None
    if art.encoder is not None:
        enc = Encoder(4 * art.C, (16, 32, 32), 8, 2)
    art2 = Artifact.load(p, enc)
    assert art2.model_id() == art.model_id()
    codec1, codec2 = LearnedCodec(art), LearnedCodec(art2)
    img = data["test"][0][1]
    pt = codec1.encode(img)[0]
    assert np.array_equal(codec2.decode(pt), img)


def test_resume_finished_and_interrupted_run(tmp_path):
    """A finished run reopens without retraining; an interrupted run continues from latest.pt."""
    cfg = Config(name="r", dataset="octmnist", warmup_epochs=1, rate_epochs=1, adv_epochs=1, eval_every=1,
                 batch=32, val_bytes_subset=4, calib_images=32)
    data = synthetic_dataset(1, 64, 8, 4, seed=3)
    short = cfg.replace(adv_epochs=0)                       # stop after 2 of 3 epochs
    t1 = Trainer(short, data, tmp_path, device="cpu", log=lambda s: None)
    t1.fit()
    t2 = Trainer(cfg, data, tmp_path, device="cpu", log=lambda s: None)
    assert t2.epoch == 2
    t2.fit()
    t3 = Trainer(cfg, data, tmp_path, device="cpu", log=lambda s: None)   # finished: reopen only
    assert t3.epoch == 3 and len(t3.history) == 3
