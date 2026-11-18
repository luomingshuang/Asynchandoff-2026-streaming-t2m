import numpy as np
import pytest
import torch
from asynchandoff.connector import Connector
from asynchandoff.reference import activate
from asynchandoff.scheduling import ReservationPolicy
from asynchandoff.evaluate import retrieval, kinematics


def native(batch=2, frames=80):
    x = torch.zeros(batch, frames, 263)
    x[..., 3] = 1.0
    xyz = torch.zeros(21, 3)
    # A nondegenerate synthetic skeleton; this is a unit-test fixture, not motion evidence.
    for i in range(21):
        xyz[i] = torch.tensor(
            [0.1 * ((i % 3) - 1), 0.1 + 0.04 * i, 0.03 * ((i % 5) - 2)]
        )
    x[..., 4:67] = xyz.flatten()
    x[..., 67:193] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).repeat(21)
    x[..., 1] = 0.01
    return x


@pytest.mark.parametrize("variant", ["base", "jerk-aware"])
def test_public_core_matches_reference(variant):
    activate()
    if variant == "base":
        from research_v196_semantic_connector.model import Connector as Ref

        Public = Connector
    else:
        from research_v248_jerk_connector.model import Connector as Ref
        from asynchandoff.jerk_connector import Connector as Public
    torch.manual_seed(13)
    r = Ref(torch.zeros(263), torch.ones(263))
    m = Public(torch.zeros(263), torch.ones(263))
    with torch.no_grad():
        r.out.weight.normal_(0, 0.01)
        r.out.bias.normal_(0, 0.01)
    m.load_state_dict(r.state_dict())
    h = native(frames=13)
    s = native()
    h0 = h.clone()
    s0 = s.clone()
    for k in [4, 8, 32]:
        got = m(h, s, k)
        expected = r(h, s, k)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
        assert got.shape == (2, k, 263) and torch.isfinite(got).all()
    assert torch.equal(h, h0) and torch.equal(s, s0)
    assert sum(p.numel() for p in m.parameters()) == 189188


def test_gradients_and_target_bypass():
    m = Connector(torch.zeros(263), torch.ones(263))
    h = native(frames=13)
    s = native()
    b = m(h, s, 8)
    assert torch.equal(torch.cat([b, s], 1)[:, 8:], s)
    b.square().mean().backward()
    assert m.out.weight.grad is not None and torch.isfinite(m.out.weight.grad).all()
    assert m.out.weight.grad.abs().sum() > 0


def test_bad_history_rejected():
    with pytest.raises(ValueError):
        Connector(torch.zeros(263), torch.ones(263))(native(frames=12), native(), 8)


def test_causal_reservation():
    p = ReservationPolicy()
    assert p.frames() == 6
    p.observe(0.5)
    assert p.frames() == 12
    for _ in range(32):
        p.observe(0.0)
    assert p.frames() == 4 and len(p.history) == 32
    with pytest.raises(ValueError):
        p.observe(float("nan"))


def test_retrieval_preserves_incomplete_count():
    x = np.eye(33)
    r = retrieval(x, x)
    assert (
        r["RTop1"] == 1
        and r["N_retrieval"] == 32
        and r["N_outside_complete_pools"] == 1
    )


def test_missing_contact_is_not_zero_slide():
    j = np.zeros((8, 22, 3))
    j[..., 1] = 2
    r = kinematics(j)
    assert r["slide_m_s"] is None and r["slide_valid_pairs"] == 0
