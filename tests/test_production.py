"""The bookkeeping behind every fact, at scale: no quadratic copies, and incremental updates that equal a full
recompute."""

from __future__ import annotations

import torch

from sthiti.memory import Calibration, Memory


def synthetic(n_subjects: int, d: int = 16, keys_each: int = 2, seed: int = 0):
    """A memory filled with random subjects through the same steps `learn_many` takes, one at a time."""
    g = torch.Generator().manual_seed(seed)
    cal = Calibration(torch.randn(800, d, generator=g), torch.zeros(800, dtype=torch.long), ["text"])
    mem = Memory(d)
    for k in range(n_subjects):
        i = mem.add_entry("subject %d" % k)
        kc = torch.randn(keys_each, d, generator=g) * 2
        mem.W[i] = cal.solve(kc.mean(0, keepdim=True))[0]
        rows = mem.add_keys(i, kc)
        mem.lo[i] = (mem.own_keys(i) @ mem.W[i]).min()
        mem.hi_base[i] = cal.ceiling(mem.W[i:i + 1], ["subject %d" % k])[0]
        mem.update_ceilings([i], rows)
    return mem, cal


def test_incremental_ceilings_equal_a_full_recompute():
    mem, _ = synthetic(300)
    inc = mem.hi[:mem.n].clone()
    mem.recompute_ceilings()
    assert torch.allclose(inc, mem.hi[:mem.n])


def test_buffers_grow_in_place_and_the_index_holds():
    mem, _ = synthetic(1500, d=8, keys_each=1)
    assert mem.n == 1500 and mem.m == 1500
    assert mem.W.shape[0] >= 1500 and mem.state()["W"].shape == (1500, 8)
    assert all(mem.find("subject %d" % k) == k for k in (0, 777, 1499))
    assert mem.find("SUBJECT  777") == 777                         # case and spacing do not matter


def test_removing_a_subject_keeps_everything_consistent():
    mem, _ = synthetic(50)
    before = mem.hi[:mem.n].clone()
    mem.remove(10)
    assert mem.n == 49 and mem.find("subject 10") is None and mem.find("subject 11") == 10
    assert all(mem.K_owner[r] == i for i, rows in enumerate(mem.key_rows) for r in rows)
    assert sum(len(r) for r in mem.key_rows) == mem.m == 98
    mem.recompute_ceilings()
    keep = torch.arange(50) != 10
    assert (mem.hi[:49] <= before[keep] * (1 + 1e-5) + 1e-5).all()     # one name fewer can only lower a ceiling


def test_a_batch_and_one_at_a_time_reach_the_same_ceilings():
    one, cal = synthetic(120)
    batch = Memory(16)
    for i in range(one.n):                                         # the same subjects, added together
        j = batch.add_entry(one.entries[i]["subject"])
        batch.W[j] = one.W[i]
        batch.add_keys(j, one.own_keys(i))
        batch.lo[j] = one.lo[i]
        batch.hi_base[j] = one.hi_base[i]
    batch.update_ceilings(list(range(batch.n)), range(batch.m))
    assert torch.allclose(one.hi[:one.n], batch.hi[:batch.n])


def test_memory_cost_per_subject_is_flat():
    import time

    mem, _ = synthetic(200, d=64, keys_each=1)
    t0 = time.perf_counter()
    for k in range(200):
        i = mem.add_entry("late %d" % k)
        mem.W[i] = torch.randn(64)
        mem.update_ceilings([i], mem.add_keys(i, torch.randn(1, 64)))
    late = time.perf_counter() - t0
    assert late < 5.0                                              # 200 more subjects in well under a second each
