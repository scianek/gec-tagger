from __future__ import annotations

import pytest

from gec_tagger.training import _resume_position, _steps_per_epoch


def test_mid_epoch_save_resumes_in_the_same_epoch():
    # 8 batches with accumulation 3 step on batches 3 and 6, so the epoch has
    # 2 steps and a checkpoint after the first one must skip 3 batches.
    assert _resume_position(
        n_batches=8, grad_accumulation=3, saved_epoch=0, saved_step=1
    ) == (0, 3)


def test_epoch_end_save_starts_the_next_epoch():
    # 2 steps finish this epoch. A rounded-up 3 would read this as mid-epoch
    # and skip 6 batches into the next one.
    assert _resume_position(
        n_batches=8, grad_accumulation=3, saved_epoch=0, saved_step=2
    ) == (1, 0)


def test_steps_per_epoch_is_the_floor_the_loop_takes():
    # 8 batches with accumulation 3 step on batches 3 and 6. The last two
    # batches never reach the optimizer, so the epoch has 2 steps, not 3.
    assert _steps_per_epoch(8, 3) == 2
    assert _steps_per_epoch(9, 3) == 3


def test_steps_per_epoch_never_reaches_zero():
    # A bar and a one-step schedule are better than dividing by zero when a
    # corpus is shorter than one accumulation group.
    assert _steps_per_epoch(2, 4) == 1


def test_epoch_boundaries_with_a_full_accumulation_group():
    # 10 batches with accumulation 2 make 5 steps per epoch.
    assert _resume_position(
        n_batches=10, grad_accumulation=2, saved_epoch=1, saved_step=5
    ) == (2, 0)
    assert _resume_position(
        n_batches=10, grad_accumulation=2, saved_epoch=2, saved_step=6
    ) == (2, 2)


def test_step_zero_stays_in_the_first_epoch():
    assert _resume_position(
        n_batches=10, grad_accumulation=2, saved_epoch=0, saved_step=0
    ) == (0, 0)


def test_fewer_batches_than_accumulation_still_has_one_step():
    assert _resume_position(
        n_batches=2, grad_accumulation=4, saved_epoch=0, saved_step=1
    ) == (1, 0)


@pytest.mark.parametrize("grad_accumulation", [1, 2, 3, 4, 8])
def test_skip_lands_on_a_group_boundary_inside_the_epoch(grad_accumulation):
    n_batches = 8
    epoch_steps = max(n_batches // grad_accumulation, 1)

    for saved_epoch in range(3):
        for saved_step in range(
            saved_epoch * epoch_steps, (saved_epoch + 1) * epoch_steps + 1
        ):
            start_epoch, batches_to_skip = _resume_position(
                n_batches=n_batches,
                grad_accumulation=grad_accumulation,
                saved_epoch=saved_epoch,
                saved_step=saved_step,
            )

            assert batches_to_skip % grad_accumulation == 0
            assert 0 <= batches_to_skip < n_batches
            assert start_epoch in (saved_epoch, saved_epoch + 1)
            # A mid-epoch resume never starts before the epoch it saved in.
            assert start_epoch >= saved_epoch
