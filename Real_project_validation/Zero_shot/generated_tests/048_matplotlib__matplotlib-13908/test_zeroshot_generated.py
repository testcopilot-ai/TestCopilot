import numpy as np
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pytest


def test_minor_ticklabels_at_major_positions():
    """
    Test that minor ticklabels are not missing at positions of major ticks.
    This was a bug where minor ticklabels at the same positions as major ticks
    were being filtered out incorrectly.
    """
    t = np.arange("2018-11-03", "2018-11-06", dtype="datetime64")
    x = np.ones(len(t))

    fig, ax = plt.subplots()
    ax.plot(t, x)

    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('\n%a'))

    ax.xaxis.set_minor_locator(mdates.HourLocator((0, 6, 12, 18)))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))

    # Force a draw to trigger _update_ticks
    fig.canvas.draw()

    # Get the minor tick labels
    minor_labels = ax.xaxis.get_minorticklabels()
    minor_label_texts = [label.get_text() for label in minor_labels]

    # Check that we have the expected number of minor tick labels
    # There should be 6 minor ticks (0,6,12,18 for each of 3 days, but
    # the first and last day are partially outside the view interval)
    # Actually with the bug, the 00:00 labels at major tick positions were missing
    # so we should have at least the 00:00 labels present
    assert len(minor_label_texts) > 0, "No minor tick labels found"

    # Check that '00:00' labels are present (these were the ones missing)
    assert '00:00' in minor_label_texts, (
        "Minor tick label '00:00' is missing at major tick position"
    )

    # Check that all expected hour labels are present
    expected_hours = {'00:00', '06:00', '12:00', '18:00'}
    found_hours = set(minor_label_texts)
    assert expected_hours.issubset(found_hours), (
        f"Missing expected minor tick labels. "
        f"Expected at least {expected_hours}, got {found_hours}"
    )


def test_minor_ticklabels_not_filtered_at_major_positions():
    """
    Test that the remove_overlapping_locs property works correctly
    and that by default minor ticklabels at major positions are kept.
    """
    t = np.arange("2018-11-03", "2018-11-06", dtype="datetime64")
    x = np.ones(len(t))

    fig, ax = plt.subplots()
    ax.plot(t, x)

    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('\n%a'))

    ax.xaxis.set_minor_locator(mdates.HourLocator((0, 6, 12, 18)))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))

    # Check that the default is True (remove overlapping locs)
    assert ax.xaxis.remove_overlapping_locs is True

    # Get minor tick locations
    minor_locs = ax.xaxis.get_minorticklocs()

    # Get major tick locations
    major_locs = ax.xaxis.get_majorticklocs()

    # Check that minor tick locations include positions that coincide with major ticks
    # (e.g., midnight positions which are also day boundaries)
    for major_loc in major_locs:
        # Check if any minor loc is close to this major loc
        close_minor = any(
            np.isclose(minor_loc, major_loc, atol=1e-5)
            for minor_loc in minor_locs
        )
        # With the bug, these were being removed; after fix they should be present
        assert close_minor, (
            f"No minor tick at major tick position {major_loc}"
        )


def test_remove_overlapping_locs_property():
    """
    Test that the remove_overlapping_locs property can be set and retrieved
    and that it affects the filtering behavior.
    """
    t = np.arange("2018-11-03", "2018-11-06", dtype="datetime64")
    x = np.ones(len(t))

    fig, ax = plt.subplots()
    ax.plot(t, x)

    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('\n%a'))

    ax.xaxis.set_minor_locator(mdates.HourLocator((0, 6, 12, 18)))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))

    # Test getter/setter
    assert ax.xaxis.get_remove_overlapping_locs() is True
    ax.xaxis.set_remove_overlapping_locs(False)
    assert ax.xaxis.get_remove_overlapping_locs() is False
    assert ax.xaxis.remove_overlapping_locs is False

    # With remove_overlapping_locs=False, we should get more minor ticks
    # (including those at major positions)
    minor_locs_no_filter = ax.xaxis.get_minorticklocs()
    assert len(minor_locs_no_filter) > 0

    # Now set it back to True
    ax.xaxis.remove_overlapping_locs = True
    assert ax.xaxis.get_remove_overlapping_locs() is True

    # With remove_overlapping_locs=True, we should still get minor ticks
    # at major positions (this is the fix)
    minor_locs_filtered = ax.xaxis.get_minorticklocs()
    assert len(minor_locs_filtered) > 0

    # The number of minor ticks should be the same or less with filtering
    # but should not be zero
    assert len(minor_locs_filtered) <= len(minor_locs_no_filter)
    assert len(minor_locs_filtered) > 0


def test_minor_tick_visibility_after_draw():
    """
    Test that after drawing, the correct number of minor ticks are visible,
    including those at major tick positions.
    """
    t = np.arange("2018-11-03", "2018-11-06", dtype="datetime64")
    x = np.ones(len(t))

    fig, ax = plt.subplots()
    ax.plot(t, x)

    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('\n%a'))

    ax.xaxis.set_minor_locator(mdates.HourLocator((0, 6, 12, 18)))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))

    # Force a draw
    fig.canvas.draw()

    # Count visible minor ticks
    visible_minor_ticks = sum(
        tick.get_visible() for tick in ax.xaxis.minorTicks
    )

    # There should be visible minor ticks (including at major positions)
    assert visible_minor_ticks > 0, "No visible minor ticks after draw"

    # The number of visible minor ticks should match the number of minor tick labels
    assert visible_minor_ticks == len(ax.xaxis.get_minorticklabels()), (
        f"Number of visible minor ticks ({visible_minor_ticks}) does not match "
        f"number of minor tick labels ({len(ax.xaxis.get_minorticklabels())})"
    )