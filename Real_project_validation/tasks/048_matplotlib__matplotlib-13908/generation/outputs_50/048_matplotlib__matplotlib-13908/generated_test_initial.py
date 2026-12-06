import numpy as np
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.testing.decorators import check_figures_equal


def test_minor_ticklabels_at_major_positions():
    """
    Test that minor tick labels at positions of major ticks are visible.
    Regression test for issue where minor ticklabels were missing at major tick positions.
    """
    t = np.arange("2018-11-03", "2018-11-06", dtype="datetime64")
    x = np.ones(len(t))

    fig, ax = plt.subplots()
    ax.plot(t, x)

    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('\n%a'))

    ax.xaxis.set_minor_locator(mdates.HourLocator((0, 6, 12, 18)))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))

    # Force a draw to update ticks
    fig.canvas.draw()

    # Get all minor tick labels
    minor_labels = ax.xaxis.get_minorticklabels()
    minor_label_texts = [label.get_text() for label in minor_labels]

    # Check that '00:00' labels are present (they should be at major tick positions)
    assert '00:00' in minor_label_texts, (
        "Minor tick label '00:00' is missing at major tick position"
    )

    # Check that we have all expected minor tick labels
    # For 3 days with 4 hourly ticks per day (0,6,12,18), we expect 12 labels
    # (including those at major positions)
    assert len(minor_label_texts) == 12, (
        f"Expected 12 minor tick labels, got {len(minor_label_texts)}"
    )


def test_remove_overlapping_locs_false():
    """
    Test that when remove_overlapping_locs is False, all minor tick locations
    including those overlapping with major ticks are retained.
    """
    t = np.arange("2018-11-03", "2018-11-06", dtype="datetime64")
    x = np.ones(len(t))

    fig, ax = plt.subplots()
    ax.plot(t, x)

    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('\n%a'))

    ax.xaxis.set_minor_locator(mdates.HourLocator((0, 6, 12, 18)))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))

    # Set remove_overlapping_locs to False
    ax.xaxis.remove_overlapping_locs = False

    # Check that get_minorticklocs returns all 9 locations (3 days * 4 hours - 3 overlapping = 9)
    minor_locs = ax.xaxis.get_minorticklocs()
    assert len(minor_locs) == 9, (
        f"Expected 9 minor tick locations with remove_overlapping_locs=False, "
        f"got {len(minor_locs)}"
    )

    # Check that get_minor_ticks returns the correct number
    minor_ticks = ax.xaxis.get_minor_ticks()
    assert len(minor_ticks) == 9, (
        f"Expected 9 minor ticks with remove_overlapping_locs=False, "
        f"got {len(minor_ticks)}"
    )

    # Check that get_minorticklabels returns the correct number
    minor_labels = ax.xaxis.get_minorticklabels()
    assert len(minor_labels) == 9, (
        f"Expected 9 minor tick labels with remove_overlapping_locs=False, "
        f"got {len(minor_labels)}"
    )

    # Check that get_minorticklines returns twice the number of locations
    minor_lines = ax.xaxis.get_minorticklines()
    assert len(minor_lines) == 18, (
        f"Expected 18 minor tick lines with remove_overlapping_locs=False, "
        f"got {len(minor_lines)}"
    )


def test_remove_overlapping_locs_true():
    """
    Test that when remove_overlapping_locs is True (default), minor tick locations
    that overlap with major ticks are removed.
    """
    t = np.arange("2018-11-03", "2018-11-06", dtype="datetime64")
    x = np.ones(len(t))

    fig, ax = plt.subplots()
    ax.plot(t, x)

    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('\n%a'))

    ax.xaxis.set_minor_locator(mdates.HourLocator((0, 6, 12, 18)))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))

    # Set remove_overlapping_locs to True (default behavior)
    ax.xaxis.remove_overlapping_locs = True

    # Check that get_minorticklocs returns 6 locations (9 total - 3 overlapping = 6)
    minor_locs = ax.xaxis.get_minorticklocs()
    assert len(minor_locs) == 6, (
        f"Expected 6 minor tick locations with remove_overlapping_locs=True, "
        f"got {len(minor_locs)}"
    )

    # Check that get_minor_ticks returns the correct number
    minor_ticks = ax.xaxis.get_minor_ticks()
    assert len(minor_ticks) == 6, (
        f"Expected 6 minor ticks with remove_overlapping_locs=True, "
        f"got {len(minor_ticks)}"
    )

    # Check that get_minorticklabels returns the correct number
    minor_labels = ax.xaxis.get_minorticklabels()
    assert len(minor_labels) == 6, (
        f"Expected 6 minor tick labels with remove_overlapping_locs=True, "
        f"got {len(minor_labels)}"
    )

    # Check that get_minorticklines returns twice the number of locations
    minor_lines = ax.xaxis.get_minorticklines()
    assert len(minor_lines) == 12, (
        f"Expected 12 minor tick lines with remove_overlapping_locs=True, "
        f"got {len(minor_lines)}"
    )


def test_remove_overlapping_locs_property():
    """
    Test that the remove_overlapping_locs property getter/setter works correctly.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    
    # Test default value
    assert ax.xaxis.remove_overlapping_locs == True, (
        "Default value of remove_overlapping_locs should be True"
    )
    
    # Test getter
    assert ax.xaxis.get_remove_overlapping_locs() == True, (
        "get_remove_overlapping_locs() should return True by default"
    )
    
    # Test setter
    ax.xaxis.set_remove_overlapping_locs(False)
    assert ax.xaxis.remove_overlapping_locs == False, (
        "remove_overlapping_locs should be False after setting"
    )
    assert ax.xaxis.get_remove_overlapping_locs() == False, (
        "get_remove_overlapping_locs() should return False after setting"
    )
    
    # Test property set via attribute
    ax.xaxis.remove_overlapping_locs = True
    assert ax.xaxis.remove_overlapping_locs == True, (
        "remove_overlapping_locs should be True after setting via attribute"
    )
    assert ax.xaxis.get_remove_overlapping_locs() == True, (
        "get_remove_overlapping_locs() should return True after setting via attribute"
    )