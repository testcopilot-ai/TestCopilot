import numpy as np
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.testing.decorators import check_figures_equal


def test_remove_overlapping_locs_default():
    """
    Test that by default (remove_overlapping_locs=True), minor tick locations
    that coincide with major tick locations are removed.
    """
    t = np.arange("2018-11-03", "2018-11-06", dtype="datetime64")
    x = np.ones(len(t))

    fig, ax = plt.subplots()
    ax.plot(t, x)

    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('\n%a'))

    ax.xaxis.set_minor_locator(mdates.HourLocator((0, 6, 12, 18)))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))

    # Check that the default value of remove_overlapping_locs is True
    assert ax.xaxis.remove_overlapping_locs == True

    # Get minor tick locations
    minor_locs = ax.xaxis.get_minorticklocs()

    # Major tick locations (days at midnight)
    major_locs = ax.xaxis.get_majorticklocs()

    # Check that no minor tick location coincides with a major tick location
    for mloc in major_locs:
        for sloc in minor_locs:
            assert not np.isclose(mdates.num2date(mloc), mdates.num2date(sloc)), \
                f"Minor tick at {mdates.num2date(sloc)} coincides with major tick at {mdates.num2date(mloc)}"


def test_remove_overlapping_locs_false():
    """
    Test that when remove_overlapping_locs=False, all minor tick locations
    are returned, including those that coincide with major tick locations.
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

    # Get minor tick locations
    minor_locs = ax.xaxis.get_minorticklocs()

    # Major tick locations (days at midnight)
    major_locs = ax.xaxis.get_majorticklocs()

    # Check that minor tick locations include those that coincide with major ticks
    # There should be 3 major ticks (one per day) and 9 minor ticks (3 per day * 3 days)
    # The minor ticks at midnight (0:00) should coincide with major ticks
    assert len(minor_locs) == 9, f"Expected 9 minor tick locations, got {len(minor_locs)}"

    # Verify that at least one minor tick coincides with a major tick
    found_overlap = False
    for mloc in major_locs:
        for sloc in minor_locs:
            if np.isclose(mdates.num2date(mloc), mdates.num2date(sloc)):
                found_overlap = True
                break
        if found_overlap:
            break
    assert found_overlap, "No overlapping minor tick found when remove_overlapping_locs=False"


def test_remove_overlapping_locs_property_accessors():
    """
    Test that the getter, setter, and property for remove_overlapping_locs
    work correctly and consistently.
    """
    t = np.arange("2018-11-03", "2018-11-06", dtype="datetime64")
    x = np.ones(len(t))

    fig, ax = plt.subplots()
    ax.plot(t, x)

    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('\n%a'))

    ax.xaxis.set_minor_locator(mdates.HourLocator((0, 6, 12, 18)))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))

    # Test getter/setter consistency
    current = ax.xaxis.remove_overlapping_locs
    assert current == ax.xaxis.get_remove_overlapping_locs(), \
        "Property and getter return different values"

    # Test set via plt.setp
    plt.setp(ax.xaxis, remove_overlapping_locs=not current)
    new = ax.xaxis.remove_overlapping_locs
    assert new == (not current), \
        "Setting via plt.setp did not change the property correctly"

    # Reset to original
    ax.xaxis.remove_overlapping_locs = current
    assert ax.xaxis.remove_overlapping_locs == current, \
        "Property did not reset correctly"


def test_remove_overlapping_locs_extra_ticks():
    """
    Test that when remove_overlapping_locs=True and extra ticks are requested,
    only the non-overlapping minor ticks are visible after drawing.
    """
    t = np.arange("2018-11-03", "2018-11-06", dtype="datetime64")
    x = np.ones(len(t))

    fig, ax = plt.subplots()
    ax.plot(t, x)

    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('\n%a'))

    ax.xaxis.set_minor_locator(mdates.HourLocator((0, 6, 12, 18)))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))

    # Force extra ticks
    ax.xaxis.get_minor_ticks(15)

    # Draw the figure
    fig.canvas.draw()

    # Count visible minor ticks
    visible_minor_ticks = sum(t.get_visible() for t in ax.xaxis.minorTicks)

    # With remove_overlapping_locs=True, we expect 6 visible minor ticks
    # (3 days * 2 non-midnight ticks per day = 6)
    assert visible_minor_ticks == 6, \
        f"Expected 6 visible minor ticks, got {visible_minor_ticks}"


def test_remove_overlapping_locs_false_extra_ticks():
    """
    Test that when remove_overlapping_locs=False and extra ticks are requested,
    all minor ticks are visible after drawing.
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

    # Force extra ticks
    ax.xaxis.get_minor_ticks(15)

    # Draw the figure
    fig.canvas.draw()

    # Count visible minor ticks
    visible_minor_ticks = sum(t.get_visible() for t in ax.xaxis.minorTicks)

    # With remove_overlapping_locs=False, we expect 9 visible minor ticks
    # (3 days * 3 ticks per day = 9)
    assert visible_minor_ticks == 9, \
        f"Expected 9 visible minor ticks, got {visible_minor_ticks}"


def test_remove_overlapping_locs_label_count():
    """
    Test that the number of minor tick labels matches the number of
    non-overlapping minor tick locations when remove_overlapping_locs=True.
    """
    t = np.arange("2018-11-03", "2018-11-06", dtype="datetime64")
    x = np.ones(len(t))

    fig, ax = plt.subplots()
    ax.plot(t, x)

    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('\n%a'))

    ax.xaxis.set_minor_locator(mdates.HourLocator((0, 6, 12, 18)))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))

    # Get minor tick locations (filtered by default)
    minor_locs = ax.xaxis.get_minorticklocs()

    # Get minor tick labels
    minor_labels = ax.xaxis.get_minorticklabels()

    # The number of labels should equal the number of non-overlapping locations
    assert len(minor_labels) == len(minor_locs), \
        f"Number of minor tick labels ({len(minor_labels)}) does not match " \
        f"number of minor tick locations ({len(minor_locs)})"