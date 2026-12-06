import numpy as np
import matplotlib.dates as mdates
import matplotlib.pyplot as plt


def test_remove_overlap_default():
    """Test that with default remove_overlapping_locs=True, overlapping minor
    tick labels are removed, leaving only non-overlapping ones."""
    t = np.arange("2018-11-03", "2018-11-06", dtype="datetime64")
    x = np.ones(len(t))

    fig, ax = plt.subplots()
    ax.plot(t, x)

    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('\n%a'))

    ax.xaxis.set_minor_locator(mdates.HourLocator((0, 6, 12, 18)))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))
    # force there to be extra ticks
    ax.xaxis.get_minor_ticks(15)

    # check that getter/setter exists
    current = ax.xaxis.remove_overlapping_locs
    assert (current == ax.xaxis.get_remove_overlapping_locs())
    plt.setp(ax.xaxis, remove_overlapping_locs=current)
    new = ax.xaxis.remove_overlapping_locs
    assert (new == ax.xaxis.remove_overlapping_locs)

    # check that the accessors filter correctly
    # this is the method that does the actual filtering
    assert len(ax.xaxis.get_minorticklocs()) == 6
    # these three are derivative
    assert len(ax.xaxis.get_minor_ticks()) == 6
    assert len(ax.xaxis.get_minorticklabels()) == 6
    assert len(ax.xaxis.get_minorticklines()) == 12

    # force a draw to call _update_ticks under the hood
    fig.canvas.draw()
    # check that the correct number of ticks report themselves as visible
    # After draw, _update_ticks hides extra tick instances, so only 6 should be visible
    assert sum(t.get_visible() for t in ax.xaxis.minorTicks) == 6


def test_remove_overlap_false():
    """Test that with remove_overlapping_locs=False, all minor tick labels
    (including overlapping ones) are displayed."""
    t = np.arange("2018-11-03", "2018-11-06", dtype="datetime64")
    x = np.ones(len(t))

    fig, ax = plt.subplots()
    ax.plot(t, x)

    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('\n%a'))

    ax.xaxis.set_minor_locator(mdates.HourLocator((0, 6, 12, 18)))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter('%H:%M'))
    # force there to be extra ticks
    ax.xaxis.get_minor_ticks(15)
    ax.xaxis.remove_overlapping_locs = False

    # check that getter/setter exists
    current = ax.xaxis.remove_overlapping_locs
    assert (current == ax.xaxis.get_remove_overlapping_locs())
    plt.setp(ax.xaxis, remove_overlapping_locs=current)
    new = ax.xaxis.remove_overlapping_locs
    assert (new == ax.xaxis.remove_overlapping_locs)

    # check that the accessors filter correctly
    # this is the method that does the actual filtering
    assert len(ax.xaxis.get_minorticklocs()) == 9
    # these three are derivative
    assert len(ax.xaxis.get_minor_ticks()) == 9
    assert len(ax.xaxis.get_minorticklabels()) == 9
    assert len(ax.xaxis.get_minorticklines()) == 18

    # force a draw to call _update_ticks under the hood
    fig.canvas.draw()
    # check that the correct number of ticks report themselves as visible
    # After draw, _update_ticks hides extra tick instances, so only 9 should be visible
    assert sum(t.get_visible() for t in ax.xaxis.minorTicks) == 9