import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from spc import drop_bad_sensors, imr_limits, load_secom


st.set_page_config(page_title="SECOM SPC Dashboard", layout="wide")
st.title("SECOM process monitoring")
st.caption("Explore historical sensor readings with an I-MR control chart.")


@st.cache_data
def load_dataset():
    return load_secom()


X, labels = load_dataset()
X = drop_bad_sensors(X)

if len(X) < 3:
    st.error("At least three samples are required to create a baseline and monitor data.")
    st.stop()

st.sidebar.header("Dashboard controls")
sensor_column = st.sidebar.selectbox(
    "Sensor",
    options=list(X.columns),
    format_func=lambda column: f"Sensor {column}",
)
baseline_percent = st.sidebar.slider(
    "Baseline portion (%)",
    min_value=10,
    max_value=80,
    value=70,
    help="The first part of the timeline estimates the control limits.",
)
baseline_size = max(2, int(len(X) * baseline_percent / 100))
visible_count = st.sidebar.slider(
    "Samples shown",
    min_value=baseline_size,
    max_value=len(X),
    value=len(X),
    help="Move this slider to reveal the historical data progressively.",
)

sensor = pd.to_numeric(X[sensor_column], errors="coerce").reset_index(drop=True)
timestamps = labels["timestamp"].reset_index(drop=True)
product_labels = labels["label"].reset_index(drop=True)
limits = imr_limits(sensor.iloc[:baseline_size])
moving_ranges = sensor.diff().abs()
sample_numbers = pd.Series(range(len(sensor)))
monitoring = sample_numbers >= baseline_size

individual_alarm = (
    (sensor < limits["lcl"]) | (sensor > limits["ucl"])
) & monitoring
moving_range_alarm = (moving_ranges > limits["mr_ucl"]) & monitoring
visible_individual_alarms = individual_alarm.iloc[:visible_count]
visible_moving_range_alarms = moving_range_alarm.iloc[:visible_count]
visible_monitoring = monitoring.iloc[:visible_count]
visible_labels = product_labels.iloc[:visible_count]
fail_count = int((visible_labels[visible_monitoring] == 1).sum())
monitoring_count = int(visible_monitoring.sum())

st.info(
    f"Historical replay: limits are estimated from the first {baseline_size:,} "
    "samples and held fixed for the monitoring period. Pass/fail labels are "
    "final test results, shown for analysis rather than as live inputs."
)

metric_columns = st.columns(4)
metric_columns[0].metric("Sensor", f"{sensor_column}")
metric_columns[1].metric("Monitoring samples shown", f"{monitoring_count:,}")
metric_columns[2].metric(
    "Individual readings beyond limits",
    f"{int(visible_individual_alarms.sum()):,}",
)
metric_columns[3].metric(
    "Final-test failures",
    f"{fail_count:,} / {monitoring_count:,}",
)

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
visible_times = timestamps.iloc[:visible_count]
visible_sensor = sensor.iloc[:visible_count]
visible_moving_ranges = moving_ranges.iloc[:visible_count]
visible_individual = visible_individual_alarms
visible_moving_alarm = visible_moving_range_alarms
baseline_end = timestamps.iloc[baseline_size - 1]

axes[0].axvspan(
    timestamps.iloc[0],
    baseline_end,
    color="gray",
    alpha=0.12,
    label="Baseline period",
)
axes[0].plot(
    visible_times,
    visible_sensor,
    marker=".",
    markersize=3,
    linewidth=0.7,
    label="Sensor reading",
)
axes[0].scatter(
    visible_times[visible_individual],
    visible_sensor[visible_individual],
    color="red",
    s=24,
    zorder=3,
    label="Outside individual limits",
)
axes[0].axhline(limits["center"], color="green", label="Baseline average")
axes[0].axhline(
    limits["ucl"], color="red", linestyle="--", label="Baseline control limits"
)
axes[0].axhline(limits["lcl"], color="red", linestyle="--")
axes[0].set_title(f"Individuals chart: sensor {sensor_column}")
axes[0].set_ylabel("Sensor reading")
axes[0].legend(loc="upper left", ncol=2)

axes[1].axvspan(
    timestamps.iloc[0],
    baseline_end,
    color="gray",
    alpha=0.12,
    label="Baseline period",
)
axes[1].plot(
    visible_times,
    visible_moving_ranges,
    marker=".",
    markersize=3,
    linewidth=0.7,
    label="Moving range",
)
axes[1].scatter(
    visible_times[visible_moving_alarm],
    visible_moving_ranges[visible_moving_alarm],
    color="red",
    s=24,
    zorder=3,
    label="Above moving-range limit",
)
axes[1].axhline(limits["mr_bar"], color="green", label="Baseline average")
axes[1].axhline(
    limits["mr_ucl"],
    color="red",
    linestyle="--",
    label="Moving-range upper limit",
)
axes[1].axhline(limits["mr_lcl"], color="gray", linestyle=":")
axes[1].set_title("Moving range chart")
axes[1].set_ylabel("Change between readings")
axes[1].set_xlabel("Sample timestamp")
axes[1].legend(loc="upper left", ncol=2)

fig.autofmt_xdate()
fig.tight_layout()
st.pyplot(fig, clear_figure=True)
plt.close(fig)

alarm_mask = visible_individual_alarms | visible_moving_range_alarms
alarm_rows = pd.DataFrame(
    {
        "Sample": range(1, visible_count + 1),
        "Timestamp": visible_times,
        "Sensor reading": visible_sensor,
        "Moving range": visible_moving_ranges,
        "Individual alarm": visible_individual_alarms.map(
            {True: "Yes", False: ""}
        ),
        "Moving-range alarm": visible_moving_range_alarms.map(
            {True: "Yes", False: ""}
        ),
        "Final test": visible_labels.map({-1: "Pass", 1: "Fail"}).fillna("Unknown"),
    }
)
alarm_rows = alarm_rows.loc[alarm_mask].sort_values("Timestamp")

st.subheader("Flagged samples")
if alarm_rows.empty:
    st.write("No monitoring-period alarms are visible at this point in the replay.")
else:
    st.dataframe(alarm_rows, width="stretch", hide_index=True)

st.caption(
    "An alarm means a value crossed a statistical control limit; it does not "
    "prove a sensor error or product failure. This dashboard replays the "
    "historical dataset and is not connected to a live factory feed."
)
