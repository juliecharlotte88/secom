# spc.py
import argparse
from pathlib import Path
import sys

try:
    import matplotlib.pyplot as plt
    import pandas as pd
except ModuleNotFoundError as exc:
    missing = exc.name or "required package"
    raise SystemExit(
        f"Missing Python package: {missing}\n"
        f"Install it for this interpreter ({sys.executable}) with:\n"
        f"{sys.executable} -m pip install --user pandas matplotlib"
    ) from exc

# Control chart constants for moving ranges of size 2
D2 = 1.128
D4 = 3.267
BASE_DIR = Path(__file__).resolve().parent


def load_secom(
    data_path="secom.data",
    labels_path="secom_labels.data",
):
    """Load sensor readings and pass/fail labels, in time order."""
    data_path = Path(data_path)
    labels_path = Path(labels_path)

    if not data_path.is_absolute():
        data_path = BASE_DIR / data_path
    if not labels_path.is_absolute():
        labels_path = BASE_DIR / labels_path

    X = pd.read_csv(data_path, sep=r"\s+", header=None)
    y = pd.read_csv(
        labels_path,
        sep=r"\s+",
        header=None,
        names=["label", "timestamp"],
        quotechar='"',
    )
    y["timestamp"] = pd.to_datetime(
        y["timestamp"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )

    if len(X) != len(y):
        raise ValueError(
            f"Row count mismatch: sensor data has {len(X)} rows "
            f"but labels have {len(y)} rows"
        )
    if y["timestamp"].isna().any():
        invalid = int(y["timestamp"].isna().sum())
        raise ValueError(f"{invalid} label timestamp(s) could not be parsed")

    order = y["timestamp"].sort_values(kind="stable").index
    return X.loc[order].reset_index(drop=True), y.loc[order].reset_index(drop=True)


def drop_bad_sensors(X, max_missing=0.2):
    """Drop sensors that are mostly empty or never change."""
    if not 0 <= max_missing <= 1:
        raise ValueError("max_missing must be between 0 and 1")
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame")

    keep = (X.isna().mean() < max_missing) & (X.nunique(dropna=True) > 1)
    return X.loc[:, keep]


def imr_limits(x):
    """Control limits for an Individuals and Moving Range chart."""
    x = pd.Series(pd.to_numeric(pd.Series(x), errors="coerce")).reset_index(drop=True)
    valid_x = x.dropna()
    if len(valid_x) < 2:
        raise ValueError("At least two non-missing observations are required")

    mr = x.diff().abs()
    valid_mr = mr.dropna()
    if len(valid_mr) == 0:
        raise ValueError("At least one valid moving range is required")

    center = valid_x.mean()
    mr_bar = valid_mr.mean()
    sigma = mr_bar / D2  # estimate of short-term process sigma

    return {
        "center": center,
        "sigma": sigma,
        "ucl": center + 3 * sigma,
        "lcl": center - 3 * sigma,
        "mr_bar": mr_bar,
        "mr_lcl": 0.0,
        "mr_ucl": D4 * mr_bar,
        "n_points": len(valid_x),
        "n_moving_ranges": len(valid_mr),
    }


def plot_imr(x, name="sensor", show=True, save_path=None):
    """Draw the I-MR chart and mark points outside the 3-sigma limits."""
    x = pd.Series(pd.to_numeric(pd.Series(x), errors="coerce")).reset_index(drop=True)
    lim = imr_limits(x)
    mr = x.diff().abs()
    out = (x > lim["ucl"]) | (x < lim["lcl"])
    mr_out = mr > lim["mr_ucl"]

    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    ax[0].plot(x, marker="o", markersize=3, linewidth=0.8)
    ax[0].scatter(x.index[out], x[out], color="red", zorder=3)
    ax[0].axhline(lim["center"], color="green")
    ax[0].axhline(lim["ucl"], color="red", linestyle="--")
    ax[0].axhline(lim["lcl"], color="red", linestyle="--")
    ax[0].set_title(f"Individuals chart: {name}")

    ax[1].plot(mr, marker="o", markersize=3, linewidth=0.8)
    ax[1].scatter(mr.index[mr_out], mr[mr_out], color="red", zorder=3)
    ax[1].axhline(lim["mr_bar"], color="green")
    ax[1].axhline(lim["mr_lcl"], color="gray", linestyle=":")
    ax[1].axhline(lim["mr_ucl"], color="red", linestyle="--")
    ax[1].set_title("Moving range chart")
    ax[1].set_xlabel("Sample number (time order)")

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()

    print(
        f"{name}: {int(out.sum())}/{lim['n_points']} points outside "
        f"individual limits; {int(mr_out.sum())}/{lim['n_moving_ranges']} "
        "moving ranges outside limits"
    )
    return fig, ax, lim


def main():
    parser = argparse.ArgumentParser(
        description="Plot an I-MR control chart for a SECOM sensor."
    )
    parser.add_argument("--data", default="secom.data")
    parser.add_argument("--labels", default="secom_labels.data")
    parser.add_argument("--sensor", type=int, default=0)
    parser.add_argument("--max-missing", type=float, default=0.2)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    X, y = load_secom(args.data, args.labels)
    X = drop_bad_sensors(X, max_missing=args.max_missing)

    if args.sensor < 0 or args.sensor >= X.shape[1]:
        raise ValueError(
            f"--sensor must be between 0 and {X.shape[1] - 1}; "
            f"{X.shape[1]} usable sensors remain"
        )

    sensor_name = f"sensor {X.columns[args.sensor]}"
    plot_imr(
        X.iloc[:, args.sensor],
        name=sensor_name,
        show=not args.no_show,
        save_path=args.save,
    )


if __name__ == "__main__":
    main()