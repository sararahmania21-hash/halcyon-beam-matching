
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

st.set_page_config(
    page_title="HALCYON BEAM MATCHING",
    layout="wide"
)

st.title("HALCYON BEAM MATCHING")
st.caption("Dosimetric Equivalence Between Two Halcyon Linear Accelerators")

st.sidebar.header("Comparison Settings")

kind = st.sidebar.selectbox(
    "Dosimetric parameter",
    ["PDD", "Beam Profile"]
)

machine1 = st.sidebar.text_input("Reference machine", "Halcyon SN2416")
machine2 = st.sidebar.text_input("Evaluation machine", "Halcyon SN2406")

criterion = st.sidebar.number_input(
    "Dose Difference criterion (%)",
    value=1.0,
    min_value=0.1
)

gamma_dta = st.sidebar.number_input(
    "DTA criterion (mm)",
    value=1.0,
    min_value=0.1
)

st.subheader("Upload Dosimetric Data")

st.write(
    "CSV or Excel files must contain two columns: "
    "X (Depth or Position) and Dose."
)

file1 = st.file_uploader(
    f"Upload {machine1}",
    type=["csv", "xlsx"]
)

file2 = st.file_uploader(
    f"Upload {machine2}",
    type=["csv", "xlsx"]
)


def read_data(file):
    if file.name.endswith(".csv"):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)

    df = df.iloc[:, :2].copy()
    df.columns = ["X", "Dose"]

    df["X"] = pd.to_numeric(df["X"], errors="coerce")
    df["Dose"] = pd.to_numeric(df["Dose"], errors="coerce")

    df = df.dropna()
    df = df.groupby("X", as_index=False)["Dose"].mean()
    df = df.sort_values("X")

    if len(df) < 2:
        raise ValueError("At least two valid data points are required.")

    return df


def compare_data(a, b):
    xmin = max(a.X.min(), b.X.min())
    xmax = min(a.X.max(), b.X.max())

    if xmin >= xmax:
        raise ValueError("The two datasets have no common X range.")

    x = np.unique(np.concatenate([
        a.loc[(a.X >= xmin) & (a.X <= xmax), "X"].to_numpy(),
        b.loc[(b.X >= xmin) & (b.X <= xmax), "X"].to_numpy()
    ]))

    f1 = interp1d(a.X, a.Dose, kind="linear")
    f2 = interp1d(b.X, b.Dose, kind="linear")

    d1 = f1(x)
    d2 = f2(x)

    difference = d2 - d1

    # Relative dose difference (%), relative to reference
    rd = np.divide(
        difference * 100,
        d1,
        out=np.full_like(difference, np.nan),
        where=np.abs(d1) > 1e-10
    )

    result = pd.DataFrame({
        "X": x,
        "H1 Dose": d1,
        "H2 Dose": d2,
        "Dose Difference": difference,
        "Relative Difference (%)": rd
    })

    return result


def gamma_1d(ref_x, ref_d, eval_x, eval_d,
             dd_percent=1.0, dta_mm=1.0):

    # Global dose difference criterion, referenced to max reference dose
    dose_criterion = dd_percent / 100 * np.max(np.abs(ref_d))

    if dose_criterion <= 0:
        raise ValueError("Reference dose must be positive.")

    gamma_values = []

    for x, dose in zip(ref_x, ref_d):

        distance = np.abs(eval_x - x)
        dose_difference = np.abs(eval_d - dose)

        gamma = np.sqrt(
            (distance / dta_mm) ** 2
            + (dose_difference / dose_criterion) ** 2
        )

        gamma_values.append(np.min(gamma))

    gamma_values = np.array(gamma_values)

    passing_rate = np.mean(gamma_values <= 1) * 100

    return gamma_values, passing_rate


if file1 is not None and file2 is not None:

    try:
        a = read_data(file1)
        b = read_data(file2)

        result = compare_data(a, b)

        st.success("Data successfully loaded and compared.")

        st.subheader("1. Dosimetric Comparison")

        c1, c2, c3 = st.columns(3)

        valid = result["Relative Difference (%)"].dropna()

        c1.metric(
            "Mean Absolute RD",
            f"{valid.abs().mean():.4f}%"
        )

        c2.metric(
            "Maximum Absolute RD",
            f"{valid.abs().max():.4f}%"
        )

        c3.metric(
            "Points within criterion",
            f"{(valid.abs() <= criterion).mean()*100:.2f}%"
        )

        st.subheader("2. Dose Curves")

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.plot(
            result["X"], result["H1 Dose"],
            color="red", linewidth=0.8,
            label=machine1
        )

        ax.plot(
            result["X"], result["H2 Dose"],
            color="blue", linewidth=0.8,
            linestyle="--", label=machine2
        )

        ax.set_xlabel("Depth (mm)" if kind == "PDD"
                      else "Position (mm)")
        ax.set_ylabel("Dose (%)")
        ax.set_title(kind + " Comparison")
        ax.grid(alpha=0.3)
        ax.legend()

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("3. Relative Difference")

        fig, ax = plt.subplots(figsize=(10, 4))

        ax.plot(
            result["X"],
            result["Relative Difference (%)"],
            color="purple", linewidth=0.8
        )

        ax.axhline(
            criterion, color="red", linestyle="--"
        )

        ax.axhline(
            -criterion, color="red", linestyle="--"
        )

        ax.axhline(0, color="black", linewidth=0.6)

        ax.set_xlabel("Depth / Position (mm)")
        ax.set_ylabel("Relative Difference (%)")
        ax.grid(alpha=0.3)

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("4. Gamma Analysis (1D)")

        gamma_values, passing_rate = gamma_1d(
            result["X"].to_numpy(),
            result["H1 Dose"].to_numpy(),
            result["X"].to_numpy(),
            result["H2 Dose"].to_numpy(),
            criterion,
            gamma_dta
        )

        g1, g2 = st.columns(2)

        g1.metric(
            "Gamma Passing Rate",
            f"{passing_rate:.2f}%"
        )

        g2.metric(
            "Mean Gamma",
            f"{np.mean(gamma_values):.4f}"
        )

        fig, ax = plt.subplots(figsize=(10, 4))

        ax.plot(
            result["X"], gamma_values,
            color="green", linewidth=0.8
        )

        ax.axhline(1, color="red", linestyle="--",
                   label="Gamma = 1")

        ax.set_xlabel("Depth / Position (mm)")
        ax.set_ylabel("Gamma Index")
        ax.legend()
        ax.grid(alpha=0.3)

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("5. Numerical Results")

        st.dataframe(
            result,
            use_container_width=True
        )

        excel = result.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Results CSV",
            data=excel,
            file_name="Beam_Matching_Results.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"Error: {e}")

else:
    st.info("Upload the two machine datasets to start comparison.")
