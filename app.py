
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

st.set_page_config(
    page_title="Titanic ML Dashboard",
    page_icon="🚢",
    layout="wide"
)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "titanic data.csv")

MODEL_DIR = os.path.join(
    BASE_DIR, "titanic dashboard", "models"
)
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

@st.cache_resource
def load_models():

    classification_model = joblib.load(
        os.path.join(MODEL_DIR, "classification_model.pkl")
    )

    regression_model = joblib.load(
        os.path.join(MODEL_DIR, "regression_model.pkl")
    )

    classification_features = joblib.load(
        os.path.join(MODEL_DIR, "classification_features.pkl")
    )

    regression_features = joblib.load(
        os.path.join(MODEL_DIR, "regression_features.pkl")
    )

    return (
        classification_model,
        regression_model,
        classification_features,
        regression_features
    )

try:
    (
        classification_model,
        regression_model,
        classification_features,
        regression_features
    ) = load_models()

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


st.title("🚢 Titanic Machine Learning Dashboard")

st.markdown(
    "### Data Analysis | Classification | Regression | Prediction"
)

# ---------------- SIDEBAR 

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Dataset Explorer",
        "Classification",
        "Regression",
        "Model Comparison"
    ]
)

# 1. DASHBOARD
if page == "Dashboard":
    st.header("Titanic Dataset Overview")
    st.success("Welcome to Titanic Machine Learning Project!")
    # KPI CARDS

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Passengers", len(df))

    with col2:
        st.metric(
            "Survived",
            int((df["survived"] == 1).sum())
        )

    with col3:
        st.metric(
            "Not Survived",
            int((df["survived"] == 0).sum())
        )

    with col4:
        st.metric(
            "Survival Rate",
            f"{df['survived'].mean() * 100:.1f}%"
        )

    st.markdown("---")

    st.subheader("📊 Titanic Data Visualization")

    # Prepare chart data

    chart_df = df.copy()

    chart_df["survival_label"] = chart_df["survived"].map({
        0: "Not Survived",
        1: "Survived"
    })

    chart_df["class_label"] = chart_df["pclass"].map({
        1: "1st Class",
        2: "2nd Class",
        3: "3rd Class"
    })

    # CREATE 3 X 3 SUBPLOTS

    fig, axes = plt.subplots(
        3, 3,
        figsize=(20, 16)
    )

    fig.suptitle(
        "Titanic Passenger Analysis Dashboard",
        fontsize=20,
        fontweight="bold"
    )

    # 1. SURVIVAL COUNT

    sns.countplot(
        data=chart_df,
        x="survival_label",
        order=["Not Survived", "Survived"],
        hue="survival_label",
        legend=False,
        ax=axes[0, 0]
    )

    axes[0, 0].set_title("Passenger Survival Count")
    axes[0, 0].set_xlabel("Passenger Status")
    axes[0, 0].set_ylabel("Number of Passengers")

    # 2. SURVIVAL PIE CHART

    survival_counts = chart_df[
        "survival_label"
    ].value_counts().reindex([
        "Not Survived",
        "Survived"
    ]).dropna()

    axes[0, 1].pie(
        survival_counts.values,
        labels=survival_counts.index,
        autopct="%1.1f%%",
        startangle=90
    )

    axes[0, 1].set_title("Survival Percentage")

    # 3. GENDER PIE CHART

    gender_counts = chart_df["sex"].value_counts()

    axes[0, 2].pie(
        gender_counts.values,
        labels=gender_counts.index,
        autopct="%1.1f%%",
        startangle=90
    )

    axes[0, 2].set_title("Gender Distribution")

    # 4. SURVIVAL BY GENDER

    sns.countplot(
        data=chart_df,
        x="sex",
        hue="survival_label",
        hue_order=["Not Survived", "Survived"],
        ax=axes[1, 0]
    )

    axes[1, 0].set_title("Survival by Gender")
    axes[1, 0].set_xlabel("Gender")
    axes[1, 0].set_ylabel("Passengers")

    # 5. SURVIVAL BY CLASS

    sns.countplot(
        data=chart_df,
        x="class_label",
        hue="survival_label",
        hue_order=["Not Survived", "Survived"],
        ax=axes[1, 1]
    )

    axes[1, 1].set_title("Survival by Passenger Class")
    axes[1, 1].set_xlabel("Passenger Class")
    axes[1, 1].set_ylabel("Passengers")

    # 6. AGE DISTRIBUTION

    sns.histplot(
        data=chart_df,
        x="age",
        bins=30,
        kde=True,
        ax=axes[1, 2]
    )

    axes[1, 2].set_title("Age Distribution")
    axes[1, 2].set_xlabel("Age")
    axes[1, 2].set_ylabel("Frequency")

    # 7. FARE DISTRIBUTION

    sns.histplot(
        data=chart_df,
        x="fare",
        bins=30,
        kde=True,
        ax=axes[2, 0]
    )

    axes[2, 0].set_title("Fare Distribution")
    axes[2, 0].set_xlabel("Fare")
    axes[2, 0].set_ylabel("Frequency")

    # 8. AGE BY SURVIVAL

    sns.boxplot(
        data=chart_df,
        x="survival_label",
        y="age",
        order=["Not Survived", "Survived"],
        ax=axes[2, 1]
    )

    axes[2, 1].set_title("Age by Survival")
    axes[2, 1].set_xlabel("Passenger Status")
    axes[2, 1].set_ylabel("Age")

    # 9. CORRELATION HEATMAP

    numeric_df = chart_df.select_dtypes(
        include="number"
    )

    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=axes[2, 2]
    )

    axes[2, 2].set_title("Correlation Heatmap")

    # ADJUST SPACING

    plt.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    st.pyplot(fig)
    plt.close(fig)

# 2. DATASET EXPLORER# ===============================================

elif page == "Dataset Explorer":

    st.header("📊 Dataset Explorer")

    st.subheader("Dataset Preview")

    st.dataframe(df, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Rows", df.shape[0])

    with col2:
        st.metric("Columns", df.shape[1])

    st.subheader("Statistical Summary")

    st.dataframe(df.describe(), use_container_width=True)

    st.subheader("Missing Values")

    missing_values = df.isnull().sum()

    missing_df = pd.DataFrame({
        "Column": missing_values.index,
        "Missing Values": missing_values.values
    })

    st.dataframe(missing_df, use_container_width=True)

    st.subheader("Dataset Information")

    st.write("Column Names:")

    st.write(list(df.columns))
# 3. CLASSIFICATION
elif page == "Classification":

    st.header("Titanic Survival Prediction")

    st.write(
        "Enter passenger details to predict whether "
        "the passenger survived or not."
    )

    col1, col2 = st.columns(2)

    with col1:

        pclass = st.selectbox(
            "Passenger Class",
            [1, 2, 3]
        )

        sex = st.selectbox(
            "Gender",
            ["male", "female"]
        )

        age = st.number_input(
            "Age",
            min_value=0.0,
            max_value=100.0,
            value=25.0
        )

        fare =st.number_input(
            "Fare",
            min_value =0.0,
            max_value=30.0
        )

        sibsp = st.number_input(
            "Number of Siblings/Spouses",
            min_value=0,
            max_value=10,
            value=0
        )

    with col2:

        parch = st.number_input(
            "Number of Parents/Children",
            min_value=0,
            max_value=10,
            value=0
        )

        embarked = st.selectbox(
            "Embarked",
            ["S", "C", "Q"]
        )

    family_size = sibsp + parch + 1

    is_alone = 1 if family_size == 1 else 0

    if st.button("Predict Survival"):

        input_data = pd.DataFrame([{
            "pclass": pclass,
            "sex": sex,
            "age": age,
            "fare": fare,
            "sibsp": sibsp,
            "parch": parch,
            "embarked": embarked,
            "familysize": family_size,
            "isalone": is_alone
        }])

        input_data = input_data[classification_features]

        prediction = classification_model.predict(input_data)

        st.subheader("Prediction Result")

        if int(prediction[0]) == 1:

            st.success("Passenger is predicted to SURVIVE!")

        else:

            st.error("Passenger is predicted NOT TO SURVIVE.")

        if hasattr(classification_model, "predict_proba"):

            probabilities = classification_model.predict_proba(
                input_data
            )

            st.write(
                "Prediction Probability:",
                probabilities[0]
            )

# 4. REGRESSION

elif page == "Regression":

    st.header("Titanic Fare Prediction")

    st.write(
        "Enter passenger details to predict the passenger fare."
    )

    col1, col2 = st.columns(2)

    with col1:

        pclass = st.selectbox(
            "Passenger Class",
            [1, 2, 3],
            key="reg_pclass"
        )

        sex = st.selectbox(
            "Gender",
            ["male", "female"],
            key="reg_sex"
        )

        age = st.number_input(
            "Age",
            min_value=0.0,
            max_value=100.0,
            value=25.0,
            key="reg_age"
        )

        sibsp = st.number_input(
            "Siblings/Spouses",
            min_value=0,
            max_value=10,
            value=0,
            key="reg_sibsp"
        )

    with col2:

        parch = st.number_input(
            "Parents/Children",
            min_value=0,
            max_value=10,
            value=0,
            key="reg_parch"
        )

        embarked = st.selectbox(
            "Embarked",
            ["S", "C", "Q"],
            key="reg_embarked"
        )

    family_size = sibsp + parch + 1

    is_alone = 1 if family_size == 1 else 0

    if st.button("Predict Fare"):

        input_data = pd.DataFrame([{
            "pclass": pclass,
            "sex": sex,
            "age": age,
            "sibsp": sibsp,
            "parch": parch,
            "embarked": embarked,
            "familysize": family_size,
            "isalone": is_alone
        }])

        input_data = input_data[regression_features]

        prediction = regression_model.predict(input_data)

        st.subheader("Predicted Fare")

        st.success(
            f"Predicted Fare: {prediction[0]:.2f}"
        )

# 5. MODEL COMPARISON
elif page == "Model Comparison":

    st.header("📊 Model Performance Comparison")

    classification_results_path = os.path.join(
        MODEL_DIR, "classification_result.csv"
    )

    regression_results_path = os.path.join(
        MODEL_DIR, "regression_result.csv"
    )

    if os.path.exists(classification_results_path):

        st.subheader("Classification Model Result")

        classification_results = pd.read_csv(
            classification_results_path
        )

        st.dataframe(
            classification_results,
            use_container_width=True
        )

        if "Accuracy" in classification_results.columns:

            st.subheader("Classification Accuracy")

            st.bar_chart(
                classification_results.set_index("model")["Accuracy"]
            )

    else:

        st.warning("Classification results file not found.")

    if os.path.exists(regression_results_path):

        st.subheader("Regression Model Results")

        regression_results = pd.read_csv(
            regression_results_path
        )

        st.dataframe(
            regression_results,
            use_container_width=True
        )

        if "R2 Score" in regression_results.columns:

            st.subheader("Regression R2 Score")

            st.bar_chart(
                regression_results.set_index("model")["r2 Score"]
            )

    else:

        st.warning("Regression results file not found.")
# ---------------- FOOTER ----------------
st.sidebar.markdown("---")
st.sidebar.write("Titanic Machine Learning Project")
st.sidebar.write("Built using Python and Streamlit")
