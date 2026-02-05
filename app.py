import os
import streamlit as st
import joblib
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ================= 安全加载模型 =================
BASE_DIR = os.path.dirname(__file__)
MODEL_PATH_1 = os.path.join(BASE_DIR, "best_model.pkl")
MODEL_PATH_2 = os.path.join(BASE_DIR, "model.pkl")

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH_1):
        return joblib.load(MODEL_PATH_1)
    elif os.path.exists(MODEL_PATH_2):
        return joblib.load(MODEL_PATH_2)
    else:
        raise FileNotFoundError("模型文件未找到")

model = load_model()

st.title("Diagnosis Prediction System")

# ================= 输入 =================
age = st.number_input("Age", 0, 120, 60)
potassium = st.number_input("Potassium", 0.0, 10.0, 4.0)
time = st.number_input("Time", 0, 1000, 200)

if st.button("Predict"):

    input_df = pd.DataFrame({
        "age": [age],
        "potassium": [potassium],
        "time": [time]
    })

    # ================= 预测 =================
    prob = model.predict_proba(input_df)[0][1]
    st.success(f"Prediction probability: {prob:.2%}")

    # ================= SHAP解释 =================
    st.subheader("Model Explanation (SHAP)")

    try:
        shap_model = model
        X_for_shap = input_df.copy()

        # 如果是Pipeline：拆分预处理和模型
        if hasattr(model, "named_steps"):
            steps = list(model.named_steps.keys())

            # 最后一步一般是真正模型
            shap_model = model.named_steps[steps[-1]]

            # 前面的Scaler等先transform
            if len(steps) > 1:
                preprocessor = model[:-1]
                X_for_shap = preprocessor.transform(input_df)

        # Tree SHAP解释
        explainer = shap.TreeExplainer(shap_model)
        shap_values = explainer.shap_values(X_for_shap)

        fig, ax = plt.subplots()
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_values[0],
                base_values=explainer.expected_value,
                data=input_df.iloc[0]
            ),
            show=False
        )
        st.pyplot(fig)

    except Exception as e:
        st.warning("SHAP解释失败")
        st.text(str(e))
