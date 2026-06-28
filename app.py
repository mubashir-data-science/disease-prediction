import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Disease Predictor", page_icon="🦠", layout="wide")
st.markdown("""<style>
.risk-high { background:linear-gradient(135deg,#3b0d0d,#1a0505); border:2px solid #ff4444;
             padding:25px; border-radius:16px; text-align:center; }
.risk-low  { background:linear-gradient(135deg,#0d3b1a,#051a0d); border:2px solid #00d4ff;
             padding:25px; border-radius:16px; text-align:center; }
.risk-med  { background:linear-gradient(135deg,#3b2d0d,#1a1505); border:2px solid #ffd700;
             padding:25px; border-radius:16px; text-align:center; }
</style>""", unsafe_allow_html=True)

st.title("🦠 Diabetes Risk Prediction")
st.markdown("**Author: Muhammad Mubashir** | Clinical ML with Ensemble Model (LR + RF + SVM)")
st.markdown("> ⚠️ *This tool is for educational purposes only. Consult a doctor for medical advice.*")
st.markdown("---")

@st.cache_resource
def load_model():
    try:    df = pd.read_csv('diabetes_data.csv')
    except:
        np.random.seed(42); n=600
        glucose=np.random.normal(120,35,n).clip(50,250).round(1)
        bmi=np.random.normal(32,7,n).clip(15,60).round(1)
        age=np.random.randint(20,80,n)
        insulin=np.random.normal(80,50,n).clip(0,300).round(1)
        outcome=(((glucose>140).astype(int)+(bmi>35).astype(int)+(age>50).astype(int)+(insulin<50).astype(int))>=2).astype(int)
        df=pd.DataFrame({'Pregnancies':np.random.randint(0,15,n),'Glucose':glucose,
            'BloodPressure':np.random.normal(72,12,n).clip(40,120).round(1),
            'SkinThickness':np.random.normal(29,11,n).clip(0,80).round(1),
            'Insulin':insulin,'BMI':bmi,'DiabetesPedigreeFunction':np.random.uniform(0.08,2.5,n).round(3),
            'Age':age,'Outcome':outcome})
    for col in ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']:
        df[col]=df[col].replace(0, df[col].median())
    df['BMI_Age']=df['BMI']*df['Age']; df['Glucose_BMI']=df['Glucose']*df['BMI']
    df['Glucose_Insulin']=df['Glucose']/(df['Insulin']+1)
    df['Age_Group']=pd.cut(df['Age'],bins=[0,30,45,60,100],labels=[0,1,2,3]).astype(int)
    df['Glucose_Level']=pd.cut(df['Glucose'],bins=[0,100,126,200,300],labels=[0,1,2,3]).astype(int)
    df['BMI_Category']=pd.cut(df['BMI'],bins=[0,18.5,25,30,60],labels=[0,1,2,3]).astype(int)
    feat_cols=[c for c in df.columns if c!='Outcome']
    X=df[feat_cols]; y=df['Outcome']
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    scaler=StandardScaler()
    X_tr_sc=scaler.fit_transform(X_train); X_te_sc=scaler.transform(X_test)
    ensemble=VotingClassifier(estimators=[
        ('lr',LogisticRegression(max_iter=500)),
        ('rf',RandomForestClassifier(n_estimators=100,random_state=42)),
        ('svm',SVC(probability=True,kernel='rbf'))], voting='soft')
    ensemble.fit(X_tr_sc,y_train)
    acc=accuracy_score(y_test,ensemble.predict(X_te_sc))
    auc=roc_auc_score(y_test,ensemble.predict_proba(X_te_sc)[:,1])
    return ensemble, scaler, feat_cols, df, acc, auc, X_test, y_test

ensemble, scaler, feat_cols, df, acc, auc, X_test_raw, y_test = load_model()

with st.sidebar:
    st.header("📊 Model Metrics")
    st.metric("Accuracy",  f"{acc:.2%}")
    st.metric("AUC-ROC",   f"{auc:.4f}")
    st.markdown("---")
    st.markdown("**Ensemble Components:**\n- Logistic Regression\n- Random Forest\n- SVM (RBF Kernel)")
    st.markdown("**Voting:** Soft (probability avg)")

tab1, tab2 = st.tabs(["🩺 Predict Patient", "📈 Model Analysis"])

with tab1:
    st.subheader("Enter Patient Clinical Data")
    col1, col2, col3 = st.columns(3)
    with col1:
        pregnancies = st.number_input("🤰 Pregnancies",  0, 20, 2)
        glucose     = st.slider("🩸 Glucose (mg/dL)",  50, 250, 110)
        bp          = st.slider("💓 Blood Pressure",    40, 130, 72)
    with col2:
        skin       = st.slider("📏 Skin Thickness (mm)", 0, 80, 28)
        insulin    = st.slider("💉 Insulin (μU/mL)",      0, 300, 85)
        bmi        = st.slider("⚖️ BMI",                  15.0, 60.0, 28.5, 0.1)
    with col3:
        dpf        = st.slider("🧬 Diabetes Pedigree",   0.08, 2.5, 0.35, 0.01)
        age        = st.slider("🎂 Age",                  20, 80, 35)
        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.button("🔮 Predict Diabetes Risk", type="primary", use_container_width=True)

    if predict_btn:
        bmi_age = bmi * age; gluc_bmi = glucose * bmi
        gluc_ins = glucose / (insulin + 1)
        age_grp = 0 if age<30 else 1 if age<45 else 2 if age<60 else 3
        gluc_lvl = 0 if glucose<100 else 1 if glucose<126 else 2 if glucose<200 else 3
        bmi_cat = 0 if bmi<18.5 else 1 if bmi<25 else 2 if bmi<30 else 3
        features = pd.DataFrame([[pregnancies,glucose,bp,skin,insulin,bmi,dpf,age,
                                   bmi_age,gluc_bmi,gluc_ins,age_grp,gluc_lvl,bmi_cat]],
                                 columns=feat_cols)
        features_sc = scaler.transform(features)
        pred  = ensemble.predict(features_sc)[0]
        proba = ensemble.predict_proba(features_sc)[0]
        risk  = proba[1] * 100
        if risk >= 60:   css_cls, emoji, label = 'risk-high', '🔴', 'HIGH RISK'
        elif risk >= 35: css_cls, emoji, label = 'risk-med',  '🟡', 'MODERATE RISK'
        else:            css_cls, emoji, label = 'risk-low',  '🟢', 'LOW RISK'

        st.markdown(f"""
        <div class='{css_cls}'>
          <h1 style='margin:0;font-size:40px'>{emoji} {label}</h1>
          <h2 style='color:#fff;margin:8px 0'>Diabetes Probability: {risk:.1f}%</h2>
          <p style='color:#aaa;margin:0'>Model Confidence: {max(proba)*100:.1f}%</p>
        </div>""", unsafe_allow_html=True)

        st.markdown("#### 📊 Risk Probability Gauge")
        fig, ax = plt.subplots(figsize=(8, 3))
        fig.patch.set_facecolor('#0e1117'); ax.set_facecolor('#0e1117')
        ax.barh(['Diabetic','Healthy'], [proba[1],proba[0]],
                color=['#ff4444','#00d4ff'], edgecolor='white', height=0.5)
        ax.set_xlim(0,1); ax.tick_params(colors='white')
        ax.set_xlabel('Probability', color='white')
        [ax.spines[s].set_visible(False) for s in ['top','right']]
        for i, v in enumerate([proba[1],proba[0]]):
            ax.text(v+0.01, i, f'{v:.1%}', va='center', color='white', fontweight='bold')
        st.pyplot(fig)

        st.markdown("#### 🔬 Risk Factor Analysis")
        r1, r2, r3 = st.columns(3)
        r1.metric("Glucose", f"{glucose} mg/dL", "High" if glucose>126 else "Normal",
                  delta_color="inverse" if glucose>126 else "normal")
        r2.metric("BMI", f"{bmi:.1f}", "Obese" if bmi>30 else "Normal",
                  delta_color="inverse" if bmi>30 else "normal")
        r3.metric("Age Risk", f"{age} years", "High" if age>50 else "Normal",
                  delta_color="inverse" if age>50 else "normal")

with tab2:
    st.subheader("📈 Model Performance Analysis")
    scaler2 = StandardScaler()
    X_te_sc = scaler.transform(X_test_raw)
    y_pred  = ensemble.predict(X_te_sc)
    y_proba = ensemble.predict_proba(X_te_sc)[:,1]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#0e1117')
    for ax in axes:
        ax.set_facecolor('#0e1117'); ax.tick_params(colors='white')
        [ax.spines[s].set_visible(False) for s in ['top','right']]

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc_val = roc_auc_score(y_test, y_proba)
    axes[0].plot(fpr, tpr, color='#00d4ff', linewidth=2.5, label=f'AUC = {auc_val:.4f}')
    axes[0].plot([0,1],[0,1],'r--',linewidth=1)
    axes[0].fill_between(fpr,tpr,alpha=0.15,color='#00d4ff')
    axes[0].set_title('ROC Curve',color='white'); axes[0].legend(facecolor='#1e2130',labelcolor='white')
    axes[0].set_xlabel('False Positive Rate',color='white'); axes[0].set_ylabel('True Positive Rate',color='white')

    rf_model = ensemble.estimators_[1]
    if hasattr(rf_model, 'feature_importances_'):
        fi = pd.Series(rf_model.feature_importances_, index=feat_cols).sort_values().tail(10)
        axes[1].barh(fi.index, fi.values, color='#7c3aed', edgecolor='white', alpha=0.85)
        axes[1].set_title('Feature Importance (RF)',color='white')
        axes[1].set_xlabel('Importance Score',color='white')

    st.pyplot(fig)
    st.markdown(f"**Final Model:** Voting Ensemble | **AUC:** {auc:.4f} | **Accuracy:** {acc:.2%}")
