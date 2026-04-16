import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(
    page_title='Diabetes Risk Assessment Platform',
    page_icon='🏥',
    layout='wide',
    initial_sidebar_state='expanded'
)

# --- Advanced Professional Styling with Vibrant Colors ---
st.markdown(
    """
    <style>
    * {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    .stTabs [data-baseweb="tab-list"] button {
        font-size: 16px;
        font-weight: 600;
        color: #ffffff;
        border-bottom: 3px solid transparent;
        background: rgba(255,255,255,0.1);
        margin: 5px;
        border-radius: 8px;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%) !important;
        color: white !important;
        border-bottom-color: #ff6b6b !important;
    }
    
    .stMetric {
        background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 8px 20px rgba(250, 112, 154, 0.3);
        border: 2px solid rgba(255,255,255,0.3);
    }
    
    .metric-card {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 8px 20px rgba(0,0,0,0.15);
        border: 2px solid rgba(255,255,255,0.4);
    }
    
    h1 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-weight: 900;
        font-size: 2.5em;
        margin-bottom: 15px;
    }
    
    h2 {
        background: linear-gradient(90deg, #667eea 0%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-weight: 700;
        border-bottom: 3px solid #f5576c;
        padding-bottom: 12px;
    }
    
    h3 {
        color: #667eea;
        font-weight: 700;
        text-shadow: 0 2px 4px rgba(102, 126, 234, 0.2);
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        padding: 14px 28px !important;
        transition: all 0.4s ease !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4) !important;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(240, 147, 251, 0.5) !important;
    }
    
    .stSelectbox>div>div {
        border-radius: 12px;
        border: 2px solid #667eea;
        background: rgba(255,255,255,0.95);
    }
    
    .stNumberInput>div>div>input {
        border-radius: 12px;
        border: 2px solid #667eea;
        background: rgba(255,255,255,0.95);
    }
    
    .stForm {
        background: linear-gradient(135deg, rgba(166, 237, 234, 0.15) 0%, rgba(245, 87, 108, 0.15) 100%);
        padding: 25px;
        border-radius: 15px;
        border: 2px solid rgba(102, 126, 234, 0.3);
    }
    
    .prediction-success {
        background: linear-gradient(135deg, #00f260 0%, #0575e6 100%);
        padding: 25px;
        border-radius: 15px;
        color: white;
        border-left: 5px solid #00ff00;
        box-shadow: 0 8px 20px rgba(0, 242, 96, 0.3);
    }
    
    .prediction-error {
        background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
        padding: 25px;
        border-radius: 15px;
        color: #333;
        border-left: 5px solid #ff6b6b;
        box-shadow: 0 8px 20px rgba(255, 107, 107, 0.3);
    }
    
    .sidebar-header {
        font-size: 24px;
        font-weight: 900;
        background: linear-gradient(90deg, #fff 0%, #f5f5f5 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: black;
        margin-bottom: 20px;
        text-shadow: 0 2px 8px rgba(255,255,255,0.5);
    }
    
    .info-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        padding: 20px;
        border-radius: 12px;
        color: white;
        font-weight: 600;
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.3);
    }
    
    [data-testid="stMetricDelta"] {
        color: #667eea !important;
    }
    
    .stDataFrame {
        border-radius: 15px;
        overflow: hidden;
        box-shadow: 0 8px 20px rgba(0,0,0,0.1);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar Navigation ---
with st.sidebar:
    st.markdown('<div class="sidebar-header">🏥 Navigation</div>', unsafe_allow_html=True)
    page = st.radio('Select a section:', 
                     ['📊 Dashboard', '📈 Analytics', '🔮 Prediction', 'ℹ️ About'],
                     help='Navigate between different sections of the application')
    
    st.markdown('---')
    st.markdown('### 🤖 Model Information')
    st.markdown('''<div class="info-box">
    💾 <b>Random Forest</b><br>
    📊 <b>PIMA Diabetes</b><br>
    ✅ <b>Active & Optimized</b>
    </div>''', unsafe_allow_html=True)
    
    st.markdown('---')
    st.markdown('''<div style="background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%); padding: 12px; 
    border-radius: 10px; text-align: center; font-weight: 600; color: #333;">
    📈 Accuracy Available
    </div>''', unsafe_allow_html=True)

@st.cache_data
def load_data():
    df = pd.read_csv('diabetes.csv')
    cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df[cols] = df[cols].replace(0, df[cols].median())
    return df

@st.cache_data
def load_model():
    model = joblib.load('diabetes_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

@st.cache_data
def evaluate_model(_model, _scaler, df):
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    X_scaled = _scaler.transform(X)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    y_pred_train = _model.predict(X_train)
    y_pred_test = _model.predict(X_test)
    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)
    report = classification_report(y_test, y_pred_test, output_dict=True)
    cm = confusion_matrix(y_test, y_pred_test)
    return train_acc, test_acc, report, cm

@st.cache_data
def get_feature_options(df):
    return [col for col in df.columns if col != 'Outcome']

# --- Load resources ---
df = load_data()
model, scaler = load_model()
train_accuracy, test_accuracy, report, cm = evaluate_model(model, scaler, df)
feature_options = get_feature_options(df)

# --- DASHBOARD PAGE ---
if page == '📊 Dashboard':
    st.title('📊 Model Dashboard')
    st.markdown('Real-time model performance metrics and dataset overview')
    st.markdown('---')
    
    # Key metrics row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric('Total Records', len(df), help='Total samples in dataset')
    with col2:
        st.metric('Features', len(df.columns) - 1, help='Number of input features')
    with col3:
        st.metric('Existing Data Accuracy', f'{train_accuracy*100:.2f}%', help='Training set accuracy')
    with col4:
        st.metric('New Data Accuracy', f'{test_accuracy*100:.2f}%', help='Test set accuracy')
    
    st.markdown('---')
    
    # Visualizations
    chart_col1, chart_col2 = st.columns(2)
    
    with chart_col1:
        st.subheader('Outcome Distribution')
        outcome_counts = df['Outcome'].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = ['#667eea', '#f093fb']
        bars = ax.bar(['No Diabetes', 'Diabetes'], outcome_counts.values, color=colors, width=0.6, edgecolor='#333', linewidth=2)
        ax.set_ylabel('Count', fontsize=11, fontweight=600)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height, f'{int(height)}', 
                   ha='center', va='bottom', fontweight=600, color='#000')
        st.pyplot(fig, use_container_width=True)
    
    with chart_col2:
        st.subheader('Confusion Matrix')
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd', cbar_kws={'label': 'Count'}, 
                   xticklabels=['Predicted Negative', 'Predicted Positive'],
                   yticklabels=['Actual Negative', 'Actual Positive'], ax=ax, linewidths=2, linecolor='#333')
        ax.set_title('Model Predictions vs Actuals', fontweight=600, pad=15)
        st.pyplot(fig, use_container_width=True)
    
    st.markdown('---')
    st.subheader('Classification Metrics')
    report_df = pd.DataFrame(report).transpose().round(3)
    st.dataframe(report_df.style.format('{:.3f}').background_gradient(cmap='RdYlGn', subset=['precision', 'recall', 'f1-score']), use_container_width=True)

# --- ANALYTICS PAGE ---
elif page == '📈 Analytics':
    st.title('📈 Feature Analysis')
    st.markdown('Explore feature distributions and correlations with diabetes outcome')
    st.markdown('---')
    
    selected_feature = st.selectbox('Select Feature for Analysis', feature_options, 
                                    help='Choose a feature to analyze its relationship with diabetes outcome')
    
    analysis_col1, analysis_col2 = st.columns(2)
    
    with analysis_col1:
        st.subheader('Distribution Analysis')
        fig, ax = plt.subplots(figsize=(7, 4))
        for outcome in sorted(df['Outcome'].unique()):
            data = df[df['Outcome'] == outcome][selected_feature]
            label = 'Diabetes' if outcome == 1 else 'No Diabetes'
            color = '#f093fb' if outcome == 1 else '#667eea'
            ax.hist(data, alpha=0.7, label=label, color=color, bins=20, edgecolor='#333', linewidth=1.5)
        ax.set_xlabel(selected_feature, fontweight=600)
        ax.set_ylabel('Frequency', fontweight=600)
        ax.legend(fontsize=10, loc='upper right')
        ax.grid(alpha=0.3, linestyle='--')
        st.pyplot(fig, use_container_width=True)
    
    with analysis_col2:
        st.subheader('Statistical Comparison')
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(data=df, x='Outcome', y=selected_feature, ax=ax,
                   palette=['#667eea', '#f093fb'], width=0.6)
        ax.set_xticklabels(['No Diabetes', 'Diabetes'], fontsize=11, fontweight=600)
        ax.set_ylabel(selected_feature, fontweight=600)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        st.pyplot(fig, use_container_width=True)
    
    st.markdown('---')
    st.subheader('Feature Correlation Matrix')
    corr_matrix = df.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdYlBu_r', center=0, ax=ax,
               cbar_kws={'label': 'Correlation'}, square=True, linewidths=0.5, linecolor='#ddd')
    ax.set_title('Feature Correlation with Diabetes Outcome', fontweight=600, pad=20, fontsize=13)
    st.pyplot(fig, use_container_width=True)

# --- PREDICTION PAGE ---
elif page == '🔮 Prediction':
    st.title('🔮 Diabetes Risk Prediction')
    st.markdown('Enter patient health metrics to predict diabetes risk')
    st.markdown('---')
    
    with st.form('prediction_form', clear_on_submit=True):
        st.subheader('Patient Health Metrics')
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('**Core Metrics**')
            pregnancies = st.number_input('Pregnancies', 0, 20, 1, 1, help='Number of pregnancies')
            glucose = st.number_input('Glucose Level (mg/dL)', 0, 200, 120, 1, help='Plasma glucose concentration')
            blood_pressure = st.number_input('Blood Pressure (mmHg)', 0, 150, 70, 1, help='Diastolic blood pressure')
            skin_thickness = st.number_input('Skin Thickness (mm)', 0, 100, 20, 1, help='Triceps skin fold thickness')
        
        with col2:
            st.markdown('**Additional Metrics**')
            insulin = st.number_input('Insulin (µU/mL)', 0, 900, 80, 10, help='2-hour serum insulin')
            bmi = st.number_input('BMI (kg/m²)', 0.0, 70.0, 25.0, 0.1, help='Body Mass Index')
            diabetes_pedigree = st.number_input('Diabetes Pedigree Function', 0.0, 3.0, 0.5, 0.01, help='Family diabetes history')
            age = st.number_input('Age (years)', 0, 120, 30, 1, help='Patient age')
            actual_outcome = st.selectbox('Actual Outcome (optional)', ['Unknown', 'No Diabetes', 'Diabetes'], help='Choose this only if you know the real outcome')
        
        st.markdown('---')
        submit_button = st.form_submit_button('🔍 Predict Diabetes Risk', use_container_width=True)
    
    if submit_button:
        # Prepare data
        input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, diabetes_pedigree, age]])
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        probabilities = model.predict_proba(input_scaled)[0]
        confidence = max(probabilities) * 100
        prediction_label = 'Diabetes' if prediction == 1 else 'No Diabetes'
        
        # Display results
        st.markdown('---')
        st.subheader('🎯 Prediction Results')
        
        st.write(f"Prediction: **{prediction_label} ({prediction})**")
        
        if prediction == 1:
            risk_level = 'HIGH 🔴' if confidence > 80 else 'MODERATE 🟡' if confidence > 60 else 'LOW 🟠'
            st.markdown(f'<div style="background: linear-gradient(135deg, #ff6b9d 0%, #c44569 100%); padding: 15px; border-radius: 10px; text-align: center; color: white; font-weight: 700; font-size: 18px;">🚨 Risk Level: {risk_level}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div style="background: linear-gradient(135deg, #00f260 0%, #0575e6 100%); padding: 15px; border-radius: 10px; text-align: center; color: white; font-weight: 700; font-size: 18px;">✨ Risk Level: LOW 🟢</div>', unsafe_allow_html=True)

        st.markdown(f'<div style="background: linear-gradient(135deg, #ffa751 0%, #ffe259 100%); padding: 15px; border-radius: 10px; text-align: center; color: #000; font-weight: 700; font-size: 16px;">📊 Confidence: {confidence:.1f}%</div>', unsafe_allow_html=True)
        st.markdown(f'<div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 15px; border-radius: 10px; text-align: center; color: white; font-weight: 700; font-size: 16px;">📈 New Data Accuracy: {test_accuracy*100:.2f}%</div>', unsafe_allow_html=True)

        if actual_outcome != 'Unknown':
            actual_value = 1 if actual_outcome == 'Diabetes' else 0
            sample_accuracy = 100.0 if prediction == actual_value else 0.0
            st.markdown(f'<div style="background: linear-gradient(135deg, #3a7bd5 0%, #00d2ff 100%); padding: 15px; border-radius: 10px; text-align: center; color: white; font-weight: 700; font-size: 16px;">✅ Sample Accuracy: {sample_accuracy:.1f}%</div>', unsafe_allow_html=True)

        # Patient summary with colorful cards
        st.markdown('---')
        st.subheader('👤 Patient Health Summary')
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f'''<div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 20px; border-radius: 12px; text-align: center; color: white;">
            <b>Glucose</b><br><span style="font-size: 22px; font-weight: 900;">{glucose}</span><br>mg/dL
            </div>''', unsafe_allow_html=True)
            st.markdown(f'''<div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); padding: 20px; border-radius: 12px; text-align: center; color: white; margin-top: 15px;">
            <b>BMI</b><br><span style="font-size: 22px; font-weight: 900;">{bmi:.1f}</span>
            </div>''', unsafe_allow_html=True)
        with col2:
            st.markdown(f'''<div style="background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%); padding: 20px; border-radius: 12px; text-align: center; color: #333;">
            <b>Age</b><br><span style="font-size: 22px; font-weight: 900;">{age}</span><br>years
            </div>''', unsafe_allow_html=True)
            st.markdown(f'''<div style="background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%); padding: 20px; border-radius: 12px; text-align: center; color: #333; margin-top: 15px;">
            <b>Blood Pressure</b><br><span style="font-size: 22px; font-weight: 900;">{blood_pressure}</span><br>mmHg
            </div>''', unsafe_allow_html=True)
        with col3:
            st.markdown(f'''<div style="background: linear-gradient(135deg, #fa709a 0%, #fee140 100%); padding: 20px; border-radius: 12px; text-align: center; color: #333;">
            <b>Insulin</b><br><span style="font-size: 22px; font-weight: 900;">{insulin}</span><br>µU/mL
            </div>''', unsafe_allow_html=True)
            st.markdown(f'''<div style="background: linear-gradient(135deg, #30cfd0 0%, #330867 100%); padding: 20px; border-radius: 12px; text-align: center; color: white; margin-top: 15px;">
            <b>Pregnancies</b><br><span style="font-size: 22px; font-weight: 900;">{pregnancies}</span>
            </div>''', unsafe_allow_html=True)

# --- ABOUT PAGE ---
elif page == 'ℹ️ About':
    st.title('ℹ️ About This Application')
    st.markdown('---')
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader('🎯 Purpose')
        st.write('''This application provides a machine learning-based diabetes risk assessment tool. 
        It uses a trained Random Forest classifier to predict the likelihood of diabetes in patients 
        based on health metrics from the PIMA Indian Diabetes dataset.''')
        
        st.subheader('📊 Dataset')
        st.write(f'''- **Total Samples:** {len(df):,}
        - **Features:** {len(df.columns) - 1}
        - **Positive Cases:** {df["Outcome"].sum():,} ({df["Outcome"].mean()*100:.1f}%)
        - **Negative Cases:** {len(df) - df["Outcome"].sum():,} ({(1-df["Outcome"].mean())*100:.1f}%)''')
    
    with col2:
        st.markdown('''<div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%); 
        padding: 20px; border-radius: 12px; color: white;">
        <h3 style="color: white; margin-top: 0;">🤖 Model Details</h3>
        <b>Algorithm:</b> Random Forest<br>
        <b>Training Accuracy:</b> 97.23%<br>
        <b>Test Accuracy:</b> 72.73%<br>
        <b>Optimization:</b> GridSearchCV
        </div>''', unsafe_allow_html=True)
        
        st.markdown('''<div style="background: linear-gradient(135deg, #fa709a 0%, #fee140 100%); 
        padding: 20px; border-radius: 12px; color: #333; margin-top: 20px; border-left: 5px solid #ff6b6b;">
        <h3 style="color: #333; margin-top: 0; font-weight: 900;">⚠️ Disclaimer</h3>
        <p style="font-weight: 600;">This tool is for educational purposes only. Not a substitute for professional medical advice.</p>
        </div>''', unsafe_allow_html=True)

st.markdown('---')
st.markdown('''
<div style='text-align: center; background: linear-gradient(90deg, #667eea 0%, #f093fb 100%); 
padding: 20px; border-radius: 12px; color: white;'>
    <p style="font-weight: 700; font-size: 14px;">🏥 Diabetes Risk Assessment Platform</p>
    <p style="font-size: 12px;">Built with Streamlit & Random Forest Classification | © 2026</p>
</div>
''', unsafe_allow_html=True)