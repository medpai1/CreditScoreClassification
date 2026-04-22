import json
import streamlit as st
import pickle
import pandas as pd
import altair as alt
from zipfile import ZipFile
import os
from src import transform_resp
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title='Credit Score App', page_icon='💰', layout='wide',
                   initial_sidebar_state='auto', menu_items={
                        'Get Help': None,
                        'Report a bug': 'https://github.com/devmedeiros/credit-score-classification-app/issues',
                        'About': '''
                        This app was made by **Jaqueline Medeiros** and its purpose is to showcase how a Credit Score Evaluation work in the fictional bank _Bankio_. 
                        
                        This evaluation is using a Machine Learning model, and you can learn more about how the model work and how I got here by going to the GitHub [repository](https://github.com/devmedeiros/credit-score-classification-app).

                        If you are interested in Data Science you can see follow my work through my blog [devmedeiros.com](https://devmedeiros.com) or on LinkedIn [medeiros-jaqueline](https://www.linkedin.com/in/medeiros-jaqueline/).
                        '''
     })

path = os.path.dirname(__file__)
folder_path = os.path.join(path, '../models')

# ---------------------------------------------------------------------------
# Model loading helpers
# ---------------------------------------------------------------------------

@st.cache_resource
def load_zipped_model(name):
    """Load a model stored as <name>.zip → <name>.obj (original format)."""
    path_zip = os.path.join(path, '../models/' + name + '.zip')
    ZipFile(path_zip).extractall(folder_path)
    path_obj = os.path.join(path, '../models/' + name + '.obj')
    return pickle.load(open(path_obj, 'rb'))

@st.cache_resource
def load_pkl_model(name):
    """Load a model stored as <name>.pkl (XGBoost format)."""
    path_pkl = os.path.join(path, '../models/' + name + '.pkl')
    return pickle.load(open(path_pkl, 'rb'))

@st.cache_data
def load_metrics():
    """Load the pre-computed model metrics JSON."""
    json_path = os.path.join(path, '../reports/model_metrics.json')
    with open(json_path, 'r') as f:
        return json.load(f)

# Always load the scaler once (shared by both models)
scaler = load_zipped_model('scaler')

# ---------------------------------------------------------------------------
# Model registry: maps display name → loader callable
# ---------------------------------------------------------------------------
MODEL_OPTIONS = {
    'Original (Random Forest)': lambda: load_zipped_model('model'),
    'XGBoost': lambda: load_pkl_model('xgboost_model'),
}

MODEL_BADGES = {
    'Original (Random Forest)': '🌲',
    'XGBoost': '⚡',
}

# ---------------------------------------------------------------------------
# Sidebar: model selector + form
# ---------------------------------------------------------------------------
age_default = None
annual_income_default = 0.00
accounts_default = 0
credit_cards_default = 0
delayed_payments_default = 0
credit_card_ratio_default = 0.00
emi_monthly_default = 0.00
credit_history_default = 0
loans_default = None
missed_payment_default = 0
minimum_payment_default = 0

with st.sidebar:
    st.header('Credit Score Form')

    # --- Model selector ---
    st.subheader('🤖 Model Selection')
    selected_model_name = st.selectbox(
        'Which model should score you?',
        options=list(MODEL_OPTIONS.keys()),
        help=(
            '**Original (Random Forest)** – ensemble of decision trees, '
            'the baseline model.\n\n'
            '**XGBoost** – gradient-boosted trees, trained on the same '
            'data for comparison.'
        )
    )
    badge = MODEL_BADGES[selected_model_name]
    st.info(f'{badge} Using **{selected_model_name}**')

    st.markdown('---')

    # --- Input form ---
    age = st.slider('What is your age?', min_value=18, max_value=100, step=1, value=age_default)
    annual_income = st.number_input('What is your Annual Income?', min_value=0.00, max_value=300000.00, value=annual_income_default)
    accounts = st.number_input('How many bank accounts do you have?', min_value=0, max_value=20, step=1, value=accounts_default)
    credit_cards = st.number_input('How many credit cards do you have?', min_value=0, max_value=12, step=1, value=credit_cards_default)
    delayed_payments = st.number_input('How many delayed payments do you have?', min_value=0, max_value=20, step=1, value=delayed_payments_default)
    credit_card_ratio = st.slider('What is your credit card utilization ratio?', min_value=0.00, max_value=100.00, value=credit_card_ratio_default)
    emi_monthly = st.number_input('How much EMI do you pay monthly?', min_value=0.00, max_value=5000.00, value=emi_monthly_default)
    credit_history = st.number_input('How many months old is your credit history?', min_value=0, max_value=500, step=1, value=credit_history_default)
    loans = st.multiselect('Which loans do you have?', ['Auto Loan', 'Credit-Builder Loan', 'Personal Loan',
                                                'Home Equity Loan', 'Mortgage Loan', 'Student Loan',
                                                'Debt Consolidation Loan', 'Payday Loan'], default=loans_default)
    missed_payment = st.radio('Have you missed any payments in the last 12 months?', ['Yes', 'No'], index=missed_payment_default)
    minimum_payment = st.radio('Have you paid the minimum amount on at least one of your credit cards?', ['Yes', 'No'], index=minimum_payment_default)

    run = st.button('Run the numbers!')

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
st.title('Credit Score Analysis')
st.caption('Made by Jaqueline Medeiros')

tab_score, tab_report = st.tabs(['📋 Credit Score Tool', '📊 Model Performance Report'])

# ===========================================================================
# TAB 1 – existing scoring tool (unchanged)
# ===========================================================================
with tab_score:
    st.markdown('''
                This is a mock-up intended for information only, if you wish to learn more about the model behind this please go to the GitHub [repository](https://github.com/devmedeiros/credit-score-classification-app).

                On the left, there's a sidebar (click `>` if you don't see it). Where you can fill out a form - _this data is not saved_ - to see how each piece of information you provided impacts your credit score.

                Or if you prefer just select one of the three random profiles to fill the form with their information! And don't forget to click the button `Run the numbers!` on the sidebar.
    ''')

    profile = st.radio('Choose a profile:', options=['Avery', 'Jayden', 'Alex'], horizontal=True)
    if profile == 'Avery':
        age_default = 18
        annual_income_default = 15000.00
        accounts_default = 0
        credit_cards_default = 10
        delayed_payments_default = 5
        credit_card_ratio_default = 43.00
        emi_monthly_default = 0.00
        credit_history_default = 4
        loans_default = ['Student Loan']
        missed_payment_default = 0
        minimum_payment_default = 0
    elif profile == 'Jayden':
        age_default = 30
        annual_income_default = 45000.00
        accounts_default = 3
        credit_cards_default = 2
        delayed_payments_default = 0
        credit_card_ratio_default = 30.00
        emi_monthly_default = 350.00
        credit_history_default = 144
        loans_default = ['Student Loan', 'Auto Loan']
        missed_payment_default = 0
        minimum_payment_default = 1
    elif profile == 'Alex':
        age_default = 42
        annual_income_default = 90000.00
        accounts_default = 2
        credit_cards_default = 1
        delayed_payments_default = 0
        credit_card_ratio_default = 17.43
        emi_monthly_default = 500.00
        credit_history_default = 288
        loans_default = ['Auto Loan', 'Mortgage Loan']
        missed_payment_default = 1
        minimum_payment_default = 1

    st.header('Credit Score Results')
    st.markdown(
        f'> Scored by: {MODEL_BADGES[selected_model_name]} **{selected_model_name}**'
    )

    col1, col2 = st.columns([3, 2])

    with col2:
        x1 = [0, 6, 0]
        x2 = [0, 4, 0]
        x3 = [0, 2, 0]
        y = ['0', '1', '2']

        f, ax = plt.subplots(figsize=(5, 2))

        p1 = sns.barplot(x=x1, y=y, color='#3EC300')
        p1.set(xticklabels=[], yticklabels=[])
        p1.tick_params(bottom=False, left=False)
        p2 = sns.barplot(x=x2, y=y, color='#FAA300')
        p2.set(xticklabels=[], yticklabels=[])
        p2.tick_params(bottom=False, left=False)
        p3 = sns.barplot(x=x3, y=y, color='#FF331F')
        p3.set(xticklabels=[], yticklabels=[])
        p3.tick_params(bottom=False, left=False)

        plt.text(0.7, 1.05, "POOR", horizontalalignment='left', size='medium', color='white', weight='semibold')
        plt.text(2.5, 1.05, "REGULAR", horizontalalignment='left', size='medium', color='white', weight='semibold')
        plt.text(4.7, 1.05, "GOOD", horizontalalignment='left', size='medium', color='white', weight='semibold')

        ax.set(xlim=(0, 6))
        sns.despine(left=True, bottom=True)

        figure = st.pyplot(f, width=5)

    with col1:
        placeholder = st.empty()

        if run:
            model = MODEL_OPTIONS[selected_model_name]()

            resp = {
                'age': age,
                'annual_income': annual_income,
                'accounts': accounts,
                'credit_cards': credit_cards,
                'delayed_payments': delayed_payments,
                'credit_card_ratio': credit_card_ratio,
                'emi_monthly': emi_monthly,
                'credit_history': credit_history,
                'loans': loans,
                'missed_payment': missed_payment,
                'minimum_payment': minimum_payment
            }
            output = transform_resp(resp)
            output = pd.DataFrame(output, index=[0])
            output.loc[:, :] = scaler.transform(output)

            credit_score = model.predict(output)[0]

            if credit_score == model.classes_[2]:
                st.balloons()
                t1 = plt.Polygon([[5, 0.5], [5.5, 0], [4.5, 0]], color='black')
                placeholder.markdown('Your credit score is **GOOD**! Congratulations!')
                st.markdown('This credit score indicates that this person is likely to repay a loan, so the risk of giving them credit is low.')
            elif credit_score == model.classes_[1]:
                t1 = plt.Polygon([[3, 0.5], [3.5, 0], [2.5, 0]], color='black')
                placeholder.markdown('Your credit score is **REGULAR**.')
                st.markdown('This credit score indicates that this person is likely to repay a loan, but can occasionally miss some payments. Meaning that the risk of giving them credit is medium.')
            elif credit_score == model.classes_[0]:
                t1 = plt.Polygon([[1, 0.5], [1.5, 0], [0.5, 0]], color='black')
                placeholder.markdown('Your credit score is **POOR**.')
                st.markdown('This credit score indicates that this person is unlikely to repay a loan, so the risk of lending them credit is high.')
            plt.gca().add_patch(t1)
            figure.pyplot(f)
            prob_fig, ax = plt.subplots()

            with st.expander('Click to see how certain the algorithm was'):
                plt.pie(model.predict_proba(output)[0], labels=['Poor', 'Regular', 'Good'], autopct='%.0f%%')
                st.pyplot(prob_fig)

            with st.expander('Click to see how much each feature weight'):
                importance = model.feature_importances_
                importance = pd.DataFrame(importance)
                columns = pd.DataFrame(['Age', 'Annual_Income', 'Num_Bank_Accounts',
                                        'Num_Credit_Card', 'Num_of_Delayed_Payment',
                                        'Credit_Utilization_Ratio', 'Total_EMI_per_month',
                                        'Credit_History_Age_Formated', 'Auto_Loan',
                                        'Credit-Builder_Loan', 'Personal_Loan', 'Home_Equity_Loan',
                                        'Mortgage_Loan', 'Student_Loan', 'Debt_Consolidation_Loan',
                                        'Payday_Loan', 'Missed_Payment_Day', 'Payment_of_Min_Amount_Yes'])

                importance = pd.concat([importance, columns], axis=1)
                importance.columns = ['importance', 'index']
                importance_fig = round(importance.set_index('index') * 100.00, 2)
                loan_cols = ['Auto_Loan', 'Credit-Builder_Loan', 'Personal_Loan',
                             'Home_Equity_Loan', 'Mortgage_Loan', 'Student_Loan',
                             'Debt_Consolidation_Loan', 'Payday_Loan']

                Loans = importance_fig.loc[loan_cols].sum().reset_index()
                Loans['index'] = 'Loans'
                Loans.columns = ['index', 'importance']
                importance_fig = importance_fig.drop(loan_cols, axis=0).reset_index()
                importance_fig = pd.concat([importance_fig, Loans], axis=0)
                importance_fig.sort_values(by='importance', ascending=True, inplace=True)

                importance_figure, ax = plt.subplots()
                bars = ax.barh('index', 'importance', data=importance_fig)
                ax.bar_label(bars)
                plt.ylabel('')
                plt.xlabel('')
                plt.xlim(0, 20)
                sns.despine(right=True, top=True)
                st.pyplot(importance_figure)

# ===========================================================================
# TAB 2 – Model Performance Report
# ===========================================================================
with tab_report:
    # ── Header ───────────────────────────────────────────────────────────────
    st.header('📊 Model Performance Report')
    st.markdown(
        'A side-by-side comparison of **Tuned Random Forest** vs **Tuned XGBoost** '
        'on the held-out test set. Models were optimised with **RandomizedSearchCV** '
        '(40 iterations · 3-fold CV · weighted F1 scoring) on a '
        '70 / 30 train-test split.'
    )

    # ── Load JSON ────────────────────────────────────────────────────────────
    try:
        metrics_data = load_metrics()
    except FileNotFoundError:
        st.error('`reports/model_metrics.json` not found. Run `optimize_models.py` first.')
        st.stop()

    models_info = metrics_data['models']
    rf_info  = models_info['Random Forest']
    xgb_info = models_info['XGBoost']
    dataset  = metrics_data['dataset']

    # ── Common colour palette ────────────────────────────────────────────────
    RF_COLOR  = '#2E86AB'   # steel blue  → Random Forest
    XGB_COLOR = '#F6AE2D'   # amber       → XGBoost

    MODEL_COLORS = {
        '🌲 Random Forest': RF_COLOR,
        '⚡ XGBoost':       XGB_COLOR,
    }

    # ── Dataset summary cards ────────────────────────────────────────────────
    st.markdown('#### Dataset Overview')
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('🗂️ Total Samples',    f"{dataset['total_samples']:,}")
    c2.metric('🏋️ Training Samples', f"{dataset['train_samples']:,}")
    c3.metric('🧪 Test Samples',     f"{dataset['test_samples']:,}")
    c4.metric('🔢 Features',          dataset['num_features'])

    st.markdown('---')

    # =========================================================================
    # SECTION 1 – Metric Comparison (grouped bar chart)
    # =========================================================================
    st.subheader('① Accuracy · Precision · Recall · F1-Score')
    st.caption('Higher is better for all metrics. Evaluated on the 30,000-sample held-out test set.')

    metric_labels = {
        'accuracy':  'Accuracy',
        'precision': 'Precision',
        'recall':    'Recall',
        'f1_score':  'F1-Score',
    }

    # Build long-form DataFrame
    metric_rows = []
    for model_name, info in [('🌲 Random Forest', rf_info), ('⚡ XGBoost', xgb_info)]:
        for key, label in metric_labels.items():
            metric_rows.append({
                'Model':   model_name,
                'Metric':  label,
                'Score':   info['metrics'][key],
                'Score %': round(info['metrics'][key] * 100, 2),
            })
    metrics_df = pd.DataFrame(metric_rows)

    # Grouped bar chart (xOffset = side-by-side grouping)
    base = alt.Chart(metrics_df).encode(
        x=alt.X('Metric:N',
                axis=alt.Axis(labelAngle=0, title=None, labelFontSize=13)),
        xOffset='Model:N',
        color=alt.Color(
            'Model:N',
            scale=alt.Scale(
                domain=list(MODEL_COLORS.keys()),
                range=list(MODEL_COLORS.values())
            ),
            legend=alt.Legend(title='Model', orient='top', labelFontSize=12, titleFontSize=12)
        ),
    )

    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=40).encode(
        y=alt.Y('Score:Q',
                scale=alt.Scale(domain=[0.70, 0.85]),
                axis=alt.Axis(format='.1%', title='Score', labelFontSize=12)),
        tooltip=[
            alt.Tooltip('Model:N',    title='Model'),
            alt.Tooltip('Metric:N',   title='Metric'),
            alt.Tooltip('Score %:Q',  format='.2f', title='Score (%)'),
        ],
    )

    # Value labels on top of bars
    text = base.mark_text(dy=-8, fontSize=11, fontWeight='bold').encode(
        y=alt.Y('Score:Q', scale=alt.Scale(domain=[0.70, 0.85])),
        text=alt.Text('Score %:Q', format='.2f'),
        color=alt.value('#333333'),
    )

    metrics_chart = (
        (bars + text)
        .properties(height=380)
        .configure_view(strokeWidth=0)
        .configure_axis(grid=False)
    )

    st.altair_chart(metrics_chart, use_container_width=True)

    # Raw numbers table (expandable)
    with st.expander('📋 Show raw metric values'):
        table_rows = []
        for metric_key, metric_label in metric_labels.items():
            rf_val  = rf_info['metrics'][metric_key]
            xgb_val = xgb_info['metrics'][metric_key]
            winner  = '🌲 RF' if rf_val >= xgb_val else '⚡ XGB'
            table_rows.append({
                'Metric':           metric_label,
                '🌲 Random Forest': f'{rf_val:.4f}',
                '⚡ XGBoost':       f'{xgb_val:.4f}',
                'Δ (RF − XGB)':     f'{rf_val - xgb_val:+.4f}',
                'Winner':           winner,
            })
        st.dataframe(
            pd.DataFrame(table_rows).set_index('Metric'),
            use_container_width=True
        )

    st.markdown('---')

    # =========================================================================
    # SECTION 2 – Top-5 Feature Importance (side-by-side horizontal bars)
    # =========================================================================
    st.subheader('② Top 5 Most Important Features')
    st.caption(
        'Importance scores are normalised across all 18 features. '
        'Bars show the relative contribution to each model\'s predictions.'
    )

    imp_col1, imp_col2 = st.columns(2, gap='large')

    def _top5_df(importance_dict):
        top5 = sorted(importance_dict.items(), key=lambda kv: kv[1], reverse=True)[:5]
        df = pd.DataFrame(top5, columns=['Feature', 'Importance'])
        df['Importance %'] = (df['Importance'] * 100).round(2)
        return df

    def _importance_chart(title, importance_dict, color):
        """Horizontal bar chart for top-5 features."""
        df = _top5_df(importance_dict)
        bar = (
            alt.Chart(df)
            .mark_bar(color=color, cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
            .encode(
                y=alt.Y('Feature:N',
                        sort='-x',
                        axis=alt.Axis(title=None, labelLimit=220, labelFontSize=12)),
                x=alt.X('Importance %:Q',
                        axis=alt.Axis(title='Importance (%)', format='.1f', labelFontSize=11)),
                tooltip=[
                    alt.Tooltip('Feature:N',       title='Feature'),
                    alt.Tooltip('Importance %:Q',  format='.2f', title='Importance (%)'),
                ],
            )
            .properties(
                title=alt.TitleParams(text=title, fontSize=14, fontWeight='bold', anchor='start', dy=-5),
                height=240,
            )
        )
        lbl = (
            alt.Chart(df)
            .mark_text(align='left', dx=4, fontSize=11)
            .encode(
                y=alt.Y('Feature:N', sort='-x'),
                x=alt.X('Importance %:Q'),
                text=alt.Text('Importance %:Q', format='.2f'),
                color=alt.value('#444444'),
            )
        )
        return (bar + lbl).configure_view(strokeWidth=0).configure_axis(grid=False)

    with imp_col1:
        st.altair_chart(
            _importance_chart('🌲 Random Forest — Top 5 Features', rf_info['feature_importances'], RF_COLOR),
            use_container_width=True,
        )

    with imp_col2:
        st.altair_chart(
            _importance_chart('⚡ XGBoost — Top 5 Features', xgb_info['feature_importances'], XGB_COLOR),
            use_container_width=True,
        )

    # Full importance table (expandable)
    with st.expander('📋 Show full feature importance table (all 18 features)'):
        rf_imp  = rf_info['feature_importances']
        xgb_imp = xgb_info['feature_importances']
        all_features = sorted(rf_imp.keys(), key=lambda k: rf_imp[k], reverse=True)
        full_rows = [
            {
                'Feature':               feat,
                '🌲 RF Importance (%)':  f'{rf_imp[feat] * 100:.2f}',
                '⚡ XGB Importance (%)': f'{xgb_imp.get(feat, 0) * 100:.2f}',
            }
            for feat in all_features
        ]
        st.dataframe(pd.DataFrame(full_rows).set_index('Feature'), use_container_width=True)

    st.markdown('---')

    # =========================================================================
    # SECTION 3 – Best Hyperparameters
    # =========================================================================
    st.subheader('③ Best Hyperparameters (from RandomizedSearchCV)')
    st.caption('Discovered via 40 iterations · 3-fold cross-validation · weighted F1 scoring objective.')

    hp_col1, hp_col2 = st.columns(2, gap='large')

    with hp_col1:
        st.markdown('**🌲 Random Forest**')
        rf_params_df = pd.DataFrame(
            [{'Parameter': k, 'Value': str(v)} for k, v in rf_info['best_params'].items()]
        ).set_index('Parameter')
        st.dataframe(rf_params_df, use_container_width=True)

    with hp_col2:
        st.markdown('**⚡ XGBoost**')
        xgb_params_df = pd.DataFrame(
            [{'Parameter': k, 'Value': f'{v:.6f}' if isinstance(v, float) else str(v)}
             for k, v in xgb_info['best_params'].items()]
        ).set_index('Parameter')
        st.dataframe(xgb_params_df, use_container_width=True)

    st.markdown('---')

    # ── Footer note ─────────────────────────────────────────────────────────
    st.caption(
        '📁 Metrics sourced from `reports/model_metrics.json` · '
        f"Training set: {dataset['train_samples']:,} samples · "
        f"Test set: {dataset['test_samples']:,} samples · "
        f"Classes: {dataset['class_labels']}"
    )