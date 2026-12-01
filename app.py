import streamlit as st
import pandas as pd, numpy as np, plotly.express as px, plotly.graph_objects as go
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from modules.helpers import load_sample, dataset_profile, infer_task, SAMPLES
from modules.preprocessing import clean_dataset, encode_dataset, scale_dataset
from modules.supervised import train_model, CLASSIFIERS, REGRESSORS, apply_threshold
from modules.clustering import prepare, cluster_data, elbow_scores, pca_transform
from modules.evaluation import compare_models
from utils.visualization import actual_predicted, scatter_2d

st.set_page_config(page_title='ML Lab | Intelligent Prediction & Analysis',page_icon='🧪',layout='wide',initial_sidebar_state='expanded')

CSS='''
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--bg:#080b14;--panel:#101626;--line:#202b43;--muted:#91a0ba;--text:#edf3ff;--cyan:#63e6e2;--violet:#9b8cff;--pink:#ff7ac8}
html,body,[class*="css"]{font-family:'Manrope',sans-serif;color:var(--text)}
.stApp{background:radial-gradient(ellipse at 75% 0%,rgba(91,83,190,.18),transparent 35%),radial-gradient(ellipse at 0% 25%,rgba(37,175,180,.10),transparent 30%),var(--bg)}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0e1525,#090e19);border-right:1px solid var(--line)}
[data-testid="stSidebar"] *{color:#dce6f8}
.block-container{padding-top:2rem;max-width:1500px}
.hero{padding:30px 34px;border:1px solid #283653;border-radius:24px;background:linear-gradient(115deg,rgba(22,35,60,.96),rgba(20,20,48,.83));position:relative;overflow:hidden;margin-bottom:24px;box-shadow:0 20px 70px rgba(0,0,0,.25)}
.hero:after{content:'';position:absolute;width:300px;height:300px;border-radius:50%;right:-70px;top:-150px;background:radial-gradient(circle,rgba(99,230,226,.25),transparent 68%);pointer-events:none}
.eyebrow{font-family:'DM Mono';letter-spacing:.16em;text-transform:uppercase;color:var(--cyan);font-size:11px}
.hero h1{font-size:clamp(30px,4vw,48px);line-height:1.08;margin:10px 0 12px;font-weight:800;letter-spacing:-.04em}
.hero p{color:#aebbd1;max-width:760px;margin:0;font-size:14px;line-height:1.7}
.glass-card{background:linear-gradient(145deg,rgba(19,29,49,.94),rgba(13,19,33,.94));border:1px solid #26334e;border-radius:18px;padding:18px 20px;box-shadow:0 10px 35px rgba(0,0,0,.14);height:100%}
.metric-label{font-size:11px;color:#9cabc4;text-transform:uppercase;letter-spacing:.12em;font-weight:700}.metric-value{font-size:29px;font-weight:800;letter-spacing:-.04em;margin-top:8px}.metric-note{font-size:11px;color:#8293ae;margin-top:3px}
.section-kicker{font-family:'DM Mono';color:var(--cyan);font-size:11px;letter-spacing:.14em;text-transform:uppercase;margin:18px 0 6px}
.section-title{font-size:24px;font-weight:800;letter-spacing:-.03em;margin:0 0 6px}.section-sub{color:#93a2bc;font-size:13px;margin-bottom:18px}
div[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px;overflow:hidden}
.stButton>button{border:1px solid #3d5679;border-radius:10px;background:linear-gradient(110deg,#273b5c,#253052);color:#eff7ff;font-weight:700;transition:.2s}
.stButton>button:hover{border-color:var(--cyan);color:white;transform:translateY(-1px);box-shadow:0 5px 22px #42d9d51c}
.stDownloadButton>button{border-radius:10px;border:1px solid #3d5679;background:#18253b;color:#eaf5ff}
[data-baseweb="select"]>div,[data-baseweb="input"]>div,textarea{background:#101a2c!important;border-color:#2b3b59!important;border-radius:10px!important}
label,.stMarkdown p{color:#c4cee0}
hr{border-color:#26334b}
div[data-testid="stTabs"] button{font-weight:700}
div[data-testid="stAlert"]{border-radius:12px}
.small-muted{font-size:12px;color:#8798b4}
.pill{display:inline-block;padding:5px 10px;border:1px solid #36506d;border-radius:30px;color:#9fe9e3;font-size:11px;margin-right:6px}
@media(max-width:700px){.hero{padding:24px 20px}.metric-value{font-size:24px}}
</style>'''
st.markdown(CSS,unsafe_allow_html=True)

PREMIUM_CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Space+Grotesk:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--bg:#070910;--panel:#0d1422;--panel2:#111b2d;--line:rgba(137,164,207,.16);--muted:#8292ad;--text:#eef4ff;--cyan:#65f2e3;--blue:#6e9dff;--violet:#a88bff;--pink:#f18bd2}
html,body,[class*="css"]{font-family:'Space Grotesk','Manrope',sans-serif}
.stApp{background:radial-gradient(ellipse at 80% -5%,rgba(76,91,210,.19),transparent 32%),radial-gradient(ellipse at 5% 28%,rgba(31,197,187,.09),transparent 30%),linear-gradient(145deg,#070910 0%,#080d18 52%,#080a13 100%);color:var(--text)}
.stApp:before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;opacity:.22;background-image:linear-gradient(rgba(128,159,205,.045) 1px,transparent 1px),linear-gradient(90deg,rgba(128,159,205,.045) 1px,transparent 1px);background-size:48px 48px;mask-image:linear-gradient(to bottom,black,transparent 88%)}
.block-container{padding-top:1.45rem!important;padding-bottom:4rem!important;max-width:1540px;position:relative;z-index:1}
[data-testid="stSidebar"]{background:linear-gradient(180deg,rgba(12,19,34,.98),rgba(7,11,20,.99));border-right:1px solid rgba(137,164,207,.13)}
[data-testid="stSidebar"]>div:first-child{padding-top:1.4rem}
[data-testid="stSidebar"] [data-testid="stRadio"] label{font-size:13px;font-weight:600;padding:4px 2px;color:#aab8ce}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{color:#fff}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2{font-family:'Space Grotesk';letter-spacing:-.04em}
[data-testid="stSidebar"] hr{border-color:rgba(137,164,207,.16)}
.hero{position:relative;overflow:hidden;padding:clamp(28px,4vw,54px);border-radius:28px;border:1px solid rgba(135,169,224,.22);background:linear-gradient(115deg,rgba(15,28,48,.96),rgba(17,19,44,.91) 56%,rgba(24,17,49,.88));box-shadow:0 24px 90px rgba(0,0,0,.32),inset 0 1px 0 rgba(255,255,255,.045);margin-bottom:25px;isolation:isolate}
.hero:before{content:"";position:absolute;z-index:-1;width:520px;height:520px;right:-130px;top:-300px;border-radius:50%;background:radial-gradient(circle,rgba(87,231,220,.23),rgba(101,119,255,.12) 36%,transparent 70%);filter:blur(8px);animation:orb 9s ease-in-out infinite alternate}
.hero:after{content:"";position:absolute;z-index:-1;inset:0;background:linear-gradient(110deg,transparent 20%,rgba(130,159,255,.055) 48%,transparent 72%);transform:translateX(-100%);animation:sweep 10s ease-in-out infinite}
@keyframes orb{to{transform:translate(-55px,55px) scale(1.12)}}@keyframes sweep{0%,65%{transform:translateX(-100%)}100%{transform:translateX(100%)}}
.eyebrow,.section-kicker{font-family:'DM Mono',monospace;letter-spacing:.18em;text-transform:uppercase;color:var(--cyan);font-size:10px;font-weight:500}
.hero h1{font-family:'Space Grotesk';font-size:clamp(35px,5vw,64px);line-height:1.02;max-width:850px;margin:17px 0 15px;font-weight:700;letter-spacing:-.065em;background:linear-gradient(100deg,#fff 5%,#d9e8ff 48%,#8dece5 90%);-webkit-background-clip:text;background-clip:text;color:transparent}
.hero p{color:#aabbd5;max-width:690px;margin:0;font-size:14px;line-height:1.85}
.glass-card{height:100%;position:relative;overflow:hidden;background:linear-gradient(145deg,rgba(17,28,47,.91),rgba(10,16,29,.94));border:1px solid rgba(134,163,207,.18);border-radius:19px;padding:20px 21px;box-shadow:0 14px 38px rgba(0,0,0,.17),inset 0 1px 0 rgba(255,255,255,.035);transition:transform .28s ease,border-color .28s ease,box-shadow .28s ease}
.glass-card:before{content:"";position:absolute;inset:0 auto auto 0;width:100%;height:1px;background:linear-gradient(90deg,transparent,rgba(105,239,226,.55),rgba(154,133,255,.42),transparent);opacity:.55}
.glass-card:hover{transform:translateY(-4px);border-color:rgba(101,242,227,.4);box-shadow:0 18px 48px rgba(0,0,0,.28),0 0 28px rgba(80,220,213,.055)}
.metric-label{font-family:'DM Mono';font-size:10px;color:#91a6c5;text-transform:uppercase;letter-spacing:.14em;font-weight:500}.metric-value{font-family:'Space Grotesk';font-size:32px;font-weight:700;letter-spacing:-.055em;margin-top:10px;background:linear-gradient(100deg,#fff,#a7e9e5);-webkit-background-clip:text;background-clip:text;color:transparent}.metric-note{font-size:11px;color:#7e91af;margin-top:4px}
.section-title{font-family:'Space Grotesk';font-size:25px;font-weight:700;letter-spacing:-.045em;margin:0 0 5px;color:#f0f5ff}.section-sub{color:#8798b4;font-size:13px;margin-bottom:18px;line-height:1.65}
.stButton>button,.stDownloadButton>button{border:1px solid rgba(118,160,213,.3);border-radius:11px;background:linear-gradient(110deg,rgba(31,57,85,.95),rgba(42,43,85,.95));color:#f1f8ff;font-weight:700;min-height:42px;transition:all .22s ease;box-shadow:inset 0 1px 0 rgba(255,255,255,.05)}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--cyan);color:white;transform:translateY(-2px);box-shadow:0 8px 28px rgba(70,222,213,.12)}
.stButton>button[kind="primary"]{background:linear-gradient(105deg,#176c78,#4351a1 65%,#664d9e);border-color:rgba(109,239,226,.5)}
[data-baseweb="select"]>div,[data-baseweb="input"]>div,textarea{background:#0d1728!important;border-color:rgba(132,163,207,.22)!important;border-radius:10px!important}
label,.stMarkdown p{color:#c3cfe2}
div[data-testid="stDataFrame"]{border:1px solid rgba(137,164,207,.18);border-radius:13px;overflow:hidden;background:#0c1422}
div[data-testid="stTabs"] button{font-weight:700;color:#aabbd5}
div[data-testid="stAlert"]{border-radius:13px}
[data-testid="stMetric"]{background:linear-gradient(145deg,rgba(17,28,47,.85),rgba(10,16,29,.9));border:1px solid rgba(134,163,207,.16);padding:15px 17px;border-radius:15px}
[data-testid="stPlotlyChart"]{border:1px solid rgba(134,163,207,.13);border-radius:16px;background:rgba(10,16,28,.55);padding:5px}
.small-muted{font-size:12px;color:#8798b4;line-height:1.65}.pill{display:inline-flex;align-items:center;gap:7px;padding:6px 11px;border:1px solid rgba(103,231,220,.3);border-radius:30px;color:#9cece4;font-family:'DM Mono';font-size:10px;letter-spacing:.08em;background:rgba(60,201,190,.06)}
.home-topline{display:flex;align-items:center;gap:9px;margin-bottom:20px;color:#91a4c1;font-family:'DM Mono';font-size:10px;letter-spacing:.14em;text-transform:uppercase}.live-dot{width:7px;height:7px;border-radius:50%;background:#68efc4;box-shadow:0 0 13px #68efc4;display:inline-block;animation:pulse 1.8s infinite}@keyframes pulse{50%{opacity:.35;box-shadow:0 0 3px #68efc4}}
.home-hero-grid{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(220px,.6fr);gap:20px;align-items:center}.hero-visual{min-height:220px;display:flex;align-items:center;justify-content:center;position:relative}.orbit{width:205px;height:205px;border:1px solid rgba(109,231,226,.23);border-radius:50%;position:relative;box-shadow:0 0 55px rgba(71,190,207,.08),inset 0 0 45px rgba(93,113,235,.08);animation:rotate 24s linear infinite}.orbit:before,.orbit:after{content:"";position:absolute;border:1px solid rgba(158,137,255,.27);border-radius:50%;inset:23px;transform:rotateX(65deg) rotate(35deg)}.orbit:after{inset:47px;transform:rotateY(65deg) rotate(-35deg);border-color:rgba(102,239,221,.4)}@keyframes rotate{to{transform:rotate(360deg)}}
.orbit-core{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:42px;filter:drop-shadow(0 0 18px rgba(105,237,224,.55))}.orbit-node{position:absolute;width:9px;height:9px;border-radius:50%;background:#78f1e2;box-shadow:0 0 17px #78f1e2}.orbit-node.n1{top:17px;left:48px}.orbit-node.n2{right:12px;top:105px;background:#a58cff;box-shadow:0 0 17px #a58cff}.orbit-node.n3{bottom:20px;left:90px;background:#76aaff;box-shadow:0 0 17px #76aaff}
.launch-card{min-height:185px;display:flex;flex-direction:column;justify-content:space-between}.launch-icon{font-size:25px;color:#7cebe1;margin-bottom:12px;text-shadow:0 0 18px rgba(99,230,226,.35)}.launch-title{font-size:19px;font-weight:700;letter-spacing:-.035em;color:#f1f5ff}.launch-desc{font-size:12px;color:#92a4bf;line-height:1.6;margin-top:7px}.launch-tag{font-family:'DM Mono';font-size:9px;color:#78dcd5;letter-spacing:.12em;text-transform:uppercase}
/* Sidebar navigation: compact, icon-led and softly highlighted like a dedicated app rail. */
[data-testid="stSidebar"] [data-testid="stSelectbox"]{margin-top:5px;margin-bottom:24px}
[data-testid="stSidebar"] [data-testid="stSelectbox"] label{font-family:'DM Mono',monospace!important;font-size:9px!important;letter-spacing:.16em!important;color:#8292ad!important;font-weight:600!important;margin:0 0 7px 7px!important}
.sidebar-caption{font-family:'DM Mono',monospace;font-size:9px;letter-spacing:.08em;color:#7788a5;margin:9px 0 23px 3px}
.sidebar-nav-heading{font-family:'DM Mono',monospace;font-size:9px;letter-spacing:.17em;color:#8292ad;font-weight:600;margin:0 0 10px 8px}
[data-testid="stSidebar"] [data-testid="stRadio"]>label{display:none}
[data-testid="stSidebar"] [data-testid="stRadio"]>div{gap:3px}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"]{gap:3px}
[data-testid="stSidebar"] [data-testid="stRadio"] label{display:flex;align-items:center;min-height:34px;padding:6px 10px!important;margin:0!important;border:1px solid transparent;border-radius:10px;transition:background .18s ease,border-color .18s ease,color .18s ease;font-size:12px!important;font-weight:600!important;color:#b7c4d8!important;line-height:1.25}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:rgba(117,143,190,.09);border-color:rgba(130,158,210,.13);color:#f5f8ff!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked){background:linear-gradient(105deg,rgba(104,65,205,.20),rgba(31,133,174,.13));border-color:rgba(151,123,255,.52);box-shadow:inset 0 0 0 1px rgba(123,103,230,.08),0 4px 18px rgba(54,43,119,.12);color:#f5f7ff!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label [data-testid="stMarkdownContainer"] p{font-size:12px!important;color:inherit!important;margin:0!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label div[role="radio"]{width:13px;height:13px;min-width:13px;border:1px solid #46546d;background:#111a2a;margin-right:8px}
[data-testid="stSidebar"] [data-testid="stRadio"] label div[role="radio"]:has(input:checked){border-color:#a98cff;background:radial-gradient(circle,#fff 0 25%,#9b72ff 32% 100%);box-shadow:0 0 11px rgba(157,111,255,.7)}
.sidebar-bottom-rule{height:1px;background:linear-gradient(90deg,transparent,rgba(137,164,207,.24),transparent);margin:24px 0 20px}
.sidebar-active-dataset{font-size:12px;color:#e3ebfa;padding:7px 0 1px}
.sidebar-footer{border-top:1px solid rgba(137,164,207,.10);margin-top:20px;padding-top:13px;font-size:10px!important;line-height:1.8}
[data-testid="stSidebar"] .stButton>button{background:linear-gradient(105deg,#713bd5,#246fc0);border:1px solid rgba(166,142,255,.35);border-radius:9px;min-height:36px;font-size:11px;letter-spacing:.01em;box-shadow:0 5px 20px rgba(80,65,190,.17)}
[data-testid="stSidebar"] .stButton>button:hover{background:linear-gradient(105deg,#824de6,#2585d6);box-shadow:0 7px 24px rgba(88,83,216,.28)}
@media(max-width:850px){.home-hero-grid{grid-template-columns:1fr}.hero-visual{display:none}.hero{padding:25px 22px}.metric-value{font-size:26px}}
</style>
"""
st.markdown(PREMIUM_CSS,unsafe_allow_html=True)


if 'df' not in st.session_state:
    df,task,bunch=load_sample('Iris'); st.session_state.df=df; st.session_state.task=task; st.session_state.dataset_name='Iris'; st.session_state.last_model=None; st.session_state.comparisons={}

def hero(kicker,title,desc):
    st.markdown(f'<div class="hero"><div class="eyebrow">{kicker}</div><h1>{title}</h1><p>{desc}</p></div>',unsafe_allow_html=True)
def section(title,sub=''):
    st.markdown(f'<div class="section-title">{title}</div><div class="section-sub">{sub}</div>',unsafe_allow_html=True)
def metric(label,value,note=''):
    st.markdown(f'<div class="glass-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',unsafe_allow_html=True)
def current_df(): return st.session_state.df

def choose_sidebar_dataset():
    selected = st.session_state.get('sidebar_dataset', 'Iris')
    if selected != st.session_state.dataset_name:
        d, task, _ = load_sample(selected)
        st.session_state.df = d
        st.session_state.task = task
        st.session_state.dataset_name = selected
        st.session_state.last_model = None
        st.session_state.comparisons = {}

with st.sidebar:
    # Keep the original ML LAB identity while giving the sidebar a clearer hierarchy.
    st.markdown('## ✳ ML LAB')
    st.markdown('<span class="pill">INTELLIGENT ANALYTICS</span>',unsafe_allow_html=True)
    st.markdown('<div class="sidebar-caption">RESEARCH  /  EXPERIMENT  /  DISCOVER</div>',unsafe_allow_html=True)

    if 'sidebar_dataset' not in st.session_state:
        st.session_state.sidebar_dataset = st.session_state.dataset_name if st.session_state.dataset_name in SAMPLES else 'Iris'
    st.selectbox('DATASET', list(SAMPLES.keys()), key='sidebar_dataset', on_change=choose_sidebar_dataset)

    pages=['Home / Overview','Dataset Explorer','Data Preprocessing','Supervised Learning','Regression Analysis','Logistic Regression','Unsupervised Learning','PCA Visualization','Model Evaluation','ML Concepts','About the Project']
    page_icons={
        'Home / Overview':'🏡  Overview', 'Dataset Explorer':'📂  Dataset Explorer',
        'Data Preprocessing':'🖌️  Data Preprocessing', 'Supervised Learning':'🎯  Supervised Learning',
        'Regression Analysis':'📈  Regression Analysis', 'Logistic Regression':'🔵  Logistic Regression',
        'Unsupervised Learning':'🧩  Unsupervised Learning', 'PCA Visualization':'🧬  PCA Visualization',
        'Model Evaluation':'⚖️  Model Evaluation', 'ML Concepts':'📚  ML Concepts',
        'About the Project':'ℹ️  About the Project'
    }
    st.markdown('<div class="sidebar-nav-heading">NAVIGATION</div>',unsafe_allow_html=True)
    page=st.radio('NAVIGATION',pages,label_visibility='collapsed',key='WORKSPACE',format_func=lambda value: page_icons[value])

    st.markdown('<div class="sidebar-bottom-rule"></div>',unsafe_allow_html=True)
    st.markdown('**ACTIVE DATASET**')
    st.markdown(f'<div class="sidebar-active-dataset">📊 &nbsp;{st.session_state.dataset_name}</div>',unsafe_allow_html=True)
    st.caption(f"{len(current_df()):,} rows · {current_df().shape[1]} columns")
    if st.button('↺  Reset session',use_container_width=True):
        d,t,_=load_sample('Iris'); st.session_state.df=d; st.session_state.task=t; st.session_state.dataset_name='Iris'; st.session_state.last_model=None; st.session_state.comparisons={}; st.session_state.sidebar_dataset='Iris'; st.rerun()
    st.markdown('<div class="small-muted sidebar-footer">ML Lab · Academic Capstone<br>Built with Python & Scikit-learn</div>',unsafe_allow_html=True)

df=current_df()
if page=='Home / Overview':
    p=dataset_profile(df)
    st.markdown('<div class="home-topline"><span class="live-dot"></span> ML LAB / INTELLIGENCE WORKSPACE <span style="opacity:.45">—</span> SESSION ACTIVE</div>',unsafe_allow_html=True)
    st.markdown('''<div class="hero"><div class="home-hero-grid"><div><div class="eyebrow">THE MACHINE LEARNING PLAYGROUND</div><h1>Make data.<br>Make discoveries.</h1><p>From raw datasets to trained models — explore the mechanics of machine learning in one interactive research workspace. Experiment, visualize, compare, and understand every result.</p><div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:22px"><span class="pill">✦ REAL MODEL TRAINING</span><span class="pill">⌁ LIVE VISUAL ANALYTICS</span><span class="pill">◈ LEARN BY DOING</span></div></div><div class="hero-visual"><div class="orbit"><div class="orbit-core">✳</div><i class="orbit-node n1"></i><i class="orbit-node n2"></i><i class="orbit-node n3"></i></div></div></div></div>''',unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">YOUR DATA AT A GLANCE</div>',unsafe_allow_html=True)
    cols=st.columns(4)
    stats=[('OBSERVATIONS',f"{p['rows']:,}",'rows currently loaded'),('FEATURES',f"{p['columns']-1:,}",'available input columns'),('MISSING VALUES',f"{p['missing']:,}",'needs attention' if p['missing'] else 'dataset looks complete'),('MODEL TOOLKIT','07','algorithms ready to run')]
    for c,(a,b,n) in zip(cols,stats):
        with c: metric(a,b,n)
    st.markdown('<div class="section-kicker">PICK YOUR NEXT EXPERIMENT</div>',unsafe_allow_html=True)
    section('Where do you want to begin?','Choose a lab. Every experiment runs on your active dataset and produces real, inspectable results.')
    cards=st.columns(3)
    launch=[('⌁','01 / DATA INTELLIGENCE','Explore your data','Understand distributions, correlations, missing values and the shape of your dataset.','Dataset Explorer'),('◈','02 / MODEL STUDIO','Train a model','Fit classification or regression algorithms, inspect predictions and evaluate performance.','Supervised Learning'),('◎','03 / PATTERN DISCOVERY','Reveal hidden groups','Use clustering and dimensionality reduction to uncover structure in unlabeled data.','Unsupervised Learning')]
    for c,(ico,tag,title,desc,target) in zip(cards,launch):
        with c:
            st.markdown(f'<div class="glass-card launch-card"><div><div class="launch-icon">{ico}</div><div class="launch-tag">{tag}</div><div class="launch-title">{title}</div><div class="launch-desc">{desc}</div></div></div>',unsafe_allow_html=True)
            if st.button('ENTER LAB  ↗',key='go'+target,use_container_width=True): st.session_state['WORKSPACE']=target; st.rerun()
    st.markdown('<div class="section-kicker">CURRENT DATASET</div>',unsafe_allow_html=True)
    section(f'{st.session_state.dataset_name} · dataset snapshot','A quick look at the records currently powering your experiments.')
    left,right=st.columns([1.05,.95])
    with left:
        st.dataframe(df.head(7),use_container_width=True,height=285)
    with right:
        numeric=df.select_dtypes(include=np.number).columns.tolist()
        if numeric:
            chosen=numeric[:min(4,len(numeric))]
            fig=px.histogram(df[chosen].melt(var_name='Feature',value_name='Value'),x='Value',color='Feature',facet_col='Feature',facet_col_wrap=2,template='plotly_dark',title='Feature distribution overview')
            fig.update_layout(height=285,margin=dict(l=8,r=8,t=45,b=8),paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',font_color='#b9c8df',showlegend=False)
            st.plotly_chart(fig,use_container_width=True)
        else:
            st.info('Load a dataset with numeric columns to see feature distributions.')
    st.markdown('<div class="small-muted" style="text-align:center;padding:22px 0 4px">ML LAB · INTELLIGENT PREDICTION & ANALYSIS SYSTEM <span style="color:#65f2e3">✦</span> BUILT FOR EXPERIMENTATION</div>',unsafe_allow_html=True)

elif page=='Dataset Explorer':
    hero('DATA INTAKE','Know your dataset before you model.','Load a built-in benchmark or upload a CSV. Inspect data types, descriptive statistics, missing values, duplicates and feature relationships.')
    a,b=st.columns([1,1]);
    with a:
        sample=st.selectbox('Built-in dataset',list(SAMPLES.keys()),index=list(SAMPLES).index(st.session_state.dataset_name) if st.session_state.dataset_name in SAMPLES else 0)
        if st.button('Load selected sample',use_container_width=True):
            d,t,_=load_sample(sample); st.session_state.df=d; st.session_state.task=t; st.session_state.dataset_name=sample; st.session_state.last_model=None; st.rerun()
    with b:
        up=st.file_uploader('Or upload your CSV file',type=['csv'])
        if up is not None and st.button('Load uploaded CSV',use_container_width=True):
            try:
                uploaded=pd.read_csv(up); st.session_state.df=uploaded; st.session_state.dataset_name=up.name; st.session_state.task='unknown'; st.session_state.last_model=None; st.rerun()
            except Exception as e: st.error(f'Could not read this CSV: {e}')
    p=dataset_profile(df); cc=st.columns(5)
    for c,(k,v) in zip(cc,[('Rows',p['rows']),('Columns',p['columns']),('Numeric',p['numeric']),('Categorical',p['categorical']),('Missing',p['missing'])]):
        with c: metric(k,v)
    section('Dataset preview','First 15 records of the active dataset.')
    st.dataframe(df.head(15),use_container_width=True)
    x,y=st.columns(2)
    with x: st.markdown('**Column information**'); st.dataframe(pd.DataFrame({'Column':df.columns,'Type':[str(t) for t in df.dtypes],'Missing':df.isna().sum().values,'Unique':df.nunique().values}),use_container_width=True,hide_index=True)
    with y: st.markdown('**Descriptive statistics**'); st.dataframe(df.describe(include='all').T.fillna('—'),use_container_width=True)
    numeric=df.select_dtypes(include=np.number).columns.tolist()
    if numeric:
        c1,c2=st.columns(2)
        with c1: col=st.selectbox('Distribution column',numeric); st.plotly_chart(px.histogram(df,x=col,marginal='box',title=f'{col} distribution',template='plotly_dark'),use_container_width=True)
        with c2:
            if len(numeric)>1: st.plotly_chart(px.imshow(df[numeric].corr(),text_auto='.2f',color_continuous_scale='Tealgrn',title='Feature correlation',template='plotly_dark'),use_container_width=True)
    st.download_button('Download active dataset CSV',df.to_csv(index=False).encode(),file_name='ml_lab_dataset.csv',mime='text/csv')

elif page=='Data Preprocessing':
    hero('DATA PREPARATION','Clean inputs. Build reliable models.','Experiment with missing-value handling, duplicate removal, categorical encoding and feature scaling. Transformations are previewed first; apply them to update the active dataset.')
    section('1 · Clean the dataset','Missing numeric values use a selected statistic; categorical values use the mode.')
    strategy=st.selectbox('Missing-value strategy',['Median / mode','Mean / mode','Fill with zero']); remove=st.checkbox('Remove duplicate rows',True)
    cleaned,info=clean_dataset(df,strategy,remove)
    x,y,z=st.columns(3)
    with x: metric('ROWS BEFORE',len(df))
    with y: metric('ROWS AFTER',len(cleaned))
    with z: metric('DUPLICATES REMOVED',info['duplicates_removed'])
    st.markdown('**Cleaned preview**'); st.dataframe(cleaned.head(8),use_container_width=True)
    st.divider(); section('2 · Encode categorical features','One-hot encoding creates indicator columns. Label encoding maps categories to integer labels.')
    cats=cleaned.select_dtypes(exclude=np.number).columns.tolist()
    selected=st.multiselect('Categorical columns to encode',cats,default=cats)
    enc=st.radio('Encoding method',['One-hot encoding','Label encoding'],horizontal=True)
    encoded=encode_dataset(cleaned,selected,enc)
    st.caption(f'Encoded shape: {encoded.shape[0]} rows × {encoded.shape[1]} columns'); st.dataframe(encoded.head(6),use_container_width=True)
    st.divider(); section('3 · Scale numerical features','Standardization centers features around zero. Min-max normalization maps values to [0, 1].')
    nums=encoded.select_dtypes(include=np.number).columns.tolist(); scale_cols=st.multiselect('Columns to scale',nums,default=nums)
    scaling=st.radio('Scaling method',['Standardization (z-score)','Normalization (min-max)'],horizontal=True)
    scaled=scale_dataset(encoded,scale_cols,scaling)
    st.dataframe(scaled.head(6),use_container_width=True)
    l,r=st.columns(2)
    with l:
        if st.button('Apply all transformations',type='primary',use_container_width=True): st.session_state.df=scaled; st.session_state.dataset_name+=' · processed'; st.session_state.last_model=None; st.success('Preprocessing applied to active dataset.'); st.rerun()
    with r: st.download_button('Download processed CSV',scaled.to_csv(index=False).encode(),file_name='processed_dataset.csv',mime='text/csv',use_container_width=True)

elif page in ['Supervised Learning','Regression Analysis','Logistic Regression']:
    is_reg=page=='Regression Analysis'; is_log=page=='Logistic Regression'
    title='Regression analysis' if is_reg else 'Logistic regression' if is_log else 'Supervised learning'
    hero('MODEL TRAINING',title.title()+'.','Select features and a target, configure the train-test split, and train a real model. Preprocessing is fitted only on training data to prevent leakage.')
    if df.shape[1]<2: st.error('Dataset needs at least two columns.'); st.stop()
    target=st.selectbox('Target variable',df.columns,index=len(df.columns)-1)
    features=st.multiselect('Input features',[c for c in df.columns if c!=target],default=[c for c in df.select_dtypes(include=np.number).columns if c!=target][:min(4,len(df.columns)-1)])
    if is_reg: alg='Linear Regression'; options=['Linear Regression']; classification=False
    elif is_log: alg='Logistic Regression'; options=['Logistic Regression']; classification=True
    else:
        task=infer_task(df[target]); options=list(CLASSIFIERS) if task=='classification' else ['Linear Regression']; alg=st.selectbox('Algorithm',options)
        classification=alg in CLASSIFIERS
    c1,c2,c3=st.columns(3)
    with c1: test=st.slider('Test data (%)',10,40,20,5)/100
    with c2: seed=st.number_input('Random seed',0,9999,42)
    with c3: threshold=st.slider('Probability threshold',0.10,0.90,0.50,0.05) if classification and alg=='Logistic Regression' and df[target].nunique()==2 else 0.5
    if classification and df[target].nunique()>20: st.warning('The selected target has many unique values. Check that this is a classification problem.')
    if is_log and df[target].nunique()!=2: st.warning('Logistic Regression module is configured for binary classification. Choose a target with exactly two classes (for example Breast Cancer).')
    if st.button('⚡ Train model',type='primary',use_container_width=True):
        try:
            if is_log and df[target].nunique()!=2: raise ValueError('Logistic Regression module requires exactly two target classes. Load Breast Cancer or select a binary target.')
            if not features: raise ValueError('Select at least one input feature.')
            if is_reg and not pd.api.types.is_numeric_dtype(df[target]): raise ValueError('Linear Regression requires a numeric target column.')
            result=train_model(df,features,target,alg,test,int(seed),threshold); result['target']=target; result['features']=features; result['threshold']=threshold
            st.session_state.last_model=result; st.success(f'{alg} trained successfully on {len(result["y_test"])} held-out test rows.')
        except Exception as e: st.error(f'Model could not be trained: {e}')
    result=st.session_state.last_model
    if result and result.get('algorithm')==alg and result.get('target')==target:
        st.divider(); section('Evaluation results','Metrics below are calculated on held-out test data, not the training set.')
        if classification and alg=='Logistic Regression' and len(result['labels'])==2:
            newpred,prob=apply_threshold(result,threshold)
            if newpred is not None:
                from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
                result['predictions']=newpred; result['metrics']={'Accuracy':accuracy_score(result['y_test'],newpred),'Precision':precision_score(result['y_test'],newpred,average='binary',pos_label=result['labels'][1],zero_division=0),'Recall':recall_score(result['y_test'],newpred,average='binary',pos_label=result['labels'][1],zero_division=0),'F1-score':f1_score(result['y_test'],newpred,average='binary',pos_label=result['labels'][1],zero_division=0)}
                st.caption(f'Current threshold: {threshold:.2f} · positive class: {result["labels"][1]}')
        metrics=result['metrics']; cols=st.columns(len(metrics))
        for c,(k,v) in zip(cols,metrics.items()):
            with c: metric(k,f'{v:.3f}')
        l,r=st.columns(2)
        with l: st.plotly_chart(actual_predicted(result['y_test'],result['predictions'],classification),use_container_width=True)
        with r:
            if classification:
                cm=result.get('confusion'); labels=result.get('labels')
                if alg=='Logistic Regression' and len(labels)==2: cm=__import__('sklearn.metrics').metrics.confusion_matrix(result['y_test'],result['predictions'],labels=labels)
                fig=px.imshow(cm,x=[str(x) for x in labels],y=[str(x) for x in labels],text_auto=True,color_continuous_scale='Tealgrn',title='Confusion matrix · actual vs predicted',labels={'x':'Predicted','y':'Actual'},template='plotly_dark'); st.plotly_chart(fig,use_container_width=True)
            else:
                resid=np.asarray(result['y_test'])-np.asarray(result['predictions']); st.plotly_chart(px.histogram(x=resid,title='Residual distribution',labels={'x':'Residual'},template='plotly_dark'),use_container_width=True)
        pred_df=pd.DataFrame({'Actual':result['y_test'].values,'Predicted':result['predictions']},index=result['y_test'].index)
        if 'probabilities' in result and classification:
            probs=result['pipeline'].predict_proba(result['X_test']); pred_df['Probability · positive class']=probs[:,1] if probs.shape[1]==2 else probs.max(axis=1)
        st.markdown('**Test-set predictions**'); st.dataframe(pred_df,use_container_width=True)
        st.download_button('Download predictions CSV',pred_df.to_csv().encode(),file_name='model_predictions.csv',mime='text/csv')
        if classification and alg=='Logistic Regression' and len(result['labels'])==2:
            x=np.linspace(-8,8,200); sigmoid=1/(1+np.exp(-x)); st.plotly_chart(px.line(x=x,y=sigmoid,title='Sigmoid function · σ(z) = 1 / (1 + e⁻ᶻ)',labels={'x':'z','y':'Probability'},template='plotly_dark'),use_container_width=True)
    elif result: st.info('Train the currently selected model to refresh its results.')

elif page=='Unsupervised Learning':
    hero('PATTERN DISCOVERY','Find structure without labels.','Use K-Means or hierarchical clustering to discover groups in unlabeled data. Explore cluster assignments, the Elbow Method and Silhouette Score.')
    nums=[c for c in df.select_dtypes(include=np.number).columns.tolist() if c.lower() not in ('target','label','class')]
    if len(nums)<2: st.warning('Clustering requires at least two numeric columns. Use preprocessing or load a sample dataset.'); st.stop()
    features=st.multiselect('Numeric features',nums,default=nums[:min(5,len(nums))]); alg=st.radio('Clustering algorithm',['K-Means','Hierarchical Clustering'],horizontal=True); k=st.slider('Number of clusters',2,min(10,max(2,len(df)-1)),3)
    if st.button('Discover clusters',type='primary'):
        try:
            X=prepare(df[features]); labels,score,model=cluster_data(X,alg,k); st.session_state.cluster_result=(X,labels,score,features,alg,k); st.success('Clustering completed.')
        except Exception as e: st.error(str(e))
    if st.session_state.get('cluster_result'):
        X,labels,score,features,alg,k=st.session_state.cluster_result
        a,b=st.columns(2)
        with a: metric('SILHOUETTE SCORE',f'{score:.3f}' if np.isfinite(score) else 'N/A','higher is generally better; range −1 to 1')
        with b: metric('CLUSTERS FOUND',len(np.unique(labels)),f'{alg} · k={k}')
        coords,_,_=pca_transform(X); st.plotly_chart(scatter_2d(coords[:,0],coords[:,1],pd.Series(labels), 'Cluster map · PCA projection'),use_container_width=True)
        st.dataframe(pd.DataFrame({'Row':df.index,'Cluster':labels}),use_container_width=True)
    st.divider(); section('Elbow method','Compare within-cluster sum of squares (inertia). Look for the bend where adding clusters gives diminishing returns.')
    if st.button('Calculate elbow curve'):
        try: st.session_state.elbow=elbow_scores(prepare(df[features]))
        except Exception as e: st.error(str(e))
    if st.session_state.get('elbow'): st.plotly_chart(px.line(x=[x[0] for x in st.session_state.elbow],y=[x[1] for x in st.session_state.elbow],markers=True,title='Elbow curve · inertia vs number of clusters',labels={'x':'Number of clusters (k)','y':'Inertia'},template='plotly_dark'),use_container_width=True)

elif page=='PCA Visualization':
    hero('DIMENSIONALITY REDUCTION','See complex data in two dimensions.','Principal Component Analysis transforms correlated numeric features into a smaller set of components while preserving as much variance as possible.')
    nums=[c for c in df.select_dtypes(include=np.number).columns.tolist() if c.lower() not in ('target','label','class')]; features=st.multiselect('Features for PCA',nums,default=nums[:min(8,len(nums))])
    if len(features)<2: st.info('Choose at least two numeric features.'); st.stop()
    X=prepare(df[features]); coords,variance,model=pca_transform(X)
    color_col=st.selectbox('Color points by (optional)', ['None']+df.columns.tolist()); color=df[color_col].astype(str) if color_col!='None' else pd.Series(['Dataset']*len(df))
    st.plotly_chart(scatter_2d(coords[:,0],coords[:,1],color,'PCA projection · first two principal components'),use_container_width=True)
    a,b,c=st.columns(3)
    with a: metric('PC 1 VARIANCE',f'{variance[0]*100:.1f}%')
    with b: metric('PC 2 VARIANCE',f'{variance[1]*100:.1f}%')
    with c: metric('TOTAL PRESERVED',f'{variance.sum()*100:.1f}%')
    st.plotly_chart(px.bar(x=['PC1','PC2'],y=variance*100,title='Explained variance ratio',labels={'x':'Component','y':'Variance explained (%)'},template='plotly_dark'),use_container_width=True)
    st.markdown('**Transformed coordinates**'); st.dataframe(pd.DataFrame(coords,columns=['PC1','PC2']),use_container_width=True)

elif page=='Model Evaluation':
    hero('MODEL BENCHMARKING','Compare models on the same test split.','Run multiple compatible algorithms against the same target and feature set. Classification and regression metrics are kept separate to make comparisons meaningful.')
    target=st.selectbox('Target variable',df.columns,index=len(df.columns)-1); features=st.multiselect('Input features',[c for c in df.columns if c!=target],default=[c for c in df.select_dtypes(include=np.number).columns if c!=target][:min(4,len(df.columns)-1)])
    task=infer_task(df[target]); algorithms=list(CLASSIFIERS) if task=='classification' else list(REGRESSORS)
    selected=st.multiselect('Algorithms to compare',algorithms,default=algorithms)
    test=st.slider('Test split (%)',10,40,20,5)/100
    if st.button('Run model comparison',type='primary'):
        if not selected: st.warning('Select at least one algorithm.')
        else:
            rows,results=compare_models(df,features,target,selected,test); st.session_state.comparisons={'rows':rows,'results':results,'task':task}
    comp=st.session_state.get('comparisons')
    if comp and comp.get('task')==task:
        table=pd.DataFrame(comp['rows']); st.dataframe(table,use_container_width=True,hide_index=True)
        metrics=[m for m in table.columns if m!='Algorithm' and m!='Error']
        if metrics:
            long=table.melt(id_vars='Algorithm',value_vars=metrics,var_name='Metric',value_name='Score'); st.plotly_chart(px.bar(long,x='Algorithm',y='Score',color='Metric',barmode='group',title='Model performance comparison',template='plotly_dark'),use_container_width=True)
        st.caption('All models use a held-out test split. For classification, weighted averages are used to account for class imbalance.')
    elif comp: st.info('Run a new comparison for the current target type.')

elif page=='ML Concepts':
    hero('LEARNING CENTER','Understand the ideas behind the models.','Concise theory, intuition, core mathematics and practical guidance for the algorithms implemented in ML Lab.')
    concepts={
    'Linear Regression':('Predicts a continuous value by fitting a linear relationship between input features and a numeric target.','Finds coefficients that minimize the sum of squared residuals.','ŷ = β₀ + β₁x₁ + … + βₙxₙ','House-price estimation, sales forecasting and demand prediction.','Fast and interpretable; sensitive to outliers and non-linear relationships.','Use when the target is continuous and a roughly linear relationship is plausible.'),
    'Logistic Regression':('A classification algorithm that estimates the probability of a class using a logistic (sigmoid) function.','Computes a weighted sum of features, then maps it to a probability between zero and one.','P(y=1|x) = 1 / (1 + e⁻ᶻ), where z = β₀ + βᵀx','Spam detection, disease screening and customer churn prediction.','Interpretable and efficient; linear decision boundary can underfit complex patterns.','Use for binary classification when probability estimates and interpretability matter.'),
    'K-Nearest Neighbors':('Classifies a sample based on the labels of its closest training examples.','Measures distance to training points and uses the majority class among the k nearest neighbors.','d(x,y) = √Σᵢ(xᵢ − yᵢ)²','Recommendation by similarity, pattern recognition and anomaly screening.','Simple and flexible; prediction can be slow and scaling is important.','Use for smaller datasets with meaningful distance between examples.'),
    'Decision Tree':('A tree of feature-based questions that splits data into increasingly pure groups.','Chooses splits that improve class purity, then predicts using the terminal leaf.','Gini = 1 − Σᵢ pᵢ²','Credit-risk rules, customer segmentation and medical decision support.','Easy to explain and handles non-linear boundaries; can overfit without constraints.','Use when interpretability and non-linear decision rules are useful.'),
    'K-Means':('An unsupervised algorithm that groups observations into k clusters.','Alternates between assigning each point to the nearest centroid and updating centroids.','Minimize Σₖ Σₓ∈Cₖ ||x − μₖ||²','Customer segmentation, image compression and grouping similar documents.','Efficient and intuitive; requires k and is sensitive to scale and outliers.','Use when clusters are compact and numeric distance is meaningful.'),
    'Hierarchical Clustering':('Builds a hierarchy of clusters by repeatedly merging nearby groups.','Agglomerative clustering starts with individual points and merges groups until the requested cluster count remains.','Merge clusters using a linkage distance (e.g. Ward).','Biology, taxonomy, document grouping and exploratory analysis.','Provides nested group structure; can be expensive on large datasets.','Use when exploring nested relationships or when a dendrogram-style hierarchy is useful.'),
    'Principal Component Analysis':('A dimensionality-reduction method that projects features onto orthogonal directions of maximum variance.','Centers/scales features, finds principal directions, and projects observations onto the leading components.','Z = XW; principal directions maximize projected variance.','Visualization, noise reduction and compact feature representation.','Reduces complexity; components may be hard to interpret and can discard useful low-variance signals.','Use to visualize or compress correlated numeric features.')}
    for name,(definition,how,formula,app,pros,use) in concepts.items():
        with st.expander(name,expanded=False):
            st.markdown(f"""**Definition**  
{definition}

**How it works**  
{how}

**Core idea / formula**  
`{formula}`

**Real-world application**  
{app}

**Advantages & limitations**  
{pros}

**When to use it**  
{use}""")
    st.info('Remember: good evaluation depends on a representative test set, sensible preprocessing and choosing metrics that match the task.')

else:
    hero('PROJECT DOCUMENTATION','A practical machine learning lab.','ML Lab demonstrates the end-to-end workflow of a basic applied machine learning project: data intake, preprocessing, training, evaluation and interpretation.')
    section('Project objectives','')
    st.markdown('''- Demonstrate supervised and unsupervised machine learning algorithms.
- Allow students to explore built-in datasets and upload CSV files.
- Apply preprocessing techniques and inspect their effect.
- Evaluate models using metrics appropriate to classification or regression.
- Make core ML concepts easier to understand through interactive visualizations.''')
    section('Technology stack','')
    st.markdown('**Python · Streamlit · Scikit-learn · Pandas · NumPy · Plotly · Matplotlib · Seaborn**')
    section('Architecture','')
    st.code('''ml-lab/
├── app.py                  # Streamlit interface and page routing
├── modules/                # Reusable ML logic
│   ├── helpers.py          # Sample datasets and profiling
│   ├── preprocessing.py    # Cleaning, encoding and scaling
│   ├── supervised.py       # Classification and regression pipelines
│   ├── clustering.py       # K-Means, hierarchical clustering and PCA
│   └── evaluation.py       # Multi-model comparison
├── utils/
│   └── visualization.py    # Plotly chart helpers
├── datasets/               # Sample CSV datasets
├── assets/                 # Optional local assets
├── requirements.txt
└── README.md''',language='text')
    section('Academic viva · suggested demonstration','')
    st.markdown('''1. Open **Dataset Explorer** and load Iris. Explain rows, features, target and data types.
2. Visit **Data Preprocessing**. Show missing-value handling, encoding and scaling; explain why scaling matters for distance-based models.
3. Train **KNN** or **Decision Tree** in Supervised Learning. Explain the train-test split and show the confusion matrix.
4. Open **Regression Analysis** with the Diabetes dataset. Explain MAE, MSE, RMSE and R².
5. Demonstrate **K-Means**, the Elbow Method and Silhouette Score.
6. Finish with **PCA Visualization** and **Model Evaluation**. Explain what each chart and metric tells you.''')
    section('Important implementation notes','')
    st.markdown('''- Numeric and categorical imputers and encoders are fitted inside Scikit-learn pipelines on the training split, preventing preprocessing leakage during supervised training.
- Classification metrics use weighted averaging to support multi-class datasets.
- Regression metrics are shown only for regression tasks; clustering uses Silhouette Score.
- PCA and clustering use numeric features and standardization for distance-sensitive analysis.
- Uploaded CSV data stays in the running Streamlit session; this project does not send it to a remote database.''')

st.markdown('<div style="margin-top:50px;padding:18px 0;border-top:1px solid #202b43;color:#7789a6;font-size:11px;display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap"><span>ML LAB · INTELLIGENT PREDICTION & ANALYSIS</span><span>Built for learning · Powered by Scikit-learn</span></div>',unsafe_allow_html=True)
