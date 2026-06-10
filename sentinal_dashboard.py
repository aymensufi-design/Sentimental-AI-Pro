import streamlit as st
import sqlite3, os, pickle, time, pandas as pd
from datetime import datetime
from logic_engine import clean_text, train_sentiment_model, predict_sentiment

# --- UI Config ---
st.set_page_config(page_title="Sentinal AI Pro", layout="wide")

# --- CSS FOR EXTREME GLOW ---
st.markdown("""
    <style>
    .stApp { background-color: #050000; color: white; }
    [data-testid="stSidebar"] { background-color: #120000 !important; border-right: 2px solid #ff1493 !important; }
    
    /* Neon Glow Card */
    .main-card { 
        background: rgba(35, 5, 5, 0.9); 
        padding: 30px; 
        border-radius: 15px; 
        border: 2px solid #ff1493 !important; 
        box-shadow: 0 0 25px #ff1493 !important;
        margin-bottom: 20px; 
    }
    
    /* Extreme Glowing Button */
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #ff1493, #8b0000) !important;
        color: white !important;
        border: 1px solid #ff1493 !important;
        border-radius: 10px !important;
        font-weight: bold !important;
        height: 3em !important;
        box-shadow: 0 0 15px #ff1493, 0 0 5px #ff1493 !important;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    div.stButton > button:hover {
        box-shadow: 0 0 35px #ff1493, 0 0 15px #ff1493 !important;
        transform: scale(1.02);
        color: white !important;
    }
    </style>
    """, unsafe_allow_html=True)

if 'user' not in st.session_state: st.session_state.user = None
def get_db(): return sqlite3.connect('sentinal_data.db')

# --- AUTH ---
if st.session_state.user is None:
    _, col, _ = st.columns([1, 1.5, 1])
    with col:
        st.markdown("<h1 style='text-align:center; color:#ff1493; text-shadow: 0 0 10px #ff1493;'>SENTINAL ACCESS</h1>", unsafe_allow_html=True)
        st.markdown('<div class="main-card">', unsafe_allow_html=True)
        t1, t2 = st.tabs(["LOGIN", "SIGNUP"])
        with t1:
            u = st.text_input("User ID", key="l_user")
            p = st.text_input("Passkey", type="password", key="l_pass")
            if st.button("INITIALIZE LOGIN"):
                res = get_db().execute("SELECT * FROM users WHERE username=? AND password=?", (u.strip(), p.strip())).fetchone()
                if res: 
                    st.session_state.user = u
                    st.rerun()
                else: st.error("Access Denied: Invalid Credentials")
        with t2:
            nu = st.text_input("New ID", key="s_user")
            np = st.text_input("New Pass", type="password", key="s_pass")
            if st.button("CREATE ACCOUNT"):
                try:
                    conn = get_db(); conn.execute("INSERT INTO users VALUES (?,?)", (nu.strip(), np.strip())); conn.commit()
                    st.success("Registration Successful!")
                except: st.error("Username already taken")
        st.markdown('</div>', unsafe_allow_html=True)

# --- MAIN APP ---
else:
    with st.sidebar:
        st.markdown(f"<h2 style='color:#ff1493; text-shadow: 0 0 5px #ff1493;'>OPERATOR: {st.session_state.user}</h2>", unsafe_allow_html=True)
        menu = st.radio("SYSTEM MENU", ["📊 ANALYSIS DASHBOARD", "📜 PERMANENT LOGS", "⚙️ SYSTEM CALIBRATION"])
        st.write("---")
        if st.button("TERMINATE SESSION"): 
            st.session_state.user = None
            st.rerun()

    if menu == "📊 ANALYSIS DASHBOARD":
        st.markdown("<h1 style='color:#ff1493;'>NEURAL ENGINE</h1>", unsafe_allow_html=True)
        st.markdown('<div class="main-card">', unsafe_allow_html=True)
        u_input = st.text_area("Input Text for Sentiment Analysis:", height=150)
        if st.button("EXECUTE ANALYSIS"):
            if os.path.exists('models/sentiment_model.pkl'):
                model = pickle.load(open('models/sentiment_model.pkl', 'rb'))
                tfidf = pickle.load(open('models/tfidf_vectorizer.pkl', 'rb'))
                
                # PREDICTION USING THE NEW FUNCTION
                res = predict_sentiment(u_input, model, tfidf)
                label = "POSITIVE 😍" if res == 1 else "NEGATIVE 😡"
                
                conn = get_db()
                conn.execute("INSERT INTO history VALUES (?,?,?,?)", 
                             (st.session_state.user, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), u_input, label))
                conn.commit()
                
                if res == 1:
                    st.success(f"SYSTEM RESULT: {label}")
                    st.balloons()
                else:
                    st.error(f"SYSTEM RESULT: {label}")
            else: st.warning("Engine Offline: Please calibrate the system.")
        st.markdown('</div>', unsafe_allow_html=True)

    elif menu == "📜 PERMANENT LOGS":
        st.header("Search Database History")
        d = st.date_input("Select Date")
        df = pd.read_sql("SELECT timestamp, review, sentiment FROM history WHERE username=? AND timestamp LIKE ?", 
                         get_db(), params=(st.session_state.user, f"{d}%"))
        if not df.empty: st.table(df)
        else: st.info("No records found for this date.")

    elif menu == "⚙️ SYSTEM CALIBRATION":
        st.header("Model Re-Training")
        st.markdown('<div class="main-card">', unsafe_allow_html=True)
        if st.button("🚀 RE-TRAIN NEURAL NETWORK"):
            with st.spinner("Analyzing Dataset..."):
                msg = train_sentiment_model('data/imdb_reviews.csv')
                st.success(msg)
        st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<div style='position:fixed; bottom:10px; right:15px; color:#ff1493; font-weight:bold;'>DEVELOPED BY AYMEN SUFI</div>", unsafe_allow_html=True)