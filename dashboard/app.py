
import sys
import sqlite3
from pathlib import Path
from datetime import datetime, timedelta

# Add the SmartBin_AI project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Backend imports
from backend.dashboard_controller import DashboardSmartBinController
# Other libraries
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SmartBin AI | Dashboard",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# PROJECT CONFIGURATION
# =========================================================
DATABASE_PATH = PROJECT_ROOT / "data" / "smartbin.db"

WASTE_CLASSES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

CHART_COLORS = [
    "#38BDF8",
    "#34D399",
    "#A78BFA",
    "#FBBF24",
    "#FB7185",
    "#94A3B8"
]


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #0B1120;
    color: #E5E7EB;
}

/* Main content spacing */
.block-container {
    padding-top: 1.7rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #111C30 0%,
        #0D1728 100%
    );
    border-right: 1px solid #26354D;
}

/* Sidebar text */
[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

/* Dashboard title */
.dashboard-title {
    font-size: 2.2rem;
    font-weight: 800;
    letter-spacing: -1px;
    color: #F8FAFC;
    margin-bottom: 0;
}

.dashboard-subtitle {
    font-size: 0.92rem;
    color: #94A3B8;
    margin-top: 5px;
}

/* Section heading */
.section-heading {
    font-size: 1.15rem;
    font-weight: 700;
    color: #F1F5F9;
    margin-top: 15px;
    margin-bottom: 12px;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(
        135deg,
        #17263D 0%,
        #111D31 100%
    );
    border: 1px solid #2A3B55;
    border-radius: 14px;
    padding: 19px 20px;
    min-height: 132px;
    box-shadow: 0 5px 18px rgba(0,0,0,0.15);
}

.metric-label {
    color: #9CAFC5;
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}

.metric-value {
    color: #F8FAFC;
    font-size: 2rem;
    font-weight: 800;
    margin-top: 8px;
}

.metric-caption {
    color: #94A3B8;
    font-size: 0.76rem;
    margin-top: 4px;
}

/* Accent colors */
.accent-blue {
    border-left: 4px solid #38BDF8;
}

.accent-green {
    border-left: 4px solid #34D399;
}

.accent-red {
    border-left: 4px solid #FB7185;
}

.accent-purple {
    border-left: 4px solid #A78BFA;
}

/* Panel */
.panel {
    background-color: #111D31;
    border: 1px solid #263850;
    border-radius: 14px;
    padding: 17px;
}

/* Status indicator */
.status-dot {
    display: inline-block;
    height: 9px;
    width: 9px;
    border-radius: 50%;
    background-color: #34D399;
    margin-right: 7px;
}

/* Footer */
.footer {
    color: #64748B;
    text-align: center;
    font-size: 0.78rem;
    padding: 25px 0 5px 0;
    border-top: 1px solid #26354D;
    margin-top: 30px;
}

/* Buttons */
.stButton button {
    border-radius: 9px;
    font-weight: 600;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid #263850;
    border-radius: 10px;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    color: #CBD5E1;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# DATABASE FUNCTIONS
# =========================================================

@st.cache_data(ttl=5)
def load_database_data():

    if not DATABASE_PATH.exists():
        return None, f"Database not found: {DATABASE_PATH}"

    try:

        connection = sqlite3.connect(DATABASE_PATH)

        query = """
        SELECT
            id,
            timestamp,
            waste_class,
            confidence,
            distance_cm,
            proximity,
            bin_full,
            decision,
            reason,
            lid_status
        FROM events
        ORDER BY id DESC
        """

        df = pd.read_sql_query(query, connection)

        connection.close()

        if not df.empty:

            df["timestamp"] = pd.to_datetime(
                df["timestamp"],
                errors="coerce"
            )

            df["confidence"] = pd.to_numeric(
                df["confidence"],
                errors="coerce"
            )

            df["distance_cm"] = pd.to_numeric(
                df["distance_cm"],
                errors="coerce"
            )

            df["bin_full"] = df["bin_full"].fillna(0).astype(int)

            df["decision"] = (
                df["decision"]
                .fillna("UNKNOWN")
                .astype(str)
                .str.upper()
            )

            df["waste_class"] = (
                df["waste_class"]
                .fillna("Unknown")
                .astype(str)
                .str.lower()
            )

            # Confidence is stored as a decimal (0 to 1).
            # Convert to percentage for display.
            df["confidence_percentage"] = (
                df["confidence"] * 100
            )

        return df, None

    except Exception as error:

        return None, str(error)


@st.cache_data(ttl=5)
def load_voice_analytics_data():

    empty_commands = pd.DataFrame()
    empty_evaluations = pd.DataFrame()

    if not DATABASE_PATH.exists():
        return empty_commands, empty_evaluations, "Database not found."

    try:
        with sqlite3.connect(DATABASE_PATH) as connection:

            command_df = pd.read_sql_query("""
                SELECT *
                FROM voice_command_logs
                ORDER BY id DESC
            """, connection)

            evaluation_df = pd.read_sql_query("""
                SELECT *
                FROM voice_evaluations
                ORDER BY id DESC
            """, connection)

        if not command_df.empty:
            command_df["timestamp"] = pd.to_datetime(
                command_df["timestamp"],
                errors="coerce"
            )

            numeric_columns = [
                "similarity",
                "threshold",
                "margin"
            ]

            for column in numeric_columns:
                command_df[column] = pd.to_numeric(
                    command_df[column],
                    errors="coerce"
                )

            command_df["command_accepted"] = (
                command_df["command_accepted"].fillna(0).astype(int)
            )

        if not evaluation_df.empty:
            evaluation_df["timestamp"] = pd.to_datetime(
                evaluation_df["timestamp"],
                errors="coerce"
            )

            numeric_columns = [
                "wer",
                "substitutions",
                "deletions",
                "insertions",
                "reference_words",
                "transcription_time"
            ]

            for column in numeric_columns:
                evaluation_df[column] = pd.to_numeric(
                    evaluation_df[column],
                    errors="coerce"
                )

        return command_df, evaluation_df, None

    except Exception as error:
        return empty_commands, empty_evaluations, str(error)


def refresh_database():

    load_database_data.clear()
    load_voice_analytics_data.clear()


# =========================================================
# CHART CONFIGURATION
# =========================================================

def configure_chart(fig, height=350):

    fig.update_layout(
        height=height,
        paper_bgcolor="#111D31",
        plot_bgcolor="#111D31",
        font=dict(
            color="#CBD5E1",
            family="Arial"
        ),
        margin=dict(
            l=15,
            r=15,
            t=45,
            b=20
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#CBD5E1")
        ),
        hoverlabel=dict(
            bgcolor="#1E293B",
            font_color="#FFFFFF"
        )
    )

    fig.update_xaxes(
        gridcolor="#263850",
        zerolinecolor="#263850"
    )

    fig.update_yaxes(
        gridcolor="#263850",
        zerolinecolor="#263850"
    )

    return fig


# =========================================================
# KPI CARD
# =========================================================

def metric_card(label, value, caption, accent):

    st.markdown(
        f"""
        <div class="metric-card {accent}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# HEADER
# =========================================================

def render_header():

    left, right = st.columns([3, 1])

    with left:

        st.markdown(
            '<div class="dashboard-title">'
            '♻️ SmartBin AI'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="dashboard-subtitle">'
            'INTELLIGENT WASTE RECOGNITION & MONITORING SYSTEM'
            '</div>',
            unsafe_allow_html=True
        )

    with right:

        st.markdown(
            f"""
            <div style="text-align:right; padding-top:12px;">
                <span class="status-dot"></span>
                <span style="color:#34D399; font-weight:600;">
                    Dashboard Active
                </span>
                <br>
                <span style="color:#94A3B8; font-size:12px;">
                    {datetime.now().strftime("%d %B %Y | %I:%M %p")}
                </span>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()


# =========================================================
# SIDEBAR
# =========================================================

def render_sidebar(df):

    with st.sidebar:

        st.markdown(
            """
            <div style="padding:10px 0 20px 0;">
                <div style="font-size:2rem;">♻️</div>
                <div style="font-size:1.3rem; font-weight:800;">
                    SMARTBIN AI
                </div>
                <div style="font-size:0.72rem; color:#94A3B8;">
                    WASTE INTELLIGENCE PLATFORM
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.divider()

        st.markdown("### Navigation")

        page = st.radio(
    "Select Dashboard Section",
    [
        "Overview",
        "Live System",
        "Analytics",
        "Interaction History",
        "System Information"
    ],
    label_visibility="collapsed"
)

        st.divider()

        st.markdown("### Database")

        st.caption(
            f"File: {DATABASE_PATH.name}"
        )

        st.caption(
            f"Total records: {len(df)}"
        )

        if st.button(
            "↻ Refresh Dashboard",
            width='stretch'
        ):

            refresh_database()
            st.rerun()

        st.divider()

        st.markdown("### Project Information")

        st.caption("Project: SmartBin AI")
        st.caption("AI: MobileNetV2")
        st.caption("Database: SQLite")
        st.caption("Frontend: Streamlit")
        st.caption("Hardware: Arduino Uno R3")

        st.divider()

        st.caption(
            "Developed as an AI Product Design and Development project."
        )

    return page


# =========================================================
# OVERVIEW PAGE
# =========================================================

def render_overview(df):

    st.markdown(
        '<div class="section-heading">'
        'System Performance Overview'
        '</div>',
        unsafe_allow_html=True
    )

    total = len(df)

    accepted = int(
        (df["decision"] == "ACCEPTED").sum()
    )

    rejected = int(
        (df["decision"] == "REJECTED").sum()
    )

    acceptance_rate = (
        accepted / total * 100
        if total > 0 else 0
    )

    # Average confidence of recorded predictions
    valid_confidence = df["confidence_percentage"].dropna()

    average_confidence = (
        valid_confidence.mean()
        if not valid_confidence.empty else 0
    )

    # KPI cards
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "Total Interactions",
            f"{total:,}",
            "All recorded events",
            "accent-blue"
        )

    with col2:
        metric_card(
            "Accepted",
            f"{accepted:,}",
            "Valid interactions",
            "accent-green"
        )

    with col3:
        metric_card(
            "Rejected",
            f"{rejected:,}",
            "Rejected interactions",
            "accent-red"
        )

    with col4:
        metric_card(
            "Acceptance Rate",
            f"{acceptance_rate:.1f}%",
            f"Average confidence: {average_confidence:.1f}%",
            "accent-purple"
        )

    st.markdown(
        '<div class="section-heading">'
        'Waste Monitoring & Activity'
        '</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    # Waste category chart
    with left:

        st.markdown("#### Waste Category Distribution")

        category_data = (
            df[df["waste_class"] != "unknown"]
            ["waste_class"]
            .value_counts()
            .reset_index()
        )

        category_data.columns = [
            "Waste Category",
            "Count"
        ]

        if not category_data.empty:

            fig = px.pie(
                category_data,
                names="Waste Category",
                values="Count",
                hole=0.62,
                color_discrete_sequence=CHART_COLORS
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent",
                marker=dict(
                    line=dict(
                        color="#111D31",
                        width=3
                    )
                )
            )

            fig.add_annotation(
                text=f"<b>{total}</b><br>Events",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(
                    size=20,
                    color="#F8FAFC"
                )
            )

            fig = configure_chart(fig, 360)

            st.plotly_chart(
                fig,
                width='stretch'
            )

        else:

            st.info("No waste category data available yet.")

    # Daily activity chart
    with right:

        st.markdown("#### Daily Interaction Activity")

        daily_data = (
            df.dropna(subset=["timestamp"])
            .assign(
                date=lambda x: x["timestamp"].dt.date
            )
            .groupby("date")
            .size()
            .reset_index(name="Interactions")
        )

        if not daily_data.empty:

            fig = px.area(
                daily_data,
                x="date",
                y="Interactions",
                markers=True
            )

            fig.update_traces(
                line=dict(
                    color="#38BDF8",
                    width=3
                ),
                fillcolor="rgba(56,189,248,0.15)",
                marker=dict(size=8)
            )

            fig.update_layout(
                xaxis_title="Date",
                yaxis_title="Number of Interactions"
            )

            fig = configure_chart(fig, 360)

            st.plotly_chart(
                fig,
                width='stretch'
            )

        else:

            st.info("No daily activity data available yet.")

    # Recent interactions
    st.markdown(
        '<div class="section-heading">'
        'Recent Interactions'
        '</div>',
        unsafe_allow_html=True
    )

    recent = df.head(8).copy()

    if not recent.empty:

        display = recent[
            [
                "id",
                "timestamp",
                "waste_class",
                "confidence_percentage",
                "distance_cm",
                "decision",
                "lid_status"
            ]
        ].copy()

        display["timestamp"] = (
            display["timestamp"]
            .dt.strftime("%d %b %Y, %I:%M:%S %p")
        )

        display["confidence_percentage"] = (
            display["confidence_percentage"]
            .round(2)
            .astype(str) + "%"
        )

        display["distance_cm"] = (
            display["distance_cm"]
            .round(2)
        )

        display.columns = [
            "ID",
            "Timestamp",
            "Waste Category",
            "Confidence",
            "Distance (cm)",
            "Decision",
            "Lid Status"
        ]

        st.dataframe(
            display,
            width='stretch',
            hide_index=True
        )

    else:

        st.info("No interactions have been recorded yet.")

def render_voice_analytics(command_df, evaluation_df):

    st.markdown(
        '<div class="section-heading">'
        'Voice Assistant Analytics'
        '</div>',
        unsafe_allow_html=True
    )

    # -----------------------------------------------------
    # VOICE COMMAND METRICS
    # -----------------------------------------------------

    st.markdown("#### Voice Command Performance")

    if command_df.empty:

        st.info("No voice command records available yet.")

    else:

        total_commands = len(command_df)

        accepted_commands = int(
            command_df["command_accepted"].sum()
        )

        rejected_commands = (
            total_commands - accepted_commands
        )

        acceptance_rate = (
            accepted_commands / total_commands * 100
            if total_commands else 0
        )

        average_similarity = (
            command_df["similarity"].dropna().mean()
            if command_df["similarity"].notna().any()
            else 0
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Commands", total_commands)

        c2.metric("Accepted Commands", accepted_commands)

        c3.metric("Rejected Commands", rejected_commands)

        c4.metric(
            "Command Acceptance Rate",
            f"{acceptance_rate:.2f}%"
        )

        st.metric(
            "Average Semantic Similarity",
            f"{average_similarity * 100:.2f}%"
        )

        # Accepted vs rejected chart
        status_data = pd.DataFrame({
            "Status": ["Accepted", "Rejected"],
            "Count": [
                accepted_commands,
                rejected_commands
            ]
        })

        fig = px.pie(
            status_data,
            names="Status",
            values="Count",
            hole=0.60,
            color="Status",
            color_discrete_map={
                "Accepted": "#34D399",
                "Rejected": "#FB7185"
            }
        )

        fig.update_traces(
            textposition="inside",
            textinfo="label+percent"
        )

        fig = configure_chart(fig, 350)

        st.plotly_chart(
            fig,
            width='stretch'
        )

        # Recent command history
        st.markdown("#### Recent Voice Commands")

        command_display = command_df.head(15).copy()

        command_display["timestamp"] = (
            command_display["timestamp"].dt.strftime(
                "%d %b %Y, %I:%M:%S %p"
            )
        )

        command_display["similarity"] = (
            command_display["similarity"] * 100
        ).round(2)

        command_display["command_accepted"] = (
            command_display["command_accepted"]
            .map({1: "Accepted", 0: "Rejected"})
        )

        command_display = command_display[
            [
                "timestamp",
                "recognized_text",
                "detected_command",
                "match_type",
                "similarity",
                "command_accepted"
            ]
        ]

        command_display.columns = [
            "Timestamp",
            "Recognized Speech",
            "Detected Command",
            "Match Type",
            "Similarity (%)",
            "Result"
        ]

        st.dataframe(
            command_display,
            width='stretch',
            hide_index=True
        )

        st.caption(
            "Acceptance rate measures how often the command processor "
            "accepts a command. It is not a ground-truth accuracy score."
        )

    # -----------------------------------------------------
    # WHISPER SPEECH RECOGNITION EVALUATION
    # -----------------------------------------------------

    st.divider()

    st.markdown("#### Speech Recognition Evaluation (WER)")

    if evaluation_df.empty:

        st.info(
            "No speech recognition evaluation records available yet."
        )

    else:

        average_wer = evaluation_df["wer"].mean()

        average_time = (
            evaluation_df["transcription_time"].mean()
        )

        total_recordings = len(evaluation_df)

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Evaluation Recordings",
            total_recordings
        )

        c2.metric(
            "Average Word Error Rate",
            f"{average_wer * 100:.2f}%"
        )

        c3.metric(
            "Average Transcription Time",
            (
                f"{average_time:.2f} sec"
                if pd.notna(average_time)
                else "N/A"
            )
        )

        # Total substitution, deletion and insertion errors
        error_data = pd.DataFrame({
            "Error Type": [
                "Substitutions",
                "Deletions",
                "Insertions"
            ],
            "Count": [
                evaluation_df["substitutions"].sum(),
                evaluation_df["deletions"].sum(),
                evaluation_df["insertions"].sum()
            ]
        })

        fig = px.bar(
            error_data,
            x="Error Type",
            y="Count",
            color="Error Type",
            text="Count",
            color_discrete_sequence=CHART_COLORS
        )

        fig.update_traces(
            textposition="outside"
        )

        fig.update_layout(
            showlegend=False,
            xaxis_title="Error Type",
            yaxis_title="Total Errors"
        )

        fig = configure_chart(fig, 350)

        st.plotly_chart(
            fig,
            width='stretch'
        )

        # Evaluation history
        st.markdown("#### Evaluation History")

        evaluation_display = evaluation_df.copy()

        evaluation_display["timestamp"] = (
            evaluation_display["timestamp"].dt.strftime(
                "%d %b %Y, %I:%M:%S %p"
            )
        )

        evaluation_display["wer"] = (
            evaluation_display["wer"] * 100
        ).round(2)

        evaluation_display = evaluation_display[
            [
                "timestamp",
                "model",
                "reference_text",
                "recognized_text",
                "substitutions",
                "deletions",
                "insertions",
                "wer"
            ]
        ]

        evaluation_display.columns = [
            "Timestamp",
            "Whisper Model",
            "Reference Text",
            "Recognized Text",
            "S",
            "D",
            "I",
            "WER (%)"
        ]

        st.dataframe(
            evaluation_display,
            width='stretch',
            hide_index=True
        )

    st.divider()

# =========================================================
# ANALYTICS PAGE
# =========================================================

def render_analytics(df, command_df, evaluation_df, voice_error=None):

    st.markdown(
        '<div class="section-heading">'
        'Advanced Performance Analytics'
        '</div>',
        unsafe_allow_html=True
    )
    
    if voice_error:
        st.warning(
            f"Unable to load voice analytics data: {voice_error}"
        )

    render_voice_analytics(
        command_df,
        evaluation_df
    )

    if df.empty:

        st.info("Analytics will appear after interactions are recorded.")
        return

    # -----------------------------------------------------
    # Chart 1: Category distribution
    # -----------------------------------------------------

    st.markdown("#### 1. Waste Category Distribution")

    category_data = (
        df[df["waste_class"] != "unknown"]
        ["waste_class"]
        .value_counts()
        .reset_index()
    )

    category_data.columns = [
        "Category",
        "Frequency"
    ]

    if not category_data.empty:

        fig = px.bar(
            category_data,
            x="Category",
            y="Frequency",
            color="Category",
            color_discrete_sequence=CHART_COLORS,
            text="Frequency"
        )

        fig.update_traces(
            textposition="outside",
            marker_line_width=0
        )

        fig.update_layout(
            showlegend=False,
            xaxis_title="Waste Category",
            yaxis_title="Number of Detections"
        )

        fig = configure_chart(fig, 360)

        st.plotly_chart(
            fig,
            width='stretch'
        )

    else:

        st.info("No category data available.")

    st.divider()

    # -----------------------------------------------------
    # Chart 2: Daily activity
    # -----------------------------------------------------

    st.markdown("#### 2. Historical Daily Interaction Activity")

    daily_data = (
        df.dropna(subset=["timestamp"])
        .assign(
            date=lambda x: x["timestamp"].dt.date
        )
        .groupby("date")
        .size()
        .reset_index(name="Interactions")
    )

    if not daily_data.empty:

        fig = px.line(
            daily_data,
            x="date",
            y="Interactions",
            markers=True
        )

        fig.update_traces(
            line=dict(
                color="#34D399",
                width=3
            ),
            marker=dict(size=9)
        )

        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Number of Interactions"
        )

        fig = configure_chart(fig, 360)

        st.plotly_chart(
            fig,
            width='stretch'
        )

    else:

        st.info("No timestamp data available.")

    st.divider()

    # -----------------------------------------------------
    # Chart 3: AI confidence analysis
    # -----------------------------------------------------

    st.markdown("#### 3. AI Confidence Analysis")

    confidence_data = df.dropna(
        subset=["confidence_percentage"]
    ).copy()

    if not confidence_data.empty:

        confidence_data = confidence_data.sort_values(
            "timestamp"
        )

        fig = px.scatter(
            confidence_data,
            x="timestamp",
            y="confidence_percentage",
            color="waste_class",
            hover_data=[
                "decision",
                "distance_cm"
            ],
            color_discrete_sequence=CHART_COLORS
        )

        # Initial decision threshold
        fig.add_hline(
            y=70,
            line_dash="dash",
            line_color="#FBBF24",
            annotation_text="70% initial threshold",
            annotation_position="top left"
        )

        fig.update_layout(
            xaxis_title="Interaction Time",
            yaxis_title="AI Confidence (%)",
            yaxis=dict(
                range=[0, 105]
            )
        )

        fig = configure_chart(fig, 400)

        st.plotly_chart(
            fig,
            width='stretch'
        )

    else:

        st.info("No AI confidence data available.")

    # -----------------------------------------------------
    # Performance summary
    # -----------------------------------------------------

    st.markdown("#### Performance Summary")

    accepted = int(
        (df["decision"] == "ACCEPTED").sum()
    )

    rejected = int(
        (df["decision"] == "REJECTED").sum()
    )

    total = len(df)

    avg_conf = (
        confidence_data["confidence_percentage"].mean()
        if not confidence_data.empty else 0
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Recorded Events", total)
    c2.metric("Average AI Confidence", f"{avg_conf:.2f}%")
    c3.metric(
        "Acceptance Rate",
        f"{accepted / total * 100:.2f}%" if total else "0%"
    )
    


# =========================================================
# VOICE COMMAND HISTORY
# =========================================================

def render_voice_history(command_df):

    st.markdown(
        '<div class="section-heading">'
        'Voice Command History'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Search, filter and inspect commands received by the "
        "SmartBin voice assistant."
    )

    if command_df.empty:
        st.info("No voice command records available yet.")
        return

    # -----------------------------------------------------
    # FILTERS
    # -----------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:
        statuses = st.selectbox(
            "Command Result",
            ["All", "Accepted", "Rejected"],
            key="voice_history_status"
        )

    with col2:
        commands = sorted(
            command_df["detected_command"]
            .fillna("UNKNOWN")
            .unique()
            .tolist()
        )

        selected_command = st.selectbox(
            "Detected Command",
            ["All"] + commands,
            key="voice_history_command"
        )

    with col3:
        search_text = st.text_input(
            "Search Recognized Speech",
            placeholder="Enter words to search...",
            key="voice_history_search"
        )

    filtered = command_df.copy()

    if statuses == "Accepted":
        filtered = filtered[
            filtered["command_accepted"] == 1
        ]

    elif statuses == "Rejected":
        filtered = filtered[
            filtered["command_accepted"] == 0
        ]

    if selected_command != "All":
        filtered = filtered[
            filtered["detected_command"] == selected_command
        ]

    if search_text.strip():
        filtered = filtered[
            filtered["recognized_text"]
            .fillna("")
            .str.contains(
                search_text.strip(),
                case=False,
                regex=False
            )
        ]

    st.markdown(
        f"**Showing {len(filtered)} of {len(command_df)} voice commands**"
    )

    # -----------------------------------------------------
    # VOICE COMMAND TABLE
    # -----------------------------------------------------

    display = filtered.copy()

    display["timestamp"] = (
        display["timestamp"].dt.strftime(
            "%d %b %Y, %I:%M:%S %p"
        )
    )

    display["similarity"] = (
        display["similarity"] * 100
    ).round(2)

    display["command_accepted"] = (
        display["command_accepted"]
        .map({1: "Accepted", 0: "Rejected"})
    )

    display = display[
        [
            "id",
            "timestamp",
            "recognized_text",
            "detected_command",
            "match_type",
            "similarity",
            "matched_phrase",
            "command_accepted"
        ]
    ]

    display.columns = [
        "Command ID",
        "Timestamp",
        "Recognized Speech",
        "Detected Command",
        "Match Type",
        "Similarity (%)",
        "Matched Phrase",
        "Result"
    ]

    st.dataframe(
        display,
        width='stretch',
        hide_index=True,
        height=400
    )

    # -----------------------------------------------------
    # CSV EXPORT
    # -----------------------------------------------------

    csv_data = display.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Voice Command History (CSV)",
        data=csv_data,
        file_name="smartbin_voice_command_history.csv",
        mime="text/csv",
        key="download_voice_history"
    )

    # -----------------------------------------------------
    # INDIVIDUAL COMMAND INSPECTION
    # -----------------------------------------------------

    st.divider()

    st.markdown("#### Inspect an Individual Voice Command")

    if not filtered.empty:

        selected_id = st.selectbox(
            "Select Command ID",
            filtered["id"].tolist(),
            key="inspect_voice_command"
        )

        record = filtered[
            filtered["id"] == selected_id
        ].iloc[0]

        with st.expander(
            f"View details for Voice Command #{selected_id}"
        ):

            left, right = st.columns(2)

            with left:

                st.write(
                    "**Recognized Speech:**",
                    record["recognized_text"] or "Unavailable"
                )

                st.write(
                    "**Detected Command:**",
                    record["detected_command"]
                )

                st.write(
                    "**Matched Phrase:**",
                    record["matched_phrase"] or "None"
                )

                st.write(
                    "**Match Type:**",
                    record["match_type"] or "Unknown"
                )

            with right:

                similarity = record["similarity"]

                st.write(
                    "**Similarity:**",
                    (
                        f"{similarity * 100:.2f}%"
                        if pd.notna(similarity)
                        else "Unavailable"
                    )
                )

                st.write(
                    "**Threshold:**",
                    (
                        f"{record['threshold']:.3f}"
                        if pd.notna(record["threshold"])
                        else "Unavailable"
                    )
                )

                st.write(
                    "**Margin:**",
                    (
                        f"{record['margin']:.4f}"
                        if pd.notna(record["margin"])
                        else "Unavailable"
                    )
                )

                st.write(
                    "**Result:**",
                    "Accepted"
                    if record["command_accepted"]
                    else "Rejected"
                )

            st.caption(
                f"Recorded at: {record['timestamp']}"
            )


# =========================================================
# INTERACTION HISTORY PAGE
# =========================================================

def render_history(df, command_df):

    st.markdown(
        '<div class="section-heading">'
        'Interaction History & Records'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Search, filter, inspect and export recorded SmartBin interactions."
    )

    # -----------------------------------------------------
    # VOICE COMMAND HISTORY
    # -----------------------------------------------------

    render_voice_history(command_df)

    st.divider()

    # -----------------------------------------------------
    # WASTE DETECTION HISTORY
    # -----------------------------------------------------

    st.markdown("#### Waste Detection History")

    if df.empty:

        st.info("No waste detection records available.")
        return

    # -----------------------------------------------------
    # FILTERS
    # -----------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        categories = sorted(
            df["waste_class"].dropna().unique().tolist()
        )

        selected_category = st.selectbox(
            "Waste Category",
            ["All"] + categories
        )

    with col2:

        decisions = sorted(
            df["decision"].dropna().unique().tolist()
        )

        selected_decision = st.selectbox(
            "Decision",
            ["All"] + decisions
        )

    with col3:

        search_id = st.text_input(
            "Search Event ID",
            placeholder="Enter event ID..."
        )

    filtered = df.copy()

    if selected_category != "All":

        filtered = filtered[
            filtered["waste_class"] == selected_category
        ]

    if selected_decision != "All":

        filtered = filtered[
            filtered["decision"] == selected_decision
        ]

    if search_id.strip():

        if search_id.strip().isdigit():

            filtered = filtered[
                filtered["id"] == int(search_id.strip())
            ]

        else:

            st.warning("Event ID must contain numbers only.")

            filtered = filtered.iloc[0:0]

    st.markdown(
        f"**Showing {len(filtered)} of {len(df)} records**"
    )

    # -----------------------------------------------------
    # WASTE HISTORY TABLE
    # -----------------------------------------------------

    display = filtered.copy()

    display["timestamp"] = (
        display["timestamp"]
        .dt.strftime("%d %b %Y, %I:%M:%S %p")
    )

    display["confidence_percentage"] = (
        display["confidence_percentage"]
        .round(2)
    )

    display["distance_cm"] = (
        display["distance_cm"]
        .round(2)
    )

    display = display[
        [
            "id",
            "timestamp",
            "waste_class",
            "confidence_percentage",
            "distance_cm",
            "proximity",
            "bin_full",
            "decision",
            "reason",
            "lid_status"
        ]
    ]

    display.columns = [
        "Event ID",
        "Timestamp",
        "Waste Category",
        "Confidence (%)",
        "Distance (cm)",
        "Proximity",
        "Bin Full",
        "Decision",
        "Reason",
        "Lid Status"
    ]

    st.dataframe(
        display,
        width='stretch',
        hide_index=True,
        height=430
    )

    # -----------------------------------------------------
    # CSV EXPORT
    # -----------------------------------------------------

    csv_data = filtered.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Filtered Records (CSV)",
        data=csv_data,
        file_name="smartbin_interaction_history.csv",
        mime="text/csv"
    )

    # -----------------------------------------------------
    # INDIVIDUAL RECORD INSPECTION
    # -----------------------------------------------------

    st.divider()

    st.markdown("#### Inspect an Individual Interaction")

    if not filtered.empty:

        selected_id = st.selectbox(
            "Select Event ID",
            filtered["id"].tolist()
        )

        selected_record = filtered[
            filtered["id"] == selected_id
        ].iloc[0]

        with st.expander(
            f"View details for Event #{selected_id}"
        ):

            left, right = st.columns(2)

            with left:

                st.write(
                    "**Waste Category:**",
                    selected_record["waste_class"]
                )

                st.write(
                    "**Confidence:**",
                    (
                        f"{selected_record['confidence_percentage']:.2f}%"
                        if pd.notna(
                            selected_record["confidence_percentage"]
                        )
                        else "Unavailable"
                    )
                )

                st.write(
                    "**Distance:**",
                    (
                        f"{selected_record['distance_cm']:.2f} cm"
                        if pd.notna(selected_record["distance_cm"])
                        else "Unavailable"
                    )
                )

                st.write(
                    "**Proximity:**",
                    selected_record["proximity"]
                )

            with right:

                st.write(
                    "**Decision:**",
                    selected_record["decision"]
                )

                st.write(
                    "**Bin Full:**",
                    "Yes" if selected_record["bin_full"] else "No"
                )

                st.write(
                    "**Lid Status:**",
                    selected_record["lid_status"]
                )

                st.write(
                    "**Reason:**",
                    selected_record["reason"]
                )


# =========================================================
# SYSTEM INFORMATION PAGE
# =========================================================

def render_system_information(df):

    st.markdown(
        '<div class="section-heading">'
        'System Information & Database Status'
        '</div>',
        unsafe_allow_html=True
    )

    # Database information
    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### Database Information")

        st.write("**Database:** SQLite")
        st.write("**File:** smartbin.db")
        st.write("**Location:** data/smartbin.db")
        st.write("**Table:** events")

        st.write(
            "**Database Size:**",
            (
                f"{DATABASE_PATH.stat().st_size / 1024:.2f} KB"
                if DATABASE_PATH.exists()
                else "Unavailable"
            )
        )

        st.write(
            "**Total Records:**",
            len(df)
        )

        if DATABASE_PATH.exists():

            st.success("Database file is available.")

        else:

            st.error("Database file is missing.")

    with col2:

        st.markdown("#### AI Model Information")

        st.write("**Architecture:** MobileNetV2")
        st.write("**Input Size:** 224 × 224")
        st.write("**Number of Classes:** 6")
        st.write("**Framework:** TensorFlow / Keras")
        st.write("**Initial Confidence Threshold:** 70%")

        st.write(
            "**Classes:**",
            ", ".join(WASTE_CLASSES)
        )

    st.divider()

    st.markdown("#### Hardware & Software Components")

    components = pd.DataFrame([
        {
            "Component": "Arduino Uno R3",
            "Purpose": "Hardware controller"
        },
        {
            "Component": "HC-SR04",
            "Purpose": "Object proximity detection"
        },
        {
            "Component": "IR Sensor",
            "Purpose": "Bin-full detection"
        },
        {
            "Component": "SG90 Servo",
            "Purpose": "Automatic lid movement"
        },
        {
            "Component": "Webcam",
            "Purpose": "Waste image capture"
        },
        {
            "Component": "Python",
            "Purpose": "AI and backend processing"
        },
        {
            "Component": "Streamlit",
            "Purpose": "Dashboard interface"
        },
        {
            "Component": "SQLite",
            "Purpose": "Event history storage"
        }
    ])

    st.dataframe(
        components,
        width='stretch',
        hide_index=True
    )

    st.divider()

    st.markdown("#### Database Decision Statistics")

    if not df.empty:

        decision_summary = (
            df["decision"]
            .value_counts()
            .reset_index()
        )

        decision_summary.columns = [
            "Decision",
            "Total"
        ]

        st.dataframe(
            decision_summary,
            width='stretch',
            hide_index=True
        )

    else:

        st.info("No decision records available.")
        
        

# =========================================================
# LIVE CAMERA AND HARDWARE PAGE
# =========================================================


@st.fragment(run_every=0.5)
def render_live_system():

    st.title("Live SmartBin System")
    st.caption("Real-time AI waste recognition, hardware and voice control")

    if "smartbin_controller" not in st.session_state:
        st.session_state.smartbin_controller = None

    controller = st.session_state.smartbin_controller

    # -----------------------------------------------------
    # SYSTEM START / STOP
    # -----------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:
        if st.button(
            "Start SmartBin",
            type="primary",
            width='stretch',
            disabled=(
                controller is not None and controller.running
            )
        ):
            controller = DashboardSmartBinController(
                camera_index=0,
                arduino_port="COM11"
            )

            st.session_state.smartbin_controller = controller

            with st.spinner(
                "Loading AI model and connecting hardware..."
            ):
                success = controller.initialize()

            if success:
                st.success("SmartBin started successfully.")
            else:
                st.error(
                    controller.last_error
                    or "Unable to initialize SmartBin."
                )

            st.rerun(scope="fragment")

    with col2:
        if st.button(
            "Stop SmartBin",
            width='stretch',
            disabled=(
                controller is None or not controller.running
            )
        ):
            controller.shutdown()
            st.success("SmartBin stopped.")
            st.rerun(scope="fragment")

    controller = st.session_state.smartbin_controller

    if controller is None:
        st.info("Click Start SmartBin to initialize the system.")
        return

    snapshot = controller.get_snapshot()

    if snapshot.get("error"):
        st.error(snapshot["error"])

    if not snapshot.get("running"):
        if snapshot.get("error") is None:
            st.info("SmartBin is currently stopped.")
        return
    # -----------------------------------------------------
    # LIVE SYSTEM SNAPSHOT
    # -----------------------------------------------------

    sensor = snapshot.get("sensor_data") or {}
    prediction = snapshot.get("prediction") or {}
    decision = snapshot.get("decision") or {}

    # -----------------------------------------------------
    # VOICE ASSISTANT CONTROLS
    # -----------------------------------------------------

    st.subheader("Voice Assistant")

    voice_col1, voice_col2, voice_col3 = st.columns(3)

    voice_running = snapshot.get("voice_running", False)
    voice_starting = snapshot.get("voice_starting", False)

    with voice_col1:
        if st.button(
            "Start Voice Assistant",
            type="primary",
            width='stretch',
            disabled=(
                voice_running
                or voice_starting
                or not controller.running
            )
        ):
            if controller.start_voice_assistant():
                st.toast("Voice assistant is starting.")
            else:
                st.warning(
                    "Voice assistant is already running or starting."
                )

            st.rerun(scope="fragment")

    with voice_col2:
        if st.button(
            "Stop Voice Assistant",
            width='stretch',
            disabled=(
                not voice_running and not voice_starting
            )
        ):
            controller.stop_voice_assistant()
            st.toast("Voice assistant stopped.")
            st.rerun(scope="fragment")

    with voice_col3:
        if voice_starting:
            st.warning("Loading speech recognition model...")
        elif voice_running:
            st.success("Microphone listening")
        else:
            st.info("Voice assistant stopped")

    # Latest voice recognition result
    voice_result = snapshot.get("voice_result", {})

    st.markdown("#### Latest Voice Recognition")

    recognized_text = voice_result.get(
        "recognized_text",
        ""
    )

    detected_command = voice_result.get(
        "command",
        ""
    )

    assistant_response = voice_result.get(
        "response",
        "No voice command received yet."
    )

    v1, v2 = st.columns(2)

    with v1:
        st.markdown("**Recognized Speech**")
        st.info(
            recognized_text
            if recognized_text
            else "Waiting for speech..."
        )

    with v2:
        st.markdown("**Detected Command**")
        st.info(
            detected_command
            if detected_command
            else "No command detected"
        )

    st.markdown("**Assistant Response**")
    st.success(assistant_response)

    st.caption(
        "Voice commands are processed through the dashboard worker "
        "and existing hardware safety checks."
    )

    st.divider()

    # -----------------------------------------------------
    # LOCAL LIVE CAMERA
    # -----------------------------------------------------

    st.subheader("Live Camera")

    st.success(
        "Camera is running in a separate local OpenCV window."
    )

    st.caption(
        "The camera feed is displayed locally to improve "
        "smoothness. Press Q in the camera window to stop "
        "the SmartBin system."
    )

    # -----------------------------------------------------
    # SYSTEM METRICS
    # -----------------------------------------------------

    st.subheader("Current System Status")

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric(
        "Waste Category",
        prediction.get("class", "Waiting")
    )

    metric2.metric(
        "AI Confidence",
        (
            f"{prediction.get('confidence_percentage', 0):.2f}%"
            if prediction else "N/A"
        )
    )

    metric3.metric(
        "Lid Status",
        snapshot.get("lid_status", "UNKNOWN")
    )

    metric4.metric(
        "Bin Status",
        "FULL" if sensor.get("bin_full") else "NOT FULL"
    )

    st.divider()

    # -----------------------------------------------------
    # AI DECISION
    # -----------------------------------------------------

    st.subheader("AI Decision")

    st.write(
        "**Decision:**",
        decision.get("decision", "INITIALIZING")
    )

    st.write(
        "**Reason:**",
        decision.get("reason", "Waiting for system data.")
    )

    st.write(
        "**Interaction:**",
        "LOCKED"
        if snapshot.get("interaction_locked")
        else "READY"
    )

    st.divider()

    # -----------------------------------------------------
    # MANUAL HARDWARE CONTROL
    # -----------------------------------------------------

    st.subheader("Manual Lid Control")

    open_col, close_col = st.columns(2)

    with open_col:
        if st.button(
            "Open Lid",
            width='stretch'
        ):
            if controller.manual_open():
                st.info("Open command added to the hardware queue.")
            else:
                st.error("SmartBin is not running.")

    with close_col:
        if st.button(
            "Close Lid",
            width='stretch'
        ):
            if controller.manual_close():
                st.info("Close command added to the hardware queue.")
            else:
                st.error("SmartBin is not running.")

    command_result = snapshot.get("command_result", {})

    if command_result.get("success") is not None:
        if command_result["success"]:
            st.success(command_result["message"])
        else:
            st.warning(command_result["message"])

    st.divider()

    # -----------------------------------------------------
    # SENSOR READINGS
    # -----------------------------------------------------

    st.subheader("Sensor Readings")

    sensor_col1, sensor_col2, sensor_col3 = st.columns(3)

    distance = sensor.get("distance_cm")

    sensor_col1.metric(
        "Ultrasonic Distance",
        f"{distance:.1f} cm" if distance is not None else "Unavailable"
    )

    sensor_col2.metric(
        "Proximity",
        sensor.get("proximity", "UNKNOWN")
    )

    sensor_col3.metric(
        "Ultrasonic Health",
        (
            "Healthy"
            if sensor.get("distance_sensor_healthy")
            else "Unhealthy"
        )
    )

    st.caption(
        "The background worker owns the camera and hardware. "
        "Voice recognition runs separately and submits commands "
        "to the hardware worker."
    )


# =========================================================
# MAIN APPLICATION
# =========================================================

def main():

    # Load database
    # Load database
    df, error = load_database_data()

    # Load voice analytics data
    command_df, evaluation_df, voice_error = (
        load_voice_analytics_data()
    )

    render_header()

    # Database error handling
    if error:

        st.error(
            "Unable to load SmartBin database."
        )

        st.code(error)

        st.info(
            "Check that data/smartbin.db exists and that "
            "the events table has been initialized."
        )

        st.stop()

    if df is None:

        st.error("Database could not be loaded.")
        st.stop()

    # Sidebar navigation
    page = render_sidebar(df)

    # Display selected page
    if page == "Overview":

        render_overview(df)

    elif page == "Live System":

        render_live_system()

    elif page == "Analytics":

        render_analytics(
            df,
            command_df,
            evaluation_df,
            voice_error
        )

    elif page == "Interaction History":

        render_history(df, command_df)

    elif page == "System Information":

        render_system_information(df)

    # Footer
    st.markdown(
        """
        <div class="footer">
            SMARTBIN AI · Intelligent Waste Recognition System
            <br>
            AI Product Design and Development Project
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
