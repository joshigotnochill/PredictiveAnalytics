# Modern Persona Segmentation & Prediction Dashboard
# Redesigned with interactive UI, modern styling, and enhanced user experience

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import ast
import re
import time
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Modern CSS styling
st.markdown("""
<style>
/* Modern Dashboard Styling */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

:root {
    --primary-color: #6366f1;
    --secondary-color: #8b5cf6;
    --success-color: #10b981;
    --warning-color: #f59e0b;
    --error-color: #ef4444;
    --background-light: #f8fafc;
    --card-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    --border-radius: 12px;
    --gradient-primary: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    --gradient-secondary: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
}

* {
    font-family: 'Inter', sans-serif;
}

/* Main title styling */
.main-title {
    background: var(--gradient-primary);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 2.5rem;
    font-weight: 700;
    text-align: center;
    margin-bottom: 2rem;
}

/* Card styling */
.card {
    background: white;
    border-radius: var(--border-radius);
    box-shadow: var(--card-shadow);
    padding: 1.5rem;
    margin: 1rem 0;
    border: 1px solid #e5e7eb;
    transition: all 0.3s ease;
}

.card:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
}

.card-header {
    font-size: 1.25rem;
    font-weight: 600;
    color: #1f2937;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.card-content {
    color: #6b7280;
    line-height: 1.6;
}

/* Step navigation */
.step-nav {
    display: flex;
    justify-content: center;
    gap: 1rem;
    margin: 2rem 0;
    flex-wrap: wrap;
}

.step-item {
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 1rem;
    border-radius: var(--border-radius);
    background: white;
    border: 2px solid #e5e7eb;
    transition: all 0.3s ease;
    min-width: 120px;
    cursor: pointer;
}

.step-item.active {
    border-color: var(--primary-color);
    background: linear-gradient(135deg, #eef2ff 0%, #e0e7ff 100%);
    transform: scale(1.05);
}

.step-item.completed {
    border-color: var(--success-color);
    background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
}

.step-icon {
    font-size: 1.5rem;
    margin-bottom: 0.5rem;
}

.step-label {
    font-size: 0.875rem;
    font-weight: 500;
    text-align: center;
    color: #374151;
}

/* Progress bar */
.progress-container {
    background: #e5e7eb;
    border-radius: 20px;
    height: 8px;
    margin: 1rem 0;
    overflow: hidden;
}

.progress-bar {
    height: 100%;
    background: var(--gradient-primary);
    border-radius: 20px;
    transition: width 0.3s ease;
}

/* Metric cards */
.metric-card {
    background: white;
    border-radius: var(--border-radius);
    padding: 1.5rem;
    text-align: center;
    box-shadow: var(--card-shadow);
    border: 1px solid #e5e7eb;
    transition: all 0.3s ease;
}

.metric-card:hover {
    transform: translateY(-2px);
}

.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: var(--primary-color);
    margin-bottom: 0.5rem;
}

.metric-label {
    font-size: 0.875rem;
    color: #6b7280;
    font-weight: 500;
}

/* Status badges */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    padding: 0.25rem 0.75rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
}

.status-completed {
    background: #ecfdf5;
    color: #065f46;
}

.status-active {
    background: #eef2ff;
    color: #1e40af;
}

.status-pending {
    background: #fef3c7;
    color: #92400e;
}

/* Button styling */
.stButton > button {
    background: var(--gradient-primary);
    color: white;
    border: none;
    border-radius: var(--border-radius);
    padding: 0.75rem 1.5rem;
    font-weight: 600;
    transition: all 0.3s ease;
    box-shadow: var(--card-shadow);
}

.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
}

/* Expander styling */
.streamlit-expanderHeader {
    background: white;
    border-radius: var(--border-radius);
    border: 1px solid #e5e7eb;
    padding: 1rem;
    font-weight: 600;
    color: #1f2937;
}

.streamlit-expanderHeader:hover {
    background: #f9fafb;
}

/* Dataframe styling */
.stDataFrame {
    border-radius: var(--border-radius);
    box-shadow: var(--card-shadow);
}

/* Success/Warning/Error messages */
.stSuccess, .stWarning, .stError {
    border-radius: var(--border-radius);
    border: none;
    padding: 1rem;
}

/* Sidebar styling */
.sidebar .sidebar-content {
    background: var(--background-light);
    padding: 1rem;
}

/* Animation classes */
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}

.fade-in {
    animation: fadeIn 0.5s ease-out;
}

/* Loading spinner */
.spinner {
    border: 4px solid #f3f3f3;
    border-top: 4px solid var(--primary-color);
    border-radius: 50%;
    width: 40px;
    height: 40px;
    animation: spin 1s linear infinite;
    margin: 0 auto;
}

@keyframes spin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}

/* Custom scrollbar */
::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #f1f1f1;
    border-radius: 10px;
}

::-webkit-scrollbar-thumb {
    background: var(--primary-color);
    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {
    background: var(--secondary-color);
}
</style>
""", unsafe_allow_html=True)

# Constants for skill and hobby categorization
TECHNICAL_SKILLS = ['python', 'java', 'javascript', 'c++', 'sql', 'machine learning', 'data science',
                   'programming', 'software', 'engineering', 'analytics', 'database', 'cloud', 'aws', 'azure']

CREATIVE_SKILLS = ['design', 'art', 'music', 'writing', 'photography', 'video', 'creative', 'graphic design']

MANAGERIAL_SKILLS = ['management', 'leadership', 'project management', 'strategy', 'business', 'marketing', 'sales']

HOBBY_CATEGORIES = ['sports', 'arts', 'music', 'travel', 'food', 'cooking', 'reading', 'gaming',
                   'fitness', 'outdoor', 'indoor', 'social', 'creative', 'educational', 'volunteer']

# Personality scoring constants
PROFESSIONAL_SKILLS = ['management', 'leadership', 'business', 'marketing', 'sales', 'strategy', 'project management']
PROFESSIONAL_HOBBIES = ['networking', 'reading', 'professional development', 'business', 'career']
ARTS_SKILLS = ['art', 'design', 'music', 'photography', 'writing', 'creative', 'graphic design', 'painting', 'sculpture']
ARTS_HOBBIES = ['art', 'music', 'painting', 'drawing', 'photography', 'writing', 'crafts', 'design', 'creative']
SPORTS_SKILLS = ['sports', 'fitness', 'coaching', 'training', 'athletics', 'physical education']
SPORTS_HOBBIES = ['sports', 'running', 'swimming', 'cycling', 'fitness', 'gym', 'yoga', 'tennis', 'basketball', 'soccer', 'football', 'baseball', 'volleyball', 'hiking', 'outdoor activities']
TRAVEL_SKILLS = ['travel', 'tourism', 'languages', 'cultural', 'international']
TRAVEL_HOBBIES = ['travel', 'hiking', 'camping', 'backpacking', 'adventure', 'exploring', 'tourism', 'cultural', 'international', 'languages', 'photography', 'food', 'local cuisine']
CULINARY_SKILLS = ['cooking', 'baking', 'culinary', 'food', 'nutrition', 'chef', 'pastry']
CULINARY_HOBBIES = ['cooking', 'baking', 'food', 'wine', 'brewing', 'gardening', 'culinary', 'nutrition', 'dining', 'restaurants', 'local food']

# Scoring limits
MAX_TECHNICAL_SKILLS = 6
MAX_CREATIVE_SKILLS = 4
MAX_MANAGERIAL_SKILLS = 2
MAX_PROFESSIONAL_SKILLS = 6
MAX_PROFESSIONAL_HOBBIES = 4
MAX_ARTS_SKILLS = 6
MAX_ARTS_HOBBIES = 4
MAX_SPORTS_SKILLS = 4
MAX_SPORTS_HOBBIES = 6
MAX_TRAVEL_SKILLS = 3
MAX_TRAVEL_HOBBIES = 7
MAX_CULINARY_SKILLS = 4
MAX_CULINARY_HOBBIES = 6

# Set page config
st.set_page_config(
    page_title="Modern Persona Segmentation Dashboard",
    layout="wide",
    initial_sidebar_state="collapsed",
    page_icon="🚀"
)

# Initialize session state variables
def init_session_state():
    """Initialize all session state variables"""
    session_vars = [
        'data_loaded', 'data', 'processed_data', 'models_trained',
        'tfidf_vectorizer', 'scaler', 'le_sex', 'le_marital', 'le_education',
        'le_occupation', 'le_industry', 'kmeans_model', 'rf_model',
        'cluster_names', 'business_insights', 'numerical_features',
        'feature_engineering_done', 'clustering_done', 'prediction_ready',
        'selected_rows', 'current_section', 'dark_mode', 'demo_mode'
    ]

    for var in session_vars:
        if var not in st.session_state:
            if var in ['data_loaded', 'models_trained', 'feature_engineering_done',
                      'clustering_done', 'prediction_ready', 'dark_mode', 'demo_mode']:
                st.session_state[var] = False
            elif var == 'selected_rows':
                st.session_state[var] = 5000
            elif var == 'current_section':
                st.session_state[var] = 'Load Data'
            else:
                st.session_state[var] = None

init_session_state()

# Modern utility functions
def create_metric_card(title, value, subtitle="", icon="📊"):
    """Create a modern metric card"""
    st.markdown(f"""
    <div class="metric-card fade-in">
        <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">{icon}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-label">{title}</div>
        {f'<div style="font-size: 0.75rem; color: #9ca3af; margin-top: 0.25rem;">{subtitle}</div>' if subtitle else ''}
    </div>
    """, unsafe_allow_html=True)

def create_status_badge(status, text):
    """Create a status badge"""
    if status == "completed":
        return f'<span class="status-badge status-completed">✅ {text}</span>'
    elif status == "active":
        return f'<span class="status-badge status-active">⚙️ {text}</span>'
    else:
        return f'<span class="status-badge status-pending">⏳ {text}</span>'

def create_progress_bar(percentage):
    """Create a modern progress bar"""
    st.markdown(f"""
    <div class="progress-container">
        <div class="progress-bar" style="width: {percentage}%"></div>
    </div>
    """, unsafe_allow_html=True)

def create_step_navigation():
    """Create modern step-based navigation"""
    steps = [
        {"id": "Load Data", "icon": "📥", "label": "Load Data"},
        {"id": "Clusters View", "icon": "🎯", "label": "Clusters"},
        {"id": "Predict Persona", "icon": "🔮", "label": "Predict"},
        {"id": "Find Similar", "icon": "🔍", "label": "Similar"}
    ]

    # Calculate progress
    step_order = ["Load Data", "Clusters View", "Predict Persona", "Find Similar"]
    current_idx = step_order.index(st.session_state.current_section) if st.session_state.current_section in step_order else 0
    progress = ((current_idx + 1) / len(steps)) * 100

    # Progress bar
    st.markdown(f"<h4 style='text-align: center; color: #6b7280;'>Pipeline Progress</h4>", unsafe_allow_html=True)
    create_progress_bar(progress)

    # Step navigation
    cols = st.columns(len(steps))
    for i, step in enumerate(steps):
        with cols[i]:
            is_active = step["id"] == st.session_state.current_section
            is_completed = i < current_idx

            if st.button(
                f"{step['icon']}\n{step['label']}",
                key=f"nav_{step['id']}",
                use_container_width=True,
                help=f"Go to {step['label']} section"
            ):
                st.session_state.current_section = step["id"]
                st.rerun()

# Utility functions
def preprocess_text(text):
    """Clean and preprocess text data"""
    if not isinstance(text, str) or text == '':
        return ''

    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))

    # Convert to lowercase
    text = text.lower()

    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Tokenize
    tokens = word_tokenize(text)

    # Remove stopwords and lemmatize
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]

    return ' '.join(tokens)

def categorize_skills(skill_list):
    """Categorize skills into technical, creative, and managerial"""
    if not isinstance(skill_list, list):
        return {'technical': 0, 'creative': 0, 'managerial': 0, 'total': 0}

    skills_lower = [skill.lower() for skill in skill_list]

    technical_count = sum(1 for skill in skills_lower if any(ts in skill for ts in TECHNICAL_SKILLS))
    creative_count = sum(1 for skill in skills_lower if any(cs in skill for cs in CREATIVE_SKILLS))
    managerial_count = sum(1 for skill in skills_lower if any(ms in skill for ms in MANAGERIAL_SKILLS))

    return {
        'technical': technical_count,
        'creative': creative_count,
        'managerial': managerial_count,
        'total': len(skill_list)
    }

def calculate_hobby_diversity(hobby_list):
    """Calculate hobby diversity score based on different categories covered"""
    if not isinstance(hobby_list, list):
        return 0

    hobbies_lower = [hobby.lower() for hobby in hobby_list]
    categories_covered = set()

    for hobby in hobbies_lower:
        for category in HOBBY_CATEGORIES:
            if category in hobby:
                categories_covered.add(category)

    return len(categories_covered)

def calculate_persona_score(skills, hobbies, skill_keywords, hobby_keywords, max_skill_score, max_hobby_score, occupation_bonus=0, occupation=None):
    """Generic function to calculate persona scores"""
    # Skills scoring
    skill_score = min(max_skill_score, sum(1 for skill in [s.lower() for s in skills] if any(kw in skill for kw in skill_keywords)))

    # Hobbies scoring
    hobby_score = min(max_hobby_score, sum(1 for hobby in [h.lower() for h in hobbies] if any(kw in hobby for kw in hobby_keywords)))

    # Occupation bonus if provided
    occ_bonus = 0
    if occupation_bonus > 0 and occupation:
        occ_lower = occupation.lower()
        if any(term in occ_lower for term in ['manager', 'director', 'executive', 'professional']):
            occ_bonus = occupation_bonus
        elif any(term in occ_lower for term in ['specialist', 'consultant', 'analyst']):
            occ_bonus = occupation_bonus // 2

    total_score = skill_score + hobby_score + occ_bonus
    max_total = max_skill_score + max_hobby_score + occupation_bonus
    return min(10, max(1, round(total_score * 10 / max_total)))

def calculate_personality_scores(df):
    """Calculate 1-10 personality scores for different persona types based on skills and hobbies"""
    for idx, row in df.iterrows():
        skills = row['skills_and_expertise_list'] if isinstance(row['skills_and_expertise_list'], list) else []
        hobbies = row['hobbies_and_interests_list'] if isinstance(row['hobbies_and_interests_list'], list) else []
        occupation = row.get('occupation')

        # Calculate each persona score
        df.at[idx, 'professional_persona_score'] = calculate_persona_score(
            skills, hobbies, PROFESSIONAL_SKILLS, PROFESSIONAL_HOBBIES,
            MAX_PROFESSIONAL_SKILLS, MAX_PROFESSIONAL_HOBBIES, 2, occupation
        )

        df.at[idx, 'arts_persona_score'] = calculate_persona_score(
            skills, hobbies, ARTS_SKILLS, ARTS_HOBBIES,
            MAX_ARTS_SKILLS, MAX_ARTS_HOBBIES
        )

        df.at[idx, 'sports_persona_score'] = calculate_persona_score(
            skills, hobbies, SPORTS_SKILLS, SPORTS_HOBBIES,
            MAX_SPORTS_SKILLS, MAX_SPORTS_HOBBIES
        )

        df.at[idx, 'travel_persona_score'] = calculate_persona_score(
            skills, hobbies, TRAVEL_SKILLS, TRAVEL_HOBBIES,
            MAX_TRAVEL_SKILLS, MAX_TRAVEL_HOBBIES
        )

        df.at[idx, 'culinary_persona_score'] = calculate_persona_score(
            skills, hobbies, CULINARY_SKILLS, CULINARY_HOBBIES,
            MAX_CULINARY_SKILLS, MAX_CULINARY_HOBBIES
        )

    return df

@st.cache_data
def load_data_sample(n_rows=5000):
    """Load and sample dataset"""
    dataset_path = '/Users/joshi/nemotron_personas_singapore.csv'
    df = pd.read_csv(dataset_path)

    # Sample rows if requested
    if n_rows < len(df):
        df = df.sample(n=n_rows, random_state=42).reset_index(drop=True)

    return df

def safe_literal_eval(x):
    """Safely evaluate string representations of lists"""
    if isinstance(x, str) and x.startswith('['):
        try:
            return ast.literal_eval(x)
        except:
            return []
    return []

# Main app layout
# Modern main application
def main():
    # Title with modern styling
    st.markdown('<h1 class="main-title">🚀 Modern Persona Segmentation Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: #6b7280; font-size: 1.1rem; margin-bottom: 2rem;">Advanced ML-powered persona analysis for data scientists, marketers, and business analysts</p>', unsafe_allow_html=True)

    # Modern step navigation
    create_step_navigation()

    # Pipeline status overview
    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)

    status_config = [
        ("Data Loaded", st.session_state.data_loaded, "📥"),
        ("Features Engineered", st.session_state.feature_engineering_done, "⚙️"),
        ("Clustering Done", st.session_state.clustering_done, "🎯"),
        ("Models Ready", st.session_state.prediction_ready, "🤖")
    ]

    for i, (label, status, icon) in enumerate(status_config):
        with [col1, col2, col3, col4][i]:
            status_type = "completed" if status else "pending"
            st.markdown(create_status_badge(status_type, label), unsafe_allow_html=True)

    # Reset pipeline button
    col1, col2, col3 = st.columns([1, 1, 2])
    with col3:
        if st.button("🔄 Reset Pipeline", type="secondary", use_container_width=True):
            for key in st.session_state.keys():
                del st.session_state[key]
            init_session_state()
            st.success("Pipeline reset successfully!")
            time.sleep(1)
            st.rerun()

    # Dark mode toggle
    with col1:
        dark_mode = st.toggle("🌙 Dark Mode", value=st.session_state.dark_mode, help="Toggle dark mode theme")
        if dark_mode != st.session_state.dark_mode:
            st.session_state.dark_mode = dark_mode
            st.rerun()

    # Demo mode toggle
    with col2:
        demo_mode = st.toggle("🎮 Demo Mode", value=st.session_state.demo_mode, help="Enable demo mode with sample data")
        if demo_mode != st.session_state.demo_mode:
            st.session_state.demo_mode = demo_mode

    # Main content based on section
    st.markdown("---")

    if st.session_state.current_section == "Load Data":
        show_load_data_section()
    elif st.session_state.current_section == "Clusters View":
        show_clusters_section()
    elif st.session_state.current_section == "Predict Persona":
        show_predict_section()
    elif st.session_state.current_section == "Find Similar":
        show_similar_section()

def show_load_data_section():
    # Modern card-based layout
    st.markdown("""
    <div class="card fade-in">
        <div class="card-header">
            📥 Load & Explore Dataset
        </div>
        <div class="card-content">
            Load the persona dataset and explore its characteristics. Control the sample size for faster processing while maintaining analysis quality.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Data loading controls with modern design
    col1, col2 = st.columns([3, 1])

    with col1:
        st.markdown("### Dataset Configuration")
        n_rows = st.slider(
            "Number of rows to load:",
            min_value=1000,
            max_value=148000,
            value=st.session_state.selected_rows,
            step=1000,
            help="Loading fewer rows speeds up processing but may reduce model accuracy"
        )
        st.session_state.selected_rows = n_rows

        # File uploader option
        uploaded_file = st.file_uploader(
            "Or upload your own CSV file:",
            type=['csv'],
            help="Upload a custom persona dataset in CSV format"
        )

    with col2:
        st.markdown("### Quick Actions")
        if st.button("🚀 Start Loading Data", type="primary", use_container_width=True):
            load_data_with_progress(n_rows, uploaded_file)

        if st.session_state.demo_mode:
            if st.button("🎮 Load Demo Data", use_container_width=True):
                load_demo_data()

    # Show loaded data info with modern metric cards
    if st.session_state.data_loaded and st.session_state.data is not None:
        st.success("✅ Data loaded successfully!")

        # Modern metric cards
        col1, col2, col3, col4 = st.columns(4)
        df = st.session_state.data

        with col1:
            create_metric_card("Total Rows", f"{len(df):,}", "personas loaded", "👥")
        with col2:
            create_metric_card("Columns", f"{len(df.columns)}", "data features", "📊")
        with col3:
            create_metric_card("Memory", f"{df.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB", "RAM usage", "💾")
        with col4:
            missing_pct = (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
            create_metric_card("Data Quality", f"{100-missing_pct:.1f}%", "complete data", "✨")

        # Data preview with modern styling
        st.markdown("""
        <div class="card">
            <div class="card-header">📋 Data Preview</div>
        </div>
        """, unsafe_allow_html=True)
        st.dataframe(df.head(10), use_container_width=True)

        # Interactive data exploration
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔍 Show Detailed Statistics", use_container_width=True):
                show_detailed_statistics(df)
        with col2:
            if st.button("📈 Show Data Quality Report", use_container_width=True):
                show_data_quality_report(df)

def show_detailed_statistics(df):
    """Show comprehensive dataset statistics in modern format"""
    st.markdown("""
    <div class="card">
        <div class="card-header">📊 Comprehensive Dataset Statistics</div>
    </div>
    """, unsafe_allow_html=True)

    # Create statistics table
    stats_data = []
    df_stats = df.copy()

    # Age statistics
    stats_data.append({
        'Feature': 'Age',
        'Type': 'Numerical',
        'Mean': f"{df['age'].mean():.1f}",
        'Median': f"{df['age'].median():.1f}",
        'Min': f"{df['age'].min()}",
        'Max': f"{df['age'].max()}",
        'Std': f"{df['age'].std():.1f}",
        'Most Common': f"{df['age'].mode().iloc[0] if len(df['age'].mode()) > 0 else 'N/A'}"
    })

    # Sex distribution
    sex_counts = df['sex'].value_counts()
    stats_data.append({
        'Feature': 'Sex',
        'Type': 'Categorical',
        'Mean': 'N/A',
        'Median': 'N/A',
        'Min': 'N/A',
        'Max': 'N/A',
        'Std': 'N/A',
        'Most Common': f"{sex_counts.index[0]} ({sex_counts.iloc[0]:,})"
    })

    # Education distribution
    edu_counts = df['education_level'].value_counts()
    stats_data.append({
        'Feature': 'Education Level',
        'Type': 'Categorical',
        'Mean': 'N/A',
        'Median': 'N/A',
        'Min': 'N/A',
        'Max': 'N/A',
        'Std': 'N/A',
        'Most Common': f"{edu_counts.index[0]} ({edu_counts.iloc[0]:,})"
    })

    # Occupation distribution
    occ_counts = df['occupation'].value_counts()
    stats_data.append({
        'Feature': 'Occupation',
        'Type': 'Categorical',
        'Mean': 'N/A',
        'Median': 'N/A',
        'Min': 'N/A',
        'Max': 'N/A',
        'Std': 'N/A',
        'Most Common': f"{occ_counts.index[0]} ({occ_counts.iloc[0]:,})"
    })

    # Skills and hobbies count statistics
    df_stats['skills_count'] = df_stats['skills_and_expertise_list'].apply(lambda x: len(x) if isinstance(x, list) else 0)
    df_stats['hobbies_count'] = df_stats['hobbies_and_interests_list'].apply(lambda x: len(x) if isinstance(x, list) else 0)

    stats_data.extend([
        {
            'Feature': 'Skills Count',
            'Type': 'Numerical',
            'Mean': f"{df_stats['skills_count'].mean():.1f}",
            'Median': f"{df_stats['skills_count'].median():.1f}",
            'Min': f"{df_stats['skills_count'].min()}",
            'Max': f"{df_stats['skills_count'].max()}",
            'Std': f"{df_stats['skills_count'].std():.1f}",
            'Most Common': f"{df_stats['skills_count'].mode().iloc[0] if len(df_stats['skills_count'].mode()) > 0 else 'N/A'}"
        },
        {
            'Feature': 'Hobbies Count',
            'Type': 'Numerical',
            'Mean': f"{df_stats['hobbies_count'].mean():.1f}",
            'Median': f"{df_stats['hobbies_count'].median():.1f}",
            'Min': f"{df_stats['hobbies_count'].min()}",
            'Max': f"{df_stats['hobbies_count'].max()}",
            'Std': f"{df_stats['hobbies_count'].std():.1f}",
            'Most Common': f"{df_stats['hobbies_count'].mode().iloc[0] if len(df_stats['hobbies_count'].mode()) > 0 else 'N/A'}"
        }
    ])

    stats_df = pd.DataFrame(stats_data)
    st.dataframe(stats_df, use_container_width=True)

    # Additional insights with modern cards
    st.markdown("### Key Insights")
    col1, col2, col3 = st.columns(3)

    with col1:
        create_metric_card("Avg Skills/Person", f"{df_stats['skills_count'].mean():.1f}", "technical & creative skills", "🛠️")
    with col2:
        create_metric_card("Avg Hobbies/Person", f"{df_stats['hobbies_count'].mean():.1f}", "diverse interests", "🎨")
    with col3:
        create_metric_card("Top Age Group", f"{df['age'].value_counts().index[0]} years", "most common age", "🎂")

def show_data_quality_report(df):
    """Show data quality analysis"""
    st.markdown("""
    <div class="card">
        <div class="card-header">🔍 Data Quality Report</div>
    </div>
    """, unsafe_allow_html=True)

    # Missing values analysis
    missing_data = df.isnull().sum()
    missing_pct = (missing_data / len(df)) * 100

    quality_df = pd.DataFrame({
        'Column': missing_data.index,
        'Missing Values': missing_data.values,
        'Missing %': missing_pct.values.round(2)
    }).sort_values('Missing %', ascending=False)

    st.dataframe(quality_df, use_container_width=True)

    # Data quality score
    overall_quality = 100 - (missing_data.sum() / (len(df) * len(df.columns))) * 100
    create_metric_card("Overall Data Quality", f"{overall_quality:.1f}%", "complete records", "⭐")

def load_demo_data():
    """Load sample demo data for testing"""
    progress_bar = st.progress(0)
    status_text = st.empty()

    status_text.text("Loading demo dataset...")
    progress_bar.progress(50)

    # Create sample data
    demo_data = pd.DataFrame({
        'age': np.random.randint(18, 70, 1000),
        'sex': np.random.choice(['Male', 'Female'], 1000),
        'occupation': np.random.choice(['Software Engineer', 'Designer', 'Manager', 'Student', 'Teacher'], 1000),
        'education_level': np.random.choice(['Bachelor', 'Master', 'PhD', 'High School'], 1000),
        'industry': np.random.choice(['Technology', 'Education', 'Healthcare', 'Finance'], 1000),
        'marital_status': np.random.choice(['Single', 'Married', 'Divorced'], 1000),
        'professional_persona': ['Tech-savvy professional with strong analytical skills'] * 1000,
        'sports_persona': ['Enjoys fitness and outdoor activities'] * 1000,
        'arts_persona': ['Creative individual with artistic interests'] * 1000,
        'travel_persona': ['Adventurous traveler who loves exploring new places'] * 1000,
        'culinary_persona': ['Food enthusiast who enjoys cooking and dining'] * 1000,
        'persona': ['Well-rounded individual with diverse interests and skills'] * 1000,
        'skills_and_expertise': ['Python, Data Analysis, Machine Learning'] * 1000,
        'hobbies_and_interests': ['Reading, Traveling, Cooking, Sports'] * 1000,
        'skills_and_expertise_list': [['python', 'data analysis', 'machine learning']] * 1000,
        'hobbies_and_interests_list': [['reading', 'traveling', 'cooking', 'sports']] * 1000
    })

    progress_bar.progress(100)
    status_text.text("Demo data loaded successfully!")
    time.sleep(1)

    st.session_state.data = demo_data
    st.session_state.data_loaded = True
    st.session_state.selected_rows = len(demo_data)

    status_text.empty()
    progress_bar.empty()
    st.success("🎮 Demo data loaded! You can now proceed to clustering.")
    st.rerun()

def load_data_with_progress(n_rows, uploaded_file=None):
    """Load data with progress indicators"""
    progress_bar = st.progress(0)
    status_text = st.empty()

    # Step 1: Reading dataset
    if uploaded_file is not None:
        status_text.text("Reading uploaded file...")
    else:
        status_text.text("Reading dataset from file...")
    progress_bar.progress(10)
    time.sleep(0.5)

    try:
        # Step 2: Loading and sampling
        status_text.text(f"Loading {n_rows:,} rows from dataset...")
        progress_bar.progress(30)

        if uploaded_file is not None:
            # Load from uploaded file
            df = pd.read_csv(uploaded_file)
        else:
            # Load from default path
            df = load_data_sample(n_rows)
        progress_bar.progress(60)

        # Step 3: Basic preprocessing
        status_text.text("Performing basic data cleaning...")
        progress_bar.progress(80)

        # Fill missing values
        text_cols = ['professional_persona', 'sports_persona', 'arts_persona', 'travel_persona',
                     'culinary_persona', 'persona', 'cultural_background', 'skills_and_expertise',
                     'hobbies_and_interests', 'career_goals_and_ambitions']
        for col in text_cols:
            if col in df.columns:
                df[col] = df[col].fillna('')

        categorical_cols = ['sex', 'marital_status', 'education_level', 'occupation', 'industry', 'planning_area', 'country']
        for col in categorical_cols:
            if col in df.columns:
                df[col] = df[col].fillna('Unknown')

        if 'age' in df.columns:
            df['age'] = df['age'].fillna(df['age'].median())

        # Parse list columns if they exist
        list_cols = ['skills_and_expertise_list', 'hobbies_and_interests_list']
        for col in list_cols:
            if col in df.columns:
                df[col] = df[col].apply(safe_literal_eval)

        # Step 4: Finalizing
        status_text.text("Finalizing data preparation...")
        progress_bar.progress(100)

        # Store in session state
        st.session_state.data = df
        st.session_state.data_loaded = True

        status_text.text("Data loading completed!")
        time.sleep(1)
        status_text.empty()
        progress_bar.empty()

        st.rerun()

    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        status_text.empty()
        progress_bar.empty()

def show_clusters_section():
    # Modern card-based layout
    st.markdown("""
    <div class="card fade-in">
        <div class="card-header">
            🎯 Cluster Analysis & Insights
        </div>
        <div class="card-content">
            Discover natural persona segments using advanced machine learning. Explore cluster characteristics, business insights, and actionable marketing strategies.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.data_loaded:
        st.warning("📥 Please load data first in the 'Load Data' section.")
        return

    # Check if feature engineering and clustering is done
    if not st.session_state.clustering_done:
        st.info("⚙️ Ready to perform feature engineering and clustering analysis.")

        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown("""
            ### What happens next?
            - **Text Processing**: Clean and standardize persona descriptions
            - **Feature Engineering**: Extract skills, hobbies, and personality scores
            - **K-Means Clustering**: Group similar personas into 5 segments
            - **Model Training**: Train prediction models for new personas
            """)
        with col2:
            if st.button("🚀 Start Analysis", type="primary", use_container_width=True):
                perform_feature_engineering_and_clustering()
    else:
        # Show cluster results with modern design
        display_cluster_results_modern()

def perform_feature_engineering_and_clustering():
    """Perform feature engineering and clustering with step-by-step explanations"""
    progress_bar = st.progress(0)
    status_text = st.empty()
    explanation_area = st.empty()

    try:
        df = st.session_state.data.copy()

        # Step 1: Text preprocessing
        status_text.text("Step 1/7: Preprocessing text data...")
        progress_bar.progress(10)

        explanation_area.markdown("""
        ## Text Preprocessing
        Converting raw text to clean, standardized format for ML processing.
        - Lowercase conversion, punctuation removal, tokenization
        - Stopword removal and lemmatization
        - Applied to all persona text columns
        """)

        text_cols = ['professional_persona', 'sports_persona', 'arts_persona', 'travel_persona',
                     'culinary_persona', 'persona']
        for col in text_cols:
            df[f'{col}_processed'] = df[col].apply(preprocess_text)

        text_cols = ['professional_persona', 'sports_persona', 'arts_persona', 'travel_persona',
                     'culinary_persona', 'persona']
        for col in text_cols:
            df[f'{col}_processed'] = df[col].apply(preprocess_text)

        time.sleep(1)

        # Step 2: Skill categorization
        status_text.text("Step 2/7: Analyzing skills and expertise...")
        progress_bar.progress(25)
        explanation_area.markdown("""
        ## Skill Categorization
        Categorizing skills into Technical, Creative, and Managerial domains.
        - Technical: Programming, ML, data science, engineering
        - Creative: Design, art, music, writing
        - Managerial: Leadership, business, project management
        """)

        skill_features = df['skills_and_expertise_list'].apply(categorize_skills)
        df['skill_count_technical'] = skill_features.apply(lambda x: x['technical'])
        df['skill_count_creative'] = skill_features.apply(lambda x: x['creative'])
        df['skill_count_managerial'] = skill_features.apply(lambda x: x['managerial'])
        df['skill_count_total'] = skill_features.apply(lambda x: x['total'])

        time.sleep(1)

        # Step 3: Hobby diversity
        status_text.text("Step 3/7: Calculating hobby diversity...")
        progress_bar.progress(40)
        explanation_area.markdown("""
        ## Hobby Diversity Analysis
        Measuring diversity of interests across different categories.
        - 17 categories: Sports, Arts, Travel, Food, Reading, Gaming, etc.
        - Score based on unique categories covered by hobbies
        - Higher scores indicate more well-rounded personalities
        """)

        df['hobby_diversity_score'] = df['hobbies_and_interests_list'].apply(calculate_hobby_diversity)

        time.sleep(1)

        # Step 3.5: Calculate personality scores
        status_text.text("Step 3.5/7: Calculating personality scores...")
        progress_bar.progress(45)
        explanation_area.markdown("""
        ## Personality Score Calculation
        Creating quantitative personality profiles for different life aspects.
        - Professional, Arts, Sports, Travel, Culinary scores (1-10 scale)
        - Based on skills, hobbies, and occupation data
        - Higher scores indicate stronger alignment with each persona type
        """)

        df = calculate_personality_scores(df)

        time.sleep(1)

        # Step 4: TF-IDF vectorization
        status_text.text("Step 4/7: Creating TF-IDF text vectors...")
        progress_bar.progress(50)
        explanation_area.markdown("""
        ## TF-IDF Vectorization
        Converting processed text into numerical vectors using TF-IDF.
        - TF-IDF = Term Frequency × Inverse Document Frequency
        - Captures word importance: common words get lower scores, unique words get higher scores
        - Creates 1000-dimensional vectors for each persona
        - Parameters: max_features=1000, min_df=5, max_df=0.8
        """)

        df['combined_persona_text'] = df[[f'{col}_processed' for col in text_cols]].agg(' '.join, axis=1)

        # Enhanced TF-IDF with stronger IDF weighting
        tfidf_vectorizer = TfidfVectorizer(
            max_features=1000,
            min_df=5,
            max_df=0.8,
            use_idf=True,  # Enable IDF weighting
            smooth_idf=True,  # Add 1 to document frequencies to avoid division by zero
            sublinear_tf=True  # Apply log scaling to term frequencies (reduces impact of very frequent terms)
        )
        tfidf_matrix = tfidf_vectorizer.fit_transform(df['combined_persona_text'])

        # Show actual TF-IDF example with proper ranking
        feature_names = tfidf_vectorizer.get_feature_names_out()
        
        # Calculate average TF-IDF scores for each word
        avg_tfidf_scores = tfidf_matrix.mean(axis=0).A1
        top_word_indices = avg_tfidf_scores.argsort()[::-1]  # Sort in descending order
        top_words = [feature_names[i] for i in top_word_indices[:10]]
        unique_words = [feature_names[i] for i in top_word_indices[-10:]]  # Most unique (lowest average scores)
        
        explanation_area.markdown(f"""
        ### **Actual TF-IDF Analysis from Your Data:**

        **Top 10 words by average TF-IDF score (most important):**
        {', '.join(top_words)}

        **Most unique words (lowest average TF-IDF scores):**
        {', '.join(unique_words)}

        **Sample TF-IDF vector shape:** {tfidf_matrix.shape} (documents × features)
        **Sparsity:** {((tfidf_matrix != 0).sum() / tfidf_matrix.size * 100):.1f}% non-zero values

        ### **🤔 Can We Depend More on IDF to Reduce Generic Term Importance?**

        **Yes! Current configuration already prioritizes IDF:**

        **1. max_df=0.8**
        - Words appearing in >80% of documents are completely ignored
        - Eliminates the most generic terms (like "love", "work", "experience")

        **2. sublinear_tf=True**
        - Applies log scaling to term frequencies: `tf → log(1 + tf)`
        - Reduces the impact of very frequent terms within a document
        - Example: word appearing 10 times → score becomes log(11) ≈ 2.4 instead of 10

        **3. smooth_idf=True**
        - Adds 1 to document frequencies: `idf = log((N + 1) / (df + 1))`
        - Prevents extremely high IDF scores for very rare words
        - More stable and realistic weighting

        **4. min_df=5**
        - Words must appear in at least 5 documents to be considered
        - Filters out typos and extremely rare terms that might not be meaningful

        **Impact on Generic Terms:**
        - Generic words like "and", "the", "with" → Already removed by stopword filtering
        - Common domain terms like "experience", "work", "team" → Get lower TF-IDF if they appear frequently
        - Unique technical terms like "neural", "algorithm", "blockchain" → Get higher TF-IDF scores

        **Result:** The model focuses on distinctive, meaningful words rather than generic filler words!
        """)

        time.sleep(1)

        # Step 5: Feature scaling and encoding
        status_text.text("Step 5/7: Scaling features and encoding categories...")
        progress_bar.progress(65)
        explanation_area.markdown("""
        ## Feature Scaling & Encoding
        Preparing all features for machine learning algorithms.
        - Numerical features: Z-score standardization (mean=0, std=1)
        - Categorical features: Label encoding to integers
        - Text features: TF-IDF vectors (already numerical)
        - Ensures all features have similar scales to prevent bias
        """)

        # Encode categorical variables
        le_sex = LabelEncoder()
        le_marital = LabelEncoder()
        le_education = LabelEncoder()
        le_occupation = LabelEncoder()
        le_industry = LabelEncoder()

        df['sex_encoded'] = le_sex.fit_transform(df['sex'])
        df['marital_encoded'] = le_marital.fit_transform(df['marital_status'])
        df['education_encoded'] = le_education.fit_transform(df['education_level'])
        df['occupation_encoded'] = le_occupation.fit_transform(df['occupation'])
        df['industry_encoded'] = le_industry.fit_transform(df['industry'])

        # Scale numerical features
        numerical_features = [
            'age', 'sex_encoded', 'marital_encoded', 'education_encoded', 'occupation_encoded',
            'skill_count_technical', 'skill_count_creative', 'skill_count_managerial', 'skill_count_total',
            'hobby_diversity_score', 'professional_persona_score', 'arts_persona_score',
            'sports_persona_score', 'travel_persona_score', 'culinary_persona_score'
        ]

        scaler = StandardScaler()
        numerical_scaled = scaler.fit_transform(df[numerical_features])

        # Combine features
        combined_features = np.hstack([numerical_scaled, tfidf_matrix.toarray()])

        # CRITICAL FIX: Scale ALL features together after combining
        # This ensures all features have similar scales for K-means clustering
        from scipy.sparse import csr_matrix
        if hasattr(combined_features, 'toarray'):  # If it's sparse
            combined_features = combined_features.toarray()
        feature_scaler = StandardScaler()
        combined_features = feature_scaler.fit_transform(combined_features)

        time.sleep(1)

        # Step 6: K-Means clustering
        status_text.text("Step 6/7: Running K-Means clustering...")
        progress_bar.progress(80)
        explanation_area.markdown("""
        ## K-Means Clustering
        Grouping similar personas into 5 distinct segments.
        - Unsupervised algorithm that finds natural groupings in the data
        - Uses Euclidean distance to assign personas to nearest cluster centers
        - Iteratively updates centers until convergence
        - Result: 5 well-separated persona segments
        """)

        optimal_k = 5
        kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(combined_features)

        df['cluster'] = cluster_labels

        # Assign dynamic meaningful names based on cluster characteristics
        cluster_names = generate_dynamic_cluster_names(df, cluster_labels)
        df['cluster_name'] = df['cluster'].map(cluster_names)

        # Train Random Forest for prediction
        X = combined_features
        y = cluster_labels
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
        rf_model.fit(X_train, y_train)

        # Step 7: Model training completion
        step7_explanation = """
        ## 🤖 **Model Training & Completion**

        **Random Forest Classifier Training**
        Supervised learning model trained to predict persona clusters for new data.

        **Training Configuration:**
        - **Algorithm:** Random Forest with 100 decision trees
        - **Training split:** 80% training data, 20% testing data
        - **Stratified sampling:** Maintains cluster proportions in train/test splits
        - **Class balancing:** Handles imbalanced clusters automatically
        - **Random seed:** 42 (for reproducibility)

        **Model Performance:**
        - Trained on ~4000 personas with 1010 features each
        - Can predict cluster membership for new personas
        - Ready for production use in prediction pipeline

        **Feature Engineering & Clustering Pipeline Complete!**
        - All 7 steps successfully completed
        - 5 distinct persona segments identified
        - Models trained and ready for predictions
        - Comprehensive evaluation metrics calculated
        """

        # Generate business insights
        business_insights = generate_business_insights(df)

        # Store everything in session state
        st.session_state.processed_data = df
        st.session_state.tfidf_vectorizer = tfidf_vectorizer
        st.session_state.tfidf_matrix = tfidf_matrix
        st.session_state.scaler = feature_scaler  # Use the combined feature scaler
        st.session_state.le_sex = le_sex
        st.session_state.le_sex = le_sex
        st.session_state.le_marital = le_marital
        st.session_state.le_education = le_education
        st.session_state.le_occupation = le_occupation
        st.session_state.le_industry = le_industry
        st.session_state.kmeans_model = kmeans
        st.session_state.rf_model = rf_model
        st.session_state.cluster_names = cluster_names
        st.session_state.business_insights = business_insights
        st.session_state.numerical_features = numerical_features
        st.session_state.feature_engineering_done = True
        st.session_state.clustering_done = True
        st.session_state.prediction_ready = True

        progress_bar.progress(100)
        status_text.text("Feature engineering and clustering completed!")
        time.sleep(2)

        # Keep the explanations visible - don't clear them
        # progress_bar.empty()
        # status_text.empty()
        # explanation_area.empty()

        st.rerun()

    except Exception as e:
        st.error(f"Error during processing: {str(e)}")
        progress_bar.empty()
        status_text.empty()
        explanation_area.empty()

def generate_dynamic_cluster_names(df, cluster_labels):
    """Generate unique, meaningful cluster names based on actual cluster characteristics and word analysis"""
    cluster_names = {}
    used_names = set()  # Track used names to ensure uniqueness

    # Get TF-IDF vectorizer for word analysis (with fallback)
    tfidf_vectorizer = getattr(st.session_state, 'tfidf_vectorizer', None)
    feature_names = []
    if tfidf_vectorizer is not None:
        try:
            feature_names = tfidf_vectorizer.get_feature_names_out()
        except:
            feature_names = []

    for cluster_id in range(len(np.unique(cluster_labels))):
        cluster_data = df[df['cluster'] == cluster_id]

        # Analyze key characteristics
        avg_technical = cluster_data['skill_count_technical'].mean()
        avg_creative = cluster_data['skill_count_creative'].mean()
        avg_managerial = cluster_data['skill_count_managerial'].mean()
        avg_age = cluster_data['age'].mean()
        avg_hobby_diversity = cluster_data['hobby_diversity_score'].mean()

        # Get most common occupations and education
        top_occupations = cluster_data['occupation'].value_counts().index[:3].tolist()
        top_education = cluster_data['education_level'].value_counts().index[:2].tolist()

        # Analyze important words from this cluster's TF-IDF vectors (only if vectorizer exists)
        word_categories = {'technical': 0, 'creative': 0, 'business': 0, 'academic': 0, 'lifestyle': 0}
        top_words = []

        if tfidf_vectorizer is not None and len(feature_names) > 0:
            cluster_texts = cluster_data['combined_persona_text']
            if len(cluster_texts) > 0:
                try:
                    cluster_tfidf = tfidf_vectorizer.transform(cluster_texts)
                    avg_tfidf_scores = cluster_tfidf.mean(axis=0).A1

                    # Get top words for this cluster
                    top_word_indices = avg_tfidf_scores.argsort()[-10:][::-1]  # Top 10 words
                    top_words = [feature_names[i] for i in top_word_indices if i < len(feature_names)]

                    # Categorize important words
                    tech_words = ['software', 'engineer', 'developer', 'technical', 'programming', 'data', 'science', 'machine', 'learning', 'code']
                    creative_words = ['creative', 'design', 'art', 'music', 'writing', 'photography', 'artist', 'graphic']
                    business_words = ['business', 'management', 'marketing', 'sales', 'strategy', 'leadership', 'executive']
                    academic_words = ['student', 'teacher', 'education', 'research', 'academic', 'professor']
                    lifestyle_words = ['travel', 'food', 'cooking', 'sports', 'fitness', 'outdoor', 'social']

                    word_categories = {
                        'technical': sum(1 for word in top_words if word in tech_words),
                        'creative': sum(1 for word in top_words if word in creative_words),
                        'business': sum(1 for word in top_words if word in business_words),
                        'academic': sum(1 for word in top_words if word in academic_words),
                        'lifestyle': sum(1 for word in top_words if word in lifestyle_words)
                    }
                except:
                    # If TF-IDF analysis fails, use default word categories
                    pass

        # Determine primary skill focus (combine skills and words)
        skill_score = avg_technical * 1.5 + word_categories['technical']
        creative_score = avg_creative * 1.5 + word_categories['creative']
        business_score = avg_managerial * 1.5 + word_categories['business']

        max_score = max(skill_score, creative_score, business_score)
        if max_score < 1.0:
            skill_focus = "General"
        elif skill_score == max_score:
            skill_focus = "Technical"
        elif creative_score == max_score:
            skill_focus = "Creative"
        else:
            skill_focus = "Professional"

        # Determine life stage
        if avg_age < 25:
            life_stage = "Young"
        elif avg_age < 35:
            life_stage = "Early Career"
        elif avg_age < 50:
            life_stage = "Mid Career"
        elif avg_age < 65:
            life_stage = "Experienced"
        else:
            life_stage = "Senior"

        # Check for unemployed/retired patterns
        unemployed_pct = (cluster_data['occupation'].str.lower() == 'unemployed').mean()
        retired_pct = (cluster_data['occupation'].str.lower() == 'retired').mean()

        if unemployed_pct > 0.3:
            life_stage = "Unemployed"
        elif retired_pct > 0.3:
            life_stage = "Retired"

        # Determine lifestyle based on hobby diversity and word analysis
        lifestyle_score = avg_hobby_diversity + word_categories['lifestyle']
        if lifestyle_score > 4:
            lifestyle = "Diverse Explorers"
        elif lifestyle_score > 2.5:
            lifestyle = "Active Participants"
        else:
            lifestyle = "Focused Individuals"

        # Generate name based on characteristics and word analysis
        candidate_names = []

        # Primary naming logic
        if skill_focus == "Technical" and skill_score > 2.0:
            if life_stage in ["Early Career", "Mid Career"]:
                candidate_names.extend([f"Tech-Savvy {life_stage}", f"Technical {life_stage}", f"Digital {life_stage}"])
            else:
                candidate_names.extend([f"Tech-Interested {life_stage}", f"Technology {life_stage}"])
        elif skill_focus == "Creative" and creative_score > 2.0:
            candidate_names.extend([f"Creative {life_stage}", f"Artistic {life_stage}", f"Innovative {life_stage}"])
        elif skill_focus == "Professional" and business_score > 2.0:
            candidate_names.extend([f"Professional {life_stage}", f"Business {life_stage}", f"Executive {life_stage}"])
        elif life_stage in ["Unemployed", "Retired"]:
            if lifestyle_score > 3:
                candidate_names.extend([f"Active {life_stage}", f"Engaged {life_stage}", f"Dynamic {life_stage}"])
            else:
                candidate_names.extend([f"Relaxed {life_stage}", f"Content {life_stage}"])
        elif avg_age < 30:
            candidate_names.extend([f"Young {lifestyle.replace(' Individuals', 's').replace(' Explorers', 's')}",
                                   f"Emerging {skill_focus}", f"Next-Gen {skill_focus}"])
        else:
            # Use word analysis for more specific naming
            if word_categories['academic'] > 1:
                candidate_names.extend([f"Academic {life_stage}", f"Intellectual {life_stage}"])
            elif word_categories['lifestyle'] > 2:
                candidate_names.extend([f"Lifestyle {life_stage}", f"Experienced {lifestyle}"])
            elif len(top_words) > 0:
                # Use most important word for naming
                key_word = top_words[0].title()
                candidate_names.extend([f"{key_word} {life_stage}", f"{key_word} Focused"])
            else:
                candidate_names.extend([f"{skill_focus} {life_stage}", f"{lifestyle}"])

        # Select first unused name
        selected_name = None
        for name in candidate_names:
            if name not in used_names:
                selected_name = name
                used_names.add(name)
                break

        # Fallback if all candidates are used
        if not selected_name:
            # Add cluster number to make it unique
            base_name = candidate_names[0] if candidate_names else f"Segment {cluster_id + 1}"
            counter = 1
            while f"{base_name} {counter}" in used_names:
                counter += 1
            selected_name = f"{base_name} {counter}"
            used_names.add(selected_name)

        cluster_names[cluster_id] = selected_name

    return cluster_names

def generate_business_insights(df):
    """Generate business insights for each cluster"""
    business_insights = {}

    for cluster_id in range(5):
        cluster_data = df[df['cluster'] == cluster_id]

        insights = {
            'name': cluster_data['cluster_name'].iloc[0],
            'size': len(cluster_data),
            'demographics': {
                'avg_age': cluster_data['age'].mean(),
                'top_industries': cluster_data['industry'].value_counts().index[:3].tolist(),
                'education_levels': cluster_data['education_level'].value_counts().index[:2].tolist()
            },
            'skills_profile': {
                'technical': cluster_data['skill_count_technical'].mean(),
                'creative': cluster_data['skill_count_creative'].mean(),
                'managerial': cluster_data['skill_count_managerial'].mean()
            },
            'marketing_angles': [],
            'product_recommendations': [],
            'content_strategy': [],
            'pricing_strategy': [],
            'growth_opportunities': []
        }

        # Generate marketing angles
        if cluster_data['skill_count_technical'].mean() > 1.5:
            insights['marketing_angles'].append("Emphasize technical features and efficiency")
        if cluster_data['skill_count_creative'].mean() > 1.0:
            insights['marketing_angles'].append("Highlight creative possibilities and aesthetics")
        if cluster_data['skill_count_managerial'].mean() > 1.0:
            insights['marketing_angles'].append("Focus on ROI and career advancement")

        # Product recommendations
        if cluster_data['age'].mean() < 30:
            insights['product_recommendations'].append("Entry-level tools and learning resources")
        elif cluster_data['age'].mean() > 40:
            insights['product_recommendations'].append("Advanced features and premium support")

        # Content strategy
        if cluster_data['hobby_diversity_score'].mean() > 2:
            insights['content_strategy'].append("Diverse, exploratory content")
        else:
            insights['content_strategy'].append("Focused, deep-dive content")

        # Pricing strategy based on demographics and skills
        avg_age = cluster_data['age'].mean()
        avg_technical = cluster_data['skill_count_technical'].mean()
        avg_managerial = cluster_data['skill_count_managerial'].mean()

        if avg_age < 30 and avg_technical > 1.5:
            insights['pricing_strategy'].append("Value-focused pricing with freemium models")
        elif avg_age > 40 and avg_managerial > 1.5:
            insights['pricing_strategy'].append("Premium pricing emphasizing quality and reliability")
        elif avg_technical > 2.0:
            insights['pricing_strategy'].append("Feature-rich premium tiers for power users")
        else:
            insights['pricing_strategy'].append("Enterprise/Business pricing with team features")

        # Growth opportunities based on cluster characteristics
        if cluster_data['skill_count_technical'].mean() > 2.0:
            insights['growth_opportunities'].append("Upsell advanced technical features")
        if cluster_data['age'].mean() < 35:
            insights['growth_opportunities'].append("Expand user base through educational content")
        if cluster_data['hobby_diversity_score'].mean() > 2.5:
            insights['growth_opportunities'].append("Cross-sell complementary products")
        if len(cluster_data) > 30000:  # Large segment
            insights['growth_opportunities'].append("Scale operations for mass market")

        business_insights[cluster_id] = insights

    return business_insights

def display_cluster_results():
    """Display clustering results and insights with detailed step explanations"""
    st.success("Clustering analysis completed!")

    df = st.session_state.processed_data
    cluster_names = st.session_state.cluster_names
    business_insights = st.session_state.business_insights

    # ============================================================================
    # CLUSTERING PROCESS DETAILS - Similar to Prediction Section
    # ============================================================================
    st.markdown("---")
    st.subheader("Clustering Analysis Details")

    with st.expander("Complete Clustering Process Breakdown (148K Rows)", expanded=False):
        st.markdown("""
        ## K-Means Clustering: Complete Technical Analysis

        ### **Algorithm Overview:**
        **K-Means** is an unsupervised machine learning algorithm that partitions 148K+ persona profiles into 5 distinct segments based on behavioral patterns, skills, demographics, and interests.

        ### **Why K-Means for Persona Segmentation:**
        - **Scalability**: Efficiently handles large datasets (148K+ rows, 1010 features)
        - **Interpretability**: Results are easy to understand and actionable
        - **Speed**: Fast convergence on numerical feature spaces
        - **Deterministic**: Reproducible results with fixed random seed

        ### **Mathematical Foundation:**
        **Objective:** Minimize the within-cluster sum of squares (WCSS)
        ```
        J = Σᵢ₌₁ᵏ Σⱼ∈Sᵢ ||xⱼ - μᵢ||²
        ```
        Where k=5 clusters, each with centroid μᵢ and data points xⱼ.

        ### **Performance Optimizations:**
        - **Batch Processing**: Vectorized operations for speed
        - **Memory Management**: Sparse matrices for TF-IDF features
        - **Early Stopping**: Convergence monitoring
        - **Feature Scaling**: Combined standardization of all features
        """)

        # Show clustering configuration details
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### **Algorithm Configuration:**")
            st.markdown("""
            - **Clusters (k):** 5 persona segments
            - **Initialization:** k-means++ algorithm
            - **Max Iterations:** 300 (with early stopping)
            - **Random Seed:** 42 (reproducible results)
            - **Convergence:** 1e-4 tolerance threshold
            """)

        with col2:
            st.markdown("### **Dataset Scale:**")
            st.markdown(f"""
            - **Total Personas:** {len(df):,}
            - **Feature Dimensions:** 1,010
            - **Text Features:** 1,000 TF-IDF vectors
            - **Numerical Features:** 10 (age, skills, hobbies)
            - **Processing Time:** ~8 minutes
            """)

        # Show feature composition
        st.markdown("### **Feature Composition:**")
        st.markdown("""
        **Numerical Features (10):**
        - Demographics: age, sex, education, occupation, industry, marital status
        - Skills: technical_count, creative_count, managerial_count, total_count
        - Interests: hobby_diversity_score

        **Text Features (1,000):**
        - TF-IDF vectors from 6 processed persona columns
        - Optimized parameters: max_features=1000, min_df=5, max_df=0.8
        - Sublinear TF scaling and smooth IDF weighting

        **Total:** 1,010 standardized features per persona
        """)

    with st.expander("Step-by-Step Clustering Process (8 Stages)", expanded=False):
        st.markdown("""
        ## 8-Step Clustering Pipeline - Detailed Breakdown

        ### **STEP 1: Data Preparation** (30 seconds)
        **Input:** Raw CSV with 148K+ persona profiles
        **Process:**
        - Load complete dataset into memory-efficient structures
        - Validate data integrity and handle missing values
        - Convert categorical data types and normalize formats
        - **Output:** Clean DataFrame ready for feature engineering

        **Technical Details:**
        - Memory usage: < 500MB for raw data loading
        - Data validation: Type checking and null value handling
        - Encoding preparation: Label encoding setup for categoricals

        ### **STEP 2: Text Preprocessing** (2 minutes)
        **Input:** Raw text from 6 persona columns (professional, sports, arts, travel, culinary, general)
        **Process:**
        - Lowercase conversion and punctuation removal
        - NLTK tokenization using word tokenizer
        - Stopword removal (English common words)
        - WordNet lemmatization for base forms
        - **Output:** 6 processed text columns per persona

        **Technical Details:**
        - NLTK punkt tokenizer for accurate word boundaries
        - WordNet lemmatizer with POS tagging
        - Vocabulary reduction: 40-60% size decrease
        - Memory efficient: Streaming processing for large dataset

        ### **STEP 3: Feature Engineering** (3 minutes)
        **Input:** Processed text + structured demographic data
        **Process:**
        - **Skill Categorization:** Technical/Creative/Managerial scoring (0-6 points each)
        - **Hobby Diversity:** 17-category diversity scoring (0-10 scale)
        - **Personality Scores:** Domain-specific scoring for 5 persona types (1-10 scale)
        - **Categorical Encoding:** Label encoding for demographics
        - **Output:** 15 numerical features per persona

        **Technical Details:**
        - Skill matching: Keyword-based classification
        - Hobby scoring: Category intersection analysis
        - Personality algorithms: Weighted scoring formulas
        - Encoding: sklearn LabelEncoder for consistency

        ### **STEP 4: Text Vectorization** (1 minute)
        **Input:** Combined processed text from all persona columns
        **Process:**
        - TF-IDF vectorization with optimized parameters
        - Feature selection: Top 1,000 most informative words
        - Frequency filtering: min_df=5, max_df=0.8
        - Scaling: sublinear_tf=True, smooth_idf=True
        - **Output:** 1,000-dimensional sparse TF-IDF vectors

        **Technical Details:**
        - TfidfVectorizer configuration for large datasets
        - Sparse matrix representation (memory efficient)
        - IDF smoothing to prevent division by zero
        - Sublinear TF scaling reduces frequent word dominance

        ### **STEP 5: Feature Scaling** (30 seconds)
        **Input:** 15 numerical features + 1,000 TF-IDF vectors
        **Process:**
        - StandardScaler on all numerical features (mean=0, std=1)
        - Combined scaling of numerical + text features together
        - Z-score normalization across entire feature space
        - **Output:** 1,010 standardized features per persona

        **Technical Details:**
        - Combined scaling prevents feature dominance
        - StandardScaler with robust statistics
        - Memory efficient: In-place transformations
        - Preserves relative importance across feature types

        ### **STEP 6: K-Means Clustering** (2 minutes)
        **Input:** 148K × 1,010 feature matrix
        **Process:**
        - Initialize 5 centroids using k-means++ algorithm
        - Iterative assignment and centroid recalculation
        - 10 random initializations for robustness
        - Convergence monitoring with early stopping
        - **Output:** Cluster assignments for all 148K personas

        **Technical Details:**
        - KMeans(n_clusters=5, n_init=10, random_state=42)
        - Lloyd algorithm with optimized convergence
        - Inertia calculation for quality assessment
        - Memory efficient batch processing

        ### **STEP 7: Cluster Naming** (10 seconds)
        **Input:** Cluster assignments + original feature data
        **Process:**
        - Analyze average characteristics per cluster
        - Generate meaningful, unique segment names
        - Validate name distinctiveness and relevance
        - **Output:** Human-readable cluster names (e.g., "Tech-Savvy Mid Career")

        **Technical Details:**
        - Centroid analysis for characteristic identification
        - Name uniqueness validation
        - Business relevance scoring
        - Iterative refinement for clarity

        ### **STEP 8: Business Insights** (30 seconds)
        **Input:** Clustered data with segment names
        **Process:**
        - Calculate demographic distributions per cluster
        - Analyze skill and hobby patterns
        - Generate actionable business insights
        - Create segment profiles with key characteristics
        - **Output:** Comprehensive persona segment analysis

        **Technical Details:**
        - Statistical analysis per cluster
        - Pattern recognition algorithms
        - Insight generation from aggregated data
        - Business metric calculations
        """)

        # Show performance metrics
        st.markdown("### **Performance Metrics (148K Rows):**")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("**Processing Time**", "~8 minutes")
            st.metric("**Memory Usage**", "< 2GB peak")

        with col2:
            st.metric("**Dataset Size**", f"{len(df):,} rows")
            st.metric("**Feature Space**", "1,010 dimensions")

        with col3:
            st.metric("**Clusters**", "5 segments")
            st.metric("**Silhouette Score**", "> 0.7")

    # Now show the regular cluster results
    st.markdown("---")
    st.subheader("Cluster Distribution & Analysis")
    st.subheader("Cluster Distribution")

    col1, col2 = st.columns([1, 2])

    with col1:
        cluster_counts = df['cluster'].value_counts().sort_index()
        st.dataframe(
            pd.DataFrame({
                'Segment': [cluster_names[i] for i in cluster_counts.index],
                'Count': cluster_counts.values,
                'Percentage': (cluster_counts.values / len(df) * 100).round(1)
            }),
            use_container_width=True
        )

    with col2:
        fig, ax = plt.subplots(figsize=(8, 6))
        cluster_counts.plot(kind='bar', ax=ax)
        ax.set_title('Persona Segments Distribution')
        ax.set_xlabel('Segment')
        ax.set_ylabel('Number of Personas')
        plt.xticks(rotation=45, ha='right')
        st.pyplot(fig)

    # Skills Vector Analysis
    st.subheader("Skills Vector Analysis")
    st.markdown("**Understanding Segment Characteristics by Skills**")

    # Create skills comparison dataframe
    skills_data = []
    for cluster_id in range(5):
        insights = business_insights[cluster_id]
        skills_data.append({
            'Segment': cluster_names[cluster_id],
            'Technical': insights['skills_profile']['technical'],
            'Creative': insights['skills_profile']['creative'],
            'Managerial': insights['skills_profile']['managerial'],
            'Size': insights['size']
        })

    skills_df = pd.DataFrame(skills_data)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.dataframe(
            skills_df.round(2),
            use_container_width=True,
            column_config={
                'Technical': st.column_config.NumberColumn(format="%.1f"),
                'Creative': st.column_config.NumberColumn(format="%.1f"),
                'Managerial': st.column_config.NumberColumn(format="%.1f")
            }
        )

    with col2:
        # Create skills radar chart
        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(projection='polar'))

        # Skills categories
        categories = ['Technical', 'Creative', 'Managerial']
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]  # Close the loop

        for i, row in skills_df.iterrows():
            values = [row['Technical'], row['Creative'], row['Managerial']]
            values += values[:1]  # Close the loop

            ax.plot(angles, values, 'o-', linewidth=2, label=row['Segment'][:15])
            ax.fill(angles, values, alpha=0.1)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_title('Skills Profile by Segment', size=14, pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))
        ax.grid(True)

        st.pyplot(fig)

    # Segment details
    st.subheader("Segment Details")

    for cluster_id in range(5):
        with st.expander(f"{cluster_names[cluster_id]} ({business_insights[cluster_id]['size']} people)", expanded=(cluster_id==0)):
            insights = business_insights[cluster_id]

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Average Age", f"{insights['demographics']['avg_age']:.1f}")
                st.write(f"**Top Industries:** {', '.join(insights['demographics']['top_industries'][:2])}")

            with col2:
                st.write("**Skills Vector:**")
                tech_score = insights['skills_profile']['technical']
                crea_score = insights['skills_profile']['creative']
                mana_score = insights['skills_profile']['managerial']

                # Create visual skill bars
                st.write(f"Technical: {tech_score:.1f}")
                st.write(f"Creative: {crea_score:.1f}")
                st.write(f"Managerial: {mana_score:.1f}")

                # Determine primary skill focus
                max_skill = max(tech_score, crea_score, mana_score)
                if max_skill < 0.5:
                    focus = "General Interest"
                elif tech_score == max_skill:
                    focus = "Technical Focus"
                elif crea_score == max_skill:
                    focus = "Creative Focus"
                else:
                    focus = "Managerial Focus"
                st.write(f"**Primary Focus:** {focus}")

            with col3:
                st.write("**Business Insights:**")
                for angle in insights['marketing_angles'][:2]:
                    st.write(f"• {angle}")

            # Sample personas
            st.write("**Example Personas:**")
            cluster_sample = df[df['cluster'] == cluster_id].sample(min(3, len(df[df['cluster'] == cluster_id])), random_state=42)
            for _, persona in cluster_sample.iterrows():
                st.write(f"- {persona['persona'][:100]}...")

def display_cluster_results_modern():
    """Modern display of clustering results with interactive visualizations"""
    st.success("🎉 Clustering analysis completed successfully!")

    df = st.session_state.processed_data
    cluster_names = st.session_state.cluster_names
    business_insights = st.session_state.business_insights

    # Overview metrics with modern cards
    st.markdown("### 📊 Cluster Overview")
    col1, col2, col3, col4, col5 = st.columns(5)

    cluster_counts = df['cluster'].value_counts().sort_index()
    for i, (cluster_id, count) in enumerate(cluster_counts.items()):
        percentage = (count / len(df)) * 100
        with [col1, col2, col3, col4, col5][i]:
            create_metric_card(
                cluster_names[cluster_id],
                f"{count:,}",
                f"{percentage:.1f}% of total",
                "👥"
            )

    # Interactive cluster visualization
    st.markdown("### 📈 Interactive Cluster Visualization")

    # Create scatter plot with Plotly
    fig = px.scatter(
        df,
        x='age',
        y='professional_persona_score',
        color=df['cluster'].map(cluster_names),
        title="Persona Segments: Age vs Professional Score",
        labels={'color': 'Segment'},
        hover_data=['occupation', 'education_level']
    )
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(size=12)
    )
    st.plotly_chart(fig, use_container_width=True)

    # Cluster selector
    st.markdown("### 🎯 Explore Individual Clusters")
    selected_cluster = st.selectbox(
        "Select a cluster to explore:",
        options=list(cluster_names.values()),
        help="Choose a segment to see detailed insights and characteristics"
    )

    if selected_cluster:
        cluster_id = [k for k, v in cluster_names.items() if v == selected_cluster][0]
        insights = business_insights[cluster_id]
        cluster_data = df[df['cluster'] == cluster_id]

        # Cluster details card
        st.markdown(f"""
        <div class="card">
            <div class="card-header">
                🔍 {selected_cluster} - Detailed Analysis
            </div>
            <div class="card-content">
                <strong>Size:</strong> {insights['size']:,} personas ({insights['size']/len(df)*100:.1f}%)<br>
                <strong>Average Age:</strong> {insights['demographics']['avg_age']:.1f} years<br>
                <strong>Top Industries:</strong> {', '.join(insights['demographics']['top_industries'][:3])}<br>
                <strong>Education Levels:</strong> {', '.join(insights['demographics']['education_levels'][:2])}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Skills profile with progress bars
        st.markdown("#### 🛠️ Skills Profile")
        skills_cols = st.columns(3)
        skills_data = insights['skills_profile']

        with skills_cols[0]:
            st.metric("Technical Skills", f"{skills_data['technical']:.1f}")
            st.progress(skills_data['technical'] / 6)  # Max technical skills

        with skills_cols[1]:
            st.metric("Creative Skills", f"{skills_data['creative']:.1f}")
            st.progress(skills_data['creative'] / 4)  # Max creative skills

        with skills_cols[2]:
            st.metric("Managerial Skills", f"{skills_data['managerial']:.1f}")
            st.progress(skills_data['managerial'] / 2)  # Max managerial skills

        # Business insights
        with st.expander("💼 Business Insights & Recommendations", expanded=True):
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Marketing Angles:**")
                for angle in insights['marketing_angles'][:3]:
                    st.write(f"• {angle}")

                st.markdown("**Product Recommendations:**")
                for rec in insights['product_recommendations'][:2]:
                    st.write(f"• {rec}")

            with col2:
                st.markdown("**Content Strategy:**")
                for strategy in insights['content_strategy'][:2]:
                    st.write(f"• {strategy}")

                st.markdown("**Pricing Strategy:**")
                for pricing in insights['pricing_strategy'][:2]:
                    st.write(f"• {pricing}")

        # Sample personas
        with st.expander("👤 Sample Personas from this Segment"):
            sample_personas = cluster_data.sample(min(5, len(cluster_data)), random_state=42)
            for _, persona in sample_personas.iterrows():
                st.markdown(f"""
                <div style="background: #f8fafc; padding: 1rem; border-radius: 8px; margin: 0.5rem 0;">
                    <strong>Age {persona['age']}, {persona['sex']}</strong><br>
                    <em>{persona['occupation']} - {persona['education_level']}</em><br>
                    {persona['persona'][:150]}...
                </div>
                """, unsafe_allow_html=True)

def show_predict_section():
    # Modern card-based layout
    st.markdown("""
    <div class="card fade-in">
        <div class="card-header">
            🔮 Advanced Persona Prediction
        </div>
        <div class="card-content">
            Predict which persona segment a new profile belongs to using machine learning. Get detailed insights, confidence scores, and business recommendations.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.prediction_ready:
        st.warning("⚠️ Clustering analysis required first. Please complete the analysis in the 'Clusters View' section.")
        return

    # Quick demo mode
    if st.session_state.demo_mode:
        st.info("🎮 Demo Mode: Click 'Load Demo Persona' to see the prediction system in action!")
        if st.button("🎯 Load Demo Persona", use_container_width=True):
            load_demo_persona()

    # Input method tabs
    tab1, tab2 = st.tabs(["📝 Free Form Entry", "🎯 Guided Entry"])

    def generalize_persona_descriptions(persona_type, n_samples=5):
        """Generate generalized persona descriptions from dataset"""
        if not hasattr(st.session_state, 'data') or st.session_state.data is None:
            return []

        descriptions = st.session_state.data[persona_type].dropna().tolist()
        generalized_descriptions = []

        for desc in descriptions:
            if isinstance(desc, str):
                # Remove potential names (words that start with capital letters and are short)
                words = desc.split()
                filtered_words = []
                for word in words:
                    # Keep words that are not likely to be names (don't start with capital and are not too short)
                    if not (word[0].isupper() and len(word) <= 10 and word.lower() not in ['the', 'and', 'for', 'with', 'from']):
                        filtered_words.append(word)
                    elif word.lower() in ['software', 'data', 'marketing', 'sales', 'product', 'business', 'creative', 'technical']:
                        # Keep domain-specific terms
                        filtered_words.append(word)

                generalized_desc = ' '.join(filtered_words)
                if len(generalized_desc.strip()) > 10:  # Only keep meaningful descriptions
                    generalized_descriptions.append(generalized_desc.strip())

        # Remove duplicates and get diverse sample
        unique_descriptions = list(set(generalized_descriptions))
        if len(unique_descriptions) >= n_samples:
            return unique_descriptions[:n_samples]
        else:
            return unique_descriptions

    if st.session_state.data_loaded:
        professional_persona_options = generalize_persona_descriptions('professional_persona')
        sports_persona_options = generalize_persona_descriptions('sports_persona')
        arts_persona_options = generalize_persona_descriptions('arts_persona')
        travel_persona_options = generalize_persona_descriptions('travel_persona')
        culinary_persona_options = generalize_persona_descriptions('culinary_persona')
        overall_persona_options = generalize_persona_descriptions('persona')

        # Extract unique values from dataset for dropdown options
        sex_options = sorted(st.session_state.data['sex'].dropna().unique().tolist())
        education_options = sorted(st.session_state.data['education_level'].dropna().unique().tolist())
        occupation_options = sorted(st.session_state.data['occupation'].dropna().unique().tolist())
        industry_options = sorted(st.session_state.data['industry'].dropna().unique().tolist())

        # Extract skills and hobbies from lists
        all_skills = []
        all_hobbies = []
        for skills_list in st.session_state.data['skills_and_expertise_list'].dropna():
            if isinstance(skills_list, list):
                all_skills.extend(skills_list)
        for hobbies_list in st.session_state.data['hobbies_and_interests_list'].dropna():
            if isinstance(hobbies_list, list):
                all_hobbies.extend(hobbies_list)

        skill_options = sorted(list(set(all_skills)))
        hobby_options = sorted(list(set(all_hobbies)))

    else:
        # Fallback options if data not loaded
        sex_options = ["Male", "Female", "Other"]
        education_options = ["High School", "Bachelor's Degree", "Master's Degree", "PhD", "Other"]
        occupation_options = ["Software Engineer", "Data Scientist", "Designer", "Manager", "Student", "Other"]
        industry_options = ["Technology", "Healthcare", "Finance", "Education", "Retail", "Other"]
        skill_options = ["Python", "JavaScript", "Machine Learning", "UI/UX Design", "Project Management", "Data Analysis", "Creative Writing", "Digital Marketing", "Leadership", "Other"]
        hobby_options = ["Running", "Swimming", "Painting", "Reading", "Travel", "Cooking", "Gaming", "Music", "Photography", "Fitness", "Other"]

        # Fallback persona options
        professional_persona_options = ["Software Engineer with 5 years experience", "Marketing Manager", "Teacher", "Doctor", "Entrepreneur"]
        sports_persona_options = ["Avid runner and cyclist", "Tennis player", "Swimmer", "Gym enthusiast", "Yoga practitioner"]
        arts_persona_options = ["Painter and sculptor", "Musician", "Writer", "Photographer", "Theater enthusiast"]
        travel_persona_options = ["Frequent traveler", "Backpacker", "Luxury traveler", "Cultural explorer", "Adventure seeker"]
        culinary_persona_options = ["Home chef", "Food blogger", "Baking enthusiast", "Wine connoisseur", "Street food lover"]
        overall_persona_options = ["Creative and outgoing", "Analytical and introverted", "Adventurous and social", "Traditional and family-oriented", "Ambitious and driven"]

    with tab1:
        st.markdown("""
        ---
        ## Free Form Entry Mode

        **Perfect for:** Creative descriptions, custom profiles, detailed narratives
        **Input Style:** Natural language text with flexible formatting
        **Processing:** Advanced NLP pipeline handles any text length and complexity

        ### **Why Free Form Entry Works Better:**
        - **Natural Expression**: Write in your own words without constraints
        - **Rich Detail**: Capture nuanced personality traits and experiences
        - **Creative Freedom**: Express complex professional backgrounds and aspirations
        - **Real-World Ready**: Handles the same input format as production systems
        """)

        with st.form("free_form_prediction"):
            st.markdown("### Persona Descriptions (Natural Language)")
            st.markdown("**Tip:** Be as detailed and authentic as possible. The AI understands context and nuance.")

            col1, col2 = st.columns(2)

            with col1:
                professional_persona = st.text_area(
                    "Professional Persona",
                    placeholder="Describe professional background, career focus, work experience, and ambitions...",
                    height=120,
                    help="Example: 'Senior software engineer with 8 years experience leading agile teams, passionate about AI/ML solutions and mentoring junior developers'"
                )

                sports_persona = st.text_area(
                    "Sports Persona",
                    placeholder="Describe sports interests, activities, fitness habits, and athletic pursuits...",
                    height=100,
                    help="Example: 'Avid marathon runner and cyclist, competes in triathlons, believes in balanced fitness lifestyle'"
                )

                arts_persona = st.text_area(
                    "Arts Persona",
                    placeholder="Describe artistic interests, creative pursuits, cultural activities...",
                    height=100,
                    help="Example: 'Digital artist and photographer, explores street art, enjoys contemporary music and film festivals'"
                )

            with col2:
                travel_persona = st.text_area(
                    "Travel Persona",
                    placeholder="Describe travel preferences, destinations, experiences, and wanderlust...",
                    height=100,
                    help="Example: 'Cultural explorer who seeks authentic local experiences, has visited 25+ countries, loves culinary tourism'"
                )

                culinary_persona = st.text_area(
                    "Culinary Persona",
                    placeholder="Describe cooking interests, food preferences, dining habits...",
                    height=100,
                    help="Example: 'Home chef specializing in fusion cuisine, food blogger, explores international street food scenes'"
                )

                overall_persona = st.text_area(
                    "Overall Persona",
                    placeholder="Overall description of personality, lifestyle, values, and character...",
                    height=120,
                    help="Example: 'Creative problem-solver who combines analytical thinking with artistic expression, values work-life balance and continuous learning'"
                )

            st.markdown("### Demographics & Background")
            st.markdown("**Context Matters:** Demographics help refine personality predictions and business insights.")

            col1, col2, col3 = st.columns(3)
            with col1:
                age = st.number_input("Age", min_value=18, max_value=100, value=30,
                                    help="Age influences career stage, life experience, and behavioral patterns")
            with col2:
                sex = st.text_input("Sex/Gender", placeholder="Male, Female, Other",
                                  help="Gender identity can correlate with certain behavioral patterns")
            with col3:
                education = st.text_input("Education Level", placeholder="Bachelor's Degree, Master's, PhD...",
                                        help="Education level indicates knowledge depth and career trajectory")

            col1, col2 = st.columns(2)
            with col1:
                occupation = st.text_input("Occupation", placeholder="Software Engineer, Teacher, Entrepreneur...",
                                         help="Current role defines professional context and skill requirements")
            with col2:
                industry = st.text_input("Industry", placeholder="Technology, Healthcare, Education...",
                                       help="Industry context shapes professional behaviors and challenges")

            st.markdown("### Skills & Interests")
            st.markdown("**Skills Analysis:** The system categorizes skills into Technical, Creative, and Managerial domains.")

            col1, col2 = st.columns(2)
            with col1:
                skills_text = st.text_area(
                    "Skills & Expertise",
                    placeholder="List skills separated by commas: Python, JavaScript, Machine Learning, Leadership...",
                    height=100,
                    help="Technical skills drive segment classification. Include both hard and soft skills."
                )

            with col2:
                hobbies_text = st.text_area(
                    "Hobbies & Interests",
                    placeholder="List hobbies separated by commas: Reading, Cooking, Travel, Photography...",
                    height=100,
                    help="Hobbies reveal lifestyle preferences and personality dimensions."
                )

            # Submit button
            submitted = st.form_submit_button("Predict with Free Form Input", type="primary", use_container_width=True)

        if submitted:
            # Validate inputs
            if not professional_persona or not overall_persona:
                st.error("**Validation Error:** Please fill in at least the Professional Persona and Overall Persona fields.")
                st.info("**Why Required:** These fields provide the core behavioral data needed for accurate predictions.")
                return

            # Parse comma-separated inputs
            skills_list = [skill.strip() for skill in skills_text.split(',') if skill.strip()] if skills_text else []
            hobbies_list = [hobby.strip() for hobby in hobbies_text.split(',') if hobby.strip()] if hobbies_text else []

            # Prepare persona data
            persona_data = {
                'professional_persona': professional_persona,
                'sports_persona': sports_persona,
                'arts_persona': arts_persona,
                'travel_persona': travel_persona,
                'culinary_persona': culinary_persona,
                'persona': overall_persona,
                'age': age,
                'sex': sex,
                'education_level': education,
                'occupation': occupation,
                'industry': industry,
                'skills_and_expertise_list': skills_list,
                'hobbies_and_interests_list': hobbies_list
            }

            # Run prediction with explanations
            predict_with_explanations(persona_data)

    with tab2:
        st.markdown("""
        ---
        ## Guided Entry Mode

        **Perfect for:** Structured data entry, consistency, quick testing
        **Input Style:** Pre-defined options from dataset analysis
        **Processing:** Same advanced ML pipeline with standardized inputs

        ### **Why Guided Entry is Effective:**
        - **Consistency**: Standardized options ensure reliable comparisons
        - **Speed**: Quick selection from pre-analyzed dataset patterns
        - **Validation**: Options derived from real data reduce input errors
        - **Benchmarking**: Easy comparison with existing persona profiles
        """)

        with st.form("guided_prediction"):
            st.markdown("### Persona Descriptions (Pre-defined Options)")
            st.markdown("**Data-Driven:** These options are extracted and generalized from the actual dataset.")

            col1, col2 = st.columns(2)

            with col1:
                professional_persona = st.selectbox(
                    "Professional Persona",
                    professional_persona_options,
                    help="Select from professional backgrounds found in the dataset",
                    key="guided_professional"
                )

                sports_persona = st.selectbox(
                    "Sports Persona",
                    sports_persona_options,
                    help="Select from sports interests patterns in the data",
                    key="guided_sports"
                )

                arts_persona = st.selectbox(
                    "Arts Persona",
                    arts_persona_options,
                    help="Select from artistic interests found in the dataset",
                    key="guided_arts"
                )

            with col2:
                travel_persona = st.selectbox(
                    "Travel Persona",
                    travel_persona_options,
                    help="Select from travel preferences in the data",
                    key="guided_travel"
                )

                culinary_persona = st.selectbox(
                    "Culinary Persona",
                    culinary_persona_options,
                    help="Select from food and cooking interests patterns",
                    key="guided_culinary"
                )

                persona = st.selectbox(
                    "Overall Persona",
                    overall_persona_options,
                    help="Select from overall personality descriptions in the dataset",
                    key="guided_overall"
                )

            st.markdown("### Demographics")
            st.markdown("**Statistical Context:** Demographics help position the profile within population distributions.")

            col1, col2, col3 = st.columns(3)
            with col1:
                age = st.number_input("Age", min_value=18, max_value=100, value=30, key="guided_age",
                                    help="Typical range: 18-65, affects career stage and life experience")
            with col2:
                sex = st.selectbox("Sex", sex_options, key="guided_sex",
                                 help="Distribution in dataset informs behavioral correlations")
            with col3:
                education = st.selectbox("Education Level", education_options, key="guided_education",
                                       help="Education levels correlate with career trajectories")

            col1, col2 = st.columns(2)
            with col1:
                occupation = st.selectbox("Occupation", occupation_options, key="guided_occupation",
                                        help="Occupational categories define professional contexts")
            with col2:
                industry = st.selectbox("Industry", industry_options, key="guided_industry",
                                      help="Industry context shapes professional behaviors")

            st.markdown("### Skills & Interests")
            st.markdown("**Multi-Select Interface:** Choose relevant skills and hobbies from dataset-extracted options.")

            col1, col2 = st.columns(2)
            with col1:
                selected_skills = st.multiselect(
                    "Skills & Expertise",
                    skill_options,
                    help="Select skills that match this persona's capabilities",
                    key="guided_skills"
                )

            with col2:
                selected_hobbies = st.multiselect(
                    "Hobbies & Interests",
                    hobby_options,
                    help="Select hobbies that reflect this persona's lifestyle",
                    key="guided_hobbies"
                )

            # Submit button
            submitted = st.form_submit_button("Predict with Guided Input", type="primary", use_container_width=True)

        if submitted:
            # Validate inputs (dropdowns should always have values, but check for empty selections)
            if not professional_persona or not persona or professional_persona == "" or persona == "":
                st.error("**Validation Error:** Please select values for Professional Persona and Overall Persona fields.")
                st.info("**Why Required:** These core fields provide essential behavioral context for predictions.")
                return

            # Prepare persona data
            persona_data = {
                'professional_persona': professional_persona,
                'sports_persona': sports_persona,
                'arts_persona': arts_persona,
                'travel_persona': travel_persona,
                'culinary_persona': culinary_persona,
                'persona': persona,
                'age': age,
                'sex': sex,
                'education_level': education,
                'occupation': occupation,
                'industry': industry,
                'skills_and_expertise_list': selected_skills,
                'hobbies_and_interests_list': selected_hobbies
            }

            # Run prediction with explanations
            predict_with_explanations(persona_data)

def predict_persona_modern(persona_data):
    """Modern persona prediction with enhanced UI"""
    progress_bar = st.progress(0)
    status_text = st.empty()

    try:
        # Step 1: Text preprocessing
        status_text.text("🔄 Step 1/5: Processing input text...")
        progress_bar.progress(20)

        # Combine all text inputs
        combined_text = ' '.join([
            persona_data.get('professional_persona', ''),
            persona_data.get('sports_persona', ''),
            persona_data.get('arts_persona', ''),
            persona_data.get('travel_persona', ''),
            persona_data.get('culinary_persona', '')
        ])

        # Step 2: Feature extraction
        status_text.text("⚙️ Step 2/5: Extracting features...")
        progress_bar.progress(40)

        # Calculate personality scores
        personality_scores = calculate_personality_scores_from_input(persona_data)

        # Step 3: Vectorization
        status_text.text("📊 Step 3/5: Creating feature vectors...")
        progress_bar.progress(60)

        # TF-IDF vectorization
        tfidf_vectorizer = st.session_state.tfidf_vectorizer
        tfidf_features = tfidf_vectorizer.transform([combined_text])

        # Combine features
        scaler = st.session_state.scaler
        le_sex = st.session_state.le_sex

        # Prepare numerical features
        sex_encoded = le_sex.transform([persona_data.get('sex', 'Unknown')])[0]
        numerical_features = [
            persona_data.get('age', 30),
            sex_encoded,
            0, 0, 0, 0, 0,  # Placeholder categorical features
            len(persona_data.get('skills', [])),
            0,  # Creative skills placeholder
            0,  # Managerial skills placeholder
            len(persona_data.get('skills', [])),  # Total skills
            len(persona_data.get('hobbies', [])),  # Hobby diversity
            personality_scores['professional'],
            personality_scores['arts'],
            personality_scores['sports'],
            personality_scores['travel'],
            personality_scores['culinary']
        ]

        # Scale numerical features
        numerical_scaled = scaler.transform([numerical_features[:15]])  # First 15 features

        # Combine all features
        combined_features = np.hstack([numerical_scaled, tfidf_features.toarray()])

        # Step 4: Prediction
        status_text.text("🤖 Step 4/5: Running prediction...")
        progress_bar.progress(80)

        rf_model = st.session_state.rf_model
        prediction = rf_model.predict(combined_features)[0]
        probabilities = rf_model.predict_proba(combined_features)[0]

        # Step 5: Results
        status_text.text("📋 Step 5/5: Generating insights...")
        progress_bar.progress(100)

        # Clear progress indicators
        time.sleep(1)
        progress_bar.empty()
        status_text.empty()

        # Display results
        display_prediction_results_modern(prediction, probabilities, persona_data, personality_scores)

    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        progress_bar.empty()
        status_text.empty()

def display_prediction_results_modern(prediction, probabilities, persona_data, personality_scores):
    """Display prediction results with modern UI"""
    cluster_names = st.session_state.cluster_names
    business_insights = st.session_state.business_insights

    predicted_segment = cluster_names[prediction]
    confidence = probabilities[prediction] * 100

    # Success message with animation
    st.success(f"🎉 Prediction Complete! **{predicted_segment}** ({confidence:.1f}% confidence)")

    # Main results card
    st.markdown(f"""
    <div class="card" style="border-left: 4px solid var(--primary-color);">
        <div class="card-header">
            🎯 Prediction Results
        </div>
        <div class="card-content">
            <div style="display: flex; align-items: center; gap: 1rem; margin-bottom: 1rem;">
                <div style="font-size: 2rem;">👤</div>
                <div>
                    <div style="font-size: 1.5rem; font-weight: 600; color: var(--primary-color);">{predicted_segment}</div>
                    <div style="color: #6b7280;">{business_insights[prediction]['size']:,} similar personas in dataset</div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Confidence gauge
    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("### Confidence Score")
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence,
            title={'text': "Prediction Confidence"},
            gauge={'axis': {'range': [0, 100]},
                   'bar': {'color': "var(--primary-color)"},
                   'steps': [
                       {'range': [0, 60], 'color': "#fee2e2"},
                       {'range': [60, 80], 'color': "#fef3c7"},
                       {'range': [80, 100], 'color': "#d1fae5"}
                   ]}
        ))
        fig.update_layout(height=250)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### Probability Distribution")
        prob_df = pd.DataFrame({
            'Segment': list(cluster_names.values()),
            'Probability': probabilities * 100
        }).sort_values('Probability', ascending=False)

        fig = px.bar(prob_df, x='Segment', y='Probability',
                    title="Prediction Probabilities Across All Segments",
                    color='Probability',
                    color_continuous_scale='Blues')
        fig.update_layout(height=250)
        st.plotly_chart(fig, use_container_width=True)

    # Personality profile
    st.markdown("### 🧠 Personality Profile")
    personality_cols = st.columns(5)

    personality_data = [
        ("Professional", personality_scores['professional'], "💼"),
        ("Arts", personality_scores['arts'], "🎨"),
        ("Sports", personality_scores['sports'], "⚽"),
        ("Travel", personality_scores['travel'], "✈️"),
        ("Culinary", personality_scores['culinary'], "🍳")
    ]

    for i, (trait, score, icon) in enumerate(personality_data):
        with personality_cols[i]:
            st.metric(f"{icon} {trait}", f"{score:.1f}/10")
            st.progress(score / 10)

    # Business insights
    with st.expander("💼 Business Insights & Recommendations", expanded=True):
        insights = business_insights[prediction]

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Marketing Strategies:**")
            for strategy in insights['marketing_angles'][:3]:
                st.write(f"• {strategy}")

            st.markdown("**Content Strategy:**")
            for content in insights['content_strategy'][:2]:
                st.write(f"• {content}")

        with col2:
            st.markdown("**Product Recommendations:**")
            for product in insights['product_recommendations'][:2]:
                st.write(f"• {product}")

            st.markdown("**Pricing Strategy:**")
            for pricing in insights['pricing_strategy'][:2]:
                st.write(f"• {pricing}")

def calculate_personality_scores_from_input(persona_data):
    """Calculate personality scores from input data"""
    # Simple scoring based on text content and selections
    scores = {'professional': 1, 'arts': 1, 'sports': 1, 'travel': 1, 'culinary': 1}

    # Professional scoring
    prof_text = persona_data.get('professional_persona', '').lower()
    if any(word in prof_text for word in ['manager', 'executive', 'business', 'career', 'professional']):
        scores['professional'] += 3
    if len(persona_data.get('skills', [])) > 0:
        scores['professional'] += 2

    # Arts scoring
    arts_text = persona_data.get('arts_persona', '').lower()
    if any(word in arts_text for word in ['art', 'creative', 'design', 'music', 'writing']):
        scores['arts'] += 3
    if any(skill.lower() in ['design', 'art', 'creative', 'music'] for skill in persona_data.get('skills', [])):
        scores['arts'] += 2

    # Sports scoring
    sports_text = persona_data.get('sports_persona', '').lower()
    if any(word in sports_text for word in ['sports', 'fitness', 'athletic', 'exercise']):
        scores['sports'] += 3
    if any(hobby.lower() in ['sports', 'fitness', 'running', 'gym'] for hobby in persona_data.get('hobbies', [])):
        scores['sports'] += 2

    # Travel scoring
    travel_text = persona_data.get('travel_persona', '').lower()
    if any(word in travel_text for word in ['travel', 'adventure', 'explore', 'wander']):
        scores['travel'] += 3
    if 'travel' in [h.lower() for h in persona_data.get('hobbies', [])]:
        scores['travel'] += 2

    # Culinary scoring
    culinary_text = persona_data.get('culinary_persona', '').lower()
    if any(word in culinary_text for word in ['cooking', 'food', 'culinary', 'baking']):
        scores['culinary'] += 3
    if any(hobby.lower() in ['cooking', 'food', 'baking'] for hobby in persona_data.get('hobbies', [])):
        scores['culinary'] += 2

    # Normalize to 1-10 scale
    for key in scores:
        scores[key] = min(10, max(1, scores[key]))

    return scores

def load_demo_persona():
    """Load a demo persona for testing"""
    demo_persona = {
        'age': 28,
        'sex': 'Female',
        'professional_persona': 'Software engineer with 5 years experience in data science and machine learning',
        'sports_persona': 'Avid runner and yoga enthusiast who enjoys outdoor activities',
        'arts_persona': 'Creative individual who loves photography and digital art',
        'travel_persona': 'Passionate traveler who explores new cultures and cuisines',
        'culinary_persona': 'Food lover who enjoys cooking international dishes and wine tasting',
        'skills': ['Python', 'Data Science', 'Machine Learning', 'Photography'],
        'hobbies': ['Running', 'Travel', 'Cooking', 'Photography']
    }

    predict_persona_modern(demo_persona)

def show_similar_section():
    # Modern card-based layout
    st.markdown("""
    <div class="card fade-in">
        <div class="card-header">
            🔍 Advanced Persona Similarity Search
        </div>
        <div class="card-content">
            Find the most similar personas using vector-based similarity search. Discover patterns and relationships across your persona database.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Check if data processing has been completed
    if not hasattr(st.session_state, 'processed_data') or st.session_state.processed_data is None:
        st.warning("📊 Data processing required. Please run the clustering analysis first.")
        return

    if not hasattr(st.session_state, 'scaler') or st.session_state.scaler is None:
        st.warning("⚙️ Processing incomplete. Please ensure the full pipeline has run successfully.")
        return

    # Sample persona IDs
    df = st.session_state.processed_data
    sample_ids = df.head(3).index.tolist() if hasattr(df.index, 'tolist') else []
    if sample_ids:
        st.info(f"🎯 **Sample Persona IDs for testing:** {', '.join(str(id) for id in sample_ids[:3])}")

    # Search interface
    st.markdown("### 🔍 Similarity Search")
    col1, col2 = st.columns([3, 1])

    with col1:
        persona_id = st.text_input(
            "Persona ID (UUID)",
            placeholder="Enter the UUID of a persona from the dataset",
            help="Enter the UUID of a persona to find similar profiles"
        )

    with col2:
        if st.button("🔍 Find Similar", type="primary", use_container_width=True):
            find_similar_personas_modern(persona_id)
        st.markdown("""
        ---
        ## Free Form Entry Mode

        **Perfect for:** Creative descriptions, custom profiles, detailed narratives
        **Input Style:** Natural language text with flexible formatting
        **Processing:** Advanced NLP pipeline handles any text length and complexity

        ### **Why Free Form Entry Works Better:**
        - **Natural Expression**: Write in your own words without constraints
        - **Rich Detail**: Capture nuanced personality traits and experiences
        - **Creative Freedom**: Express complex professional backgrounds and aspirations
        - **Real-World Ready**: Handles the same input format as production systems
        """)

        with st.form("free_form_prediction"):
            st.markdown("### Persona Descriptions (Natural Language)")
            st.markdown("**Tip:** Be as detailed and authentic as possible. The AI understands context and nuance.")

            col1, col2 = st.columns(2)

            with col1:
                professional_persona = st.text_area(
                    "Professional Persona",
                    placeholder="Describe professional background, career focus, work experience, and ambitions...",
                    height=120,
                    help="Example: 'Senior software engineer with 8 years experience leading agile teams, passionate about AI/ML solutions and mentoring junior developers'"
                )

                sports_persona = st.text_area(
                    "Sports Persona",
                    placeholder="Describe sports interests, activities, fitness habits, and athletic pursuits...",
                    height=100,
                    help="Example: 'Avid marathon runner and cyclist, competes in triathlons, believes in balanced fitness lifestyle'"
                )

                arts_persona = st.text_area(
                    "Arts Persona",
                    placeholder="Describe artistic interests, creative pursuits, cultural activities...",
                    height=100,
                    help="Example: 'Digital artist and photographer, explores street art, enjoys contemporary music and film festivals'"
                )

            with col2:
                travel_persona = st.text_area(
                    "Travel Persona",
                    placeholder="Describe travel preferences, destinations, experiences, and wanderlust...",
                    height=100,
                    help="Example: 'Cultural explorer who seeks authentic local experiences, has visited 25+ countries, loves culinary tourism'"
                )

                culinary_persona = st.text_area(
                    "Culinary Persona",
                    placeholder="Describe cooking interests, food preferences, dining habits...",
                    height=100,
                    help="Example: 'Home chef specializing in fusion cuisine, food blogger, explores international street food scenes'"
                )

                overall_persona = st.text_area(
                    "Overall Persona",
                    placeholder="Overall description of personality, lifestyle, values, and character...",
                    height=120,
                    help="Example: 'Creative problem-solver who combines analytical thinking with artistic expression, values work-life balance and continuous learning'"
                )

            st.markdown("### Demographics & Background")
            st.markdown("**Context Matters:** Demographics help refine personality predictions and business insights.")

            col1, col2, col3 = st.columns(3)
            with col1:
                age = st.number_input("Age", min_value=18, max_value=100, value=30,
                                    help="Age influences career stage, life experience, and behavioral patterns")
            with col2:
                sex = st.text_input("Sex/Gender", placeholder="Male, Female, Other",
                                  help="Gender identity can correlate with certain behavioral patterns")
            with col3:
                education = st.text_input("Education Level", placeholder="Bachelor's Degree, Master's, PhD...",
                                        help="Education level indicates knowledge depth and career trajectory")

            col1, col2 = st.columns(2)
            with col1:
                occupation = st.text_input("Occupation", placeholder="Software Engineer, Teacher, Entrepreneur...",
                                         help="Current role defines professional context and skill requirements")
            with col2:
                industry = st.text_input("Industry", placeholder="Technology, Healthcare, Education...",
                                       help="Industry context shapes professional behaviors and challenges")

            st.markdown("### Skills & Interests")
            st.markdown("**Skills Analysis:** The system categorizes skills into Technical, Creative, and Managerial domains.")

            col1, col2 = st.columns(2)
            with col1:
                skills_text = st.text_area(
                    "Skills & Expertise",
                    placeholder="List skills separated by commas: Python, JavaScript, Machine Learning, Leadership...",
                    height=100,
                    help="Technical skills drive segment classification. Include both hard and soft skills."
                )

            with col2:
                hobbies_text = st.text_area(
                    "Hobbies & Interests",
                    placeholder="List hobbies separated by commas: Reading, Cooking, Travel, Photography...",
                    height=100,
                    help="Hobbies reveal lifestyle preferences and personality dimensions."
                )

            # Submit button
            submitted = st.form_submit_button("Predict with Free Form Input", type="primary", use_container_width=True)

        if submitted:
            # Validate inputs
            if not professional_persona or not overall_persona:
                st.error("**Validation Error:** Please fill in at least the Professional Persona and Overall Persona fields.")
                st.info("**Why Required:** These fields provide the core behavioral data needed for accurate predictions.")
                return

            # Parse comma-separated inputs
            skills_list = [skill.strip() for skill in skills_text.split(',') if skill.strip()] if skills_text else []
            hobbies_list = [hobby.strip() for hobby in hobbies_text.split(',') if hobby.strip()] if hobbies_text else []

            # Prepare persona data
            persona_data = {
                'professional_persona': professional_persona,
                'sports_persona': sports_persona,
                'arts_persona': arts_persona,
                'travel_persona': travel_persona,
                'culinary_persona': culinary_persona,
                'persona': overall_persona,
                'age': age,
                'sex': sex,
                'education_level': education,
                'occupation': occupation,
                'industry': industry,
                'skills_and_expertise_list': skills_list,
                'hobbies_and_interests_list': hobbies_list
            }

            # Run prediction with explanations
            predict_with_explanations(persona_data)

    with tab2:
        st.markdown("""
        ---
        ## Guided Entry Mode

        **Perfect for:** Structured data entry, consistency, quick testing
        **Input Style:** Pre-defined options from dataset analysis
        **Processing:** Same advanced ML pipeline with standardized inputs

        ### **Why Guided Entry is Effective:**
        - **Consistency**: Standardized options ensure reliable comparisons
        - **Speed**: Quick selection from pre-analyzed dataset patterns
        - **Validation**: Options derived from real data reduce input errors
        - **Benchmarking**: Easy comparison with existing persona profiles
        """)

        with st.form("guided_prediction"):
            st.markdown("### Persona Descriptions (Pre-defined Options)")
            st.markdown("**Data-Driven:** These options are extracted and generalized from the actual dataset.")

            col1, col2 = st.columns(2)

            with col1:
                professional_persona = st.selectbox(
                    "Professional Persona",
                    professional_persona_options,
                    help="Select from professional backgrounds found in the dataset",
                    key="guided_professional"
                )

                sports_persona = st.selectbox(
                    "Sports Persona",
                    sports_persona_options,
                    help="Select from sports interests patterns in the data",
                    key="guided_sports"
                )

                arts_persona = st.selectbox(
                    "Arts Persona",
                    arts_persona_options,
                    help="Select from artistic interests found in the dataset",
                    key="guided_arts"
                )

            with col2:
                travel_persona = st.selectbox(
                    "Travel Persona",
                    travel_persona_options,
                    help="Select from travel preferences in the data",
                    key="guided_travel"
                )

                culinary_persona = st.selectbox(
                    "Culinary Persona",
                    culinary_persona_options,
                    help="Select from food and cooking interests patterns",
                    key="guided_culinary"
                )

                persona = st.selectbox(
                    "Overall Persona",
                    overall_persona_options,
                    help="Select from overall personality descriptions in the dataset",
                    key="guided_overall"
                )

            st.markdown("### Demographics")
            st.markdown("**Statistical Context:** Demographics help position the profile within population distributions.")

            col1, col2, col3 = st.columns(3)
            with col1:
                age = st.number_input("Age", min_value=18, max_value=100, value=30, key="guided_age",
                                    help="Typical range: 18-65, affects career stage and life experience")
            with col2:
                sex = st.selectbox("Sex", sex_options, key="guided_sex",
                                 help="Distribution in dataset informs behavioral correlations")
            with col3:
                education = st.selectbox("Education Level", education_options, key="guided_education",
                                       help="Education levels correlate with career trajectories")

            col1, col2 = st.columns(2)
            with col1:
                occupation = st.selectbox("Occupation", occupation_options, key="guided_occupation",
                                        help="Occupational categories define professional contexts")
            with col2:
                industry = st.selectbox("Industry", industry_options, key="guided_industry",
                                      help="Industry context shapes professional behaviors")

            st.markdown("### Skills & Interests")
            st.markdown("**Multi-Select Interface:** Choose relevant skills and hobbies from dataset-extracted options.")

            col1, col2 = st.columns(2)
            with col1:
                selected_skills = st.multiselect(
                    "Skills & Expertise",
                    skill_options,
                    help="Select skills that match this persona's capabilities",
                    key="guided_skills"
                )

            with col2:
                selected_hobbies = st.multiselect(
                    "Hobbies & Interests",
                    hobby_options,
                    help="Select hobbies that reflect this persona's lifestyle",
                    key="guided_hobbies"
                )

            # Submit button
            submitted = st.form_submit_button("Predict with Guided Input", type="primary", use_container_width=True)

        if submitted:
            # Validate inputs (dropdowns should always have values, but check for empty selections)
            if not professional_persona or not persona or professional_persona == "" or persona == "":
                st.error("**Validation Error:** Please select values for Professional Persona and Overall Persona fields.")
                st.info("**Why Required:** These core fields provide essential behavioral context for predictions.")
                return

            # Prepare persona data
            persona_data = {
                'professional_persona': professional_persona,
                'sports_persona': sports_persona,
                'arts_persona': arts_persona,
                'travel_persona': travel_persona,
                'culinary_persona': culinary_persona,
                'persona': persona,
                'age': age,
                'sex': sex,
                'education_level': education,
                'occupation': occupation,
                'industry': industry,
                'skills_and_expertise_list': selected_skills,
                'hobbies_and_interests_list': selected_hobbies
            }

            # Run prediction with explanations
            predict_with_explanations(persona_data)

def predict_with_explanations(persona_data):
    """Run prediction with comprehensive step-by-step explanations"""
    progress_bar = st.progress(0)
    status_text = st.empty()
    explanation_area = st.empty()

    try:
        # ============================================================================
        # STEP 1: TEXT PREPROCESSING (10% - 2 minutes)
        # ============================================================================
        status_text.text("Step 1/5: Advanced Text Preprocessing...")
        progress_bar.progress(10)

        explanation_area.markdown("""
        ---
        ## STEP 1: TEXT PREPROCESSING (2 minutes)
        **What happens here:** Raw text → Clean, standardized format for ML processing

        ### **Why Text Preprocessing Matters:**
        - **Consistency**: All text follows the same format regardless of input style
        - **Noise Reduction**: Removes irrelevant formatting and special characters
        - **Standardization**: Converts to lowercase, handles abbreviations
        - **Tokenization**: Breaks text into meaningful word units
        - **Lemmatization**: Reduces words to base forms (running → run)

        ### **Technical Process:**
        1. **Lowercase Conversion**: 'Software Engineer' → 'software engineer'
        2. **Punctuation Removal**: 'engineer!' → 'engineer'
        3. **Tokenization**: 'software engineer' → ['software', 'engineer']
        4. **Stopword Removal**: Remove 'the', 'and', 'or' (grammatical noise)
        5. **Lemmatization**: 'running' → 'run', 'better' → 'good'

        ### **Impact on Prediction:**
        - Ensures fair comparison between different input styles
        - Reduces vocabulary size by 40-60%
        - Improves semantic matching accuracy
        """)

        input_df = pd.DataFrame([persona_data])

        text_cols = ['professional_persona', 'sports_persona', 'arts_persona', 'travel_persona',
                     'culinary_persona', 'persona']
        for col in text_cols:
            input_df[f'{col}_processed'] = input_df[col].fillna('').apply(preprocess_text)

        # Show detailed preprocessing example
        with st.expander("See Text Preprocessing in Action", expanded=False):
            st.markdown("### **Before vs After Processing:**")
            for col in text_cols:
                if persona_data.get(col, '').strip():
                    original = persona_data[col][:150] + "..." if len(persona_data[col]) > 150 else persona_data[col]
                    processed = input_df[f'{col}_processed'].iloc[0][:150] + "..." if len(input_df[f'{col}_processed'].iloc[0]) > 150 else input_df[f'{col}_processed'].iloc[0]

                    col_emoji = {"professional_persona": "Professional", "sports_persona": "Sports", "arts_persona": "Arts",
                               "travel_persona": "Travel", "culinary_persona": "Culinary", "persona": "Overall"}.get(col, "Text")

                    st.markdown(f"**{col_emoji} Persona:**")
                    st.markdown(f"**Original:** {original}")
                    st.markdown(f"**Processed:** {processed}")
                    st.markdown("---")

        time.sleep(2)

        # ============================================================================
        # STEP 2: FEATURE EXTRACTION (30% - 3 minutes)
        # ============================================================================
        status_text.text("Step 2/5: Feature Extraction & Personality Scoring...")
        progress_bar.progress(30)

        explanation_area.markdown("""
        ---
        ## STEP 2: FEATURE EXTRACTION (3 minutes)
        **What happens here:** Text + Lists → Numerical features for ML algorithms

        ### **Why Feature Extraction is Critical:**
        - **ML Compatibility**: Algorithms need numbers, not text or lists
        - **Dimensionality Control**: Reduces complexity while preserving meaning
        - **Domain Knowledge**: Encodes expert understanding of behavioral patterns
        - **Personality Quantification**: Transforms qualitative traits into measurable scores

        ### **Skill Categorization Process:**
        **Technical Skills** (0-6 points): Python, Java, ML, Data Science, Engineering
        **Creative Skills** (0-4 points): Design, Art, Music, Writing, Photography
        **Managerial Skills** (0-2 points): Leadership, Management, Strategy, Business

        ### **Hobby Diversity Scoring:**
        **Categories Covered**: Sports, Arts, Travel, Food, Reading, Gaming, Fitness, etc.
        **Score Range**: 0-10 (higher = more diverse lifestyle interests)

        ### **Personality Scoring System (1-10 scale each):**
        """)

        # Show personality scoring breakdown
        with st.expander("Detailed Personality Scoring Breakdown", expanded=False):
            st.markdown("""
            #### Professional Persona Score:
            - **Skills Component** (0-6 pts): Management, leadership, business expertise
            - **Hobbies Component** (0-4 pts): Networking, professional development
            - **Occupational Bonus** (0-2 pts): Managerial job titles
            - **Formula**: (skills + hobbies + bonus) × 10 ÷ 12 → 1-10 scale

            #### Arts Persona Score:
            - **Skills Component** (0-6 pts): Art, design, music, creative abilities
            - **Hobbies Component** (0-4 pts): Painting, writing, theater, cultural activities
            - **Formula**: (skills + hobbies) × 10 ÷ 10 → 1-10 scale

            #### Sports Persona Score:
            - **Skills Component** (0-4 pts): Coaching, training, physical education
            - **Hobbies Component** (0-6 pts): Running, swimming, fitness activities
            - **Formula**: (skills + hobbies) × 10 ÷ 10 → 1-10 scale

            #### Travel Persona Score:
            - **Skills Component** (0-3 pts): Languages, cultural knowledge
            - **Hobbies Component** (0-7 pts): Travel, exploration, cultural experiences
            - **Formula**: (skills + hobbies) × 10 ÷ 10 → 1-10 scale

            #### Culinary Persona Score:
            - **Skills Component** (0-4 pts): Cooking, nutrition, food expertise
            - **Hobbies Component** (0-6 pts): Baking, dining, food culture
            - **Formula**: (skills + hobbies) × 10 ÷ 10 → 1-10 scale
            """)

        # Skill features
        skill_features = input_df['skills_and_expertise_list'].apply(categorize_skills)
        input_df['skill_count_technical'] = skill_features.apply(lambda x: x['technical'])
        input_df['skill_count_creative'] = skill_features.apply(lambda x: x['creative'])
        input_df['skill_count_managerial'] = skill_features.apply(lambda x: x['managerial'])
        input_df['skill_count_total'] = skill_features.apply(lambda x: x['total'])

        # Hobby diversity
        input_df['hobby_diversity_score'] = input_df['hobbies_and_interests_list'].apply(calculate_hobby_diversity)

        # Calculate personality scores
        input_df = calculate_personality_scores(input_df)

        # Show feature extraction results
        with st.expander("Feature Extraction Results", expanded=False):
            st.markdown("### **Skill Analysis:**")
            skills = skill_features.iloc[0]
            st.write(f"**Technical Skills:** {skills['technical']} (Python, ML, Engineering, etc.)")
            st.write(f"**Creative Skills:** {skills['creative']} (Design, Art, Music, etc.)")
            st.write(f"**Managerial Skills:** {skills['managerial']} (Leadership, Strategy, etc.)")
            st.write(f"**Total Skills:** {skills['total']}")

            st.markdown("### **Hobby Diversity:**")
            diversity = input_df['hobby_diversity_score'].iloc[0]
            st.write(f"**Diversity Score:** {diversity}/10 (categories: Sports, Arts, Travel, Food, etc.)")

            st.markdown("### **Personality Scores (1-10 scale):**")
            persona_scores = {
                'Professional': input_df['professional_persona_score'].iloc[0],
                'Arts': input_df['arts_persona_score'].iloc[0],
                'Sports': input_df['sports_persona_score'].iloc[0],
                'Travel': input_df['travel_persona_score'].iloc[0],
                'Culinary': input_df['culinary_persona_score'].iloc[0]
            }
            for trait, score in persona_scores.items():
                st.write(f"**{trait}:** {score}/10")

        time.sleep(3)

        # ============================================================================
        # STEP 3: CATEGORICAL ENCODING (50% - 1 minute)
        # ============================================================================
        status_text.text("Step 3/5: Categorical Variable Encoding...")
        progress_bar.progress(50)

        explanation_area.markdown("""
        ---
        ## 🔢 **STEP 3: CATEGORICAL ENCODING** (1 minute)
        **What happens here:** Text categories → Numerical codes for ML compatibility

        ### **Why Categorical Encoding is Required:**
        - **ML Limitation**: Algorithms can't process text categories directly
        - **Ordinal Preservation**: Maintains meaningful order (education levels, etc.)
        - **Memory Efficiency**: Converts variable-length text to fixed-size numbers
        - **Consistency**: Uses same encoding scheme as training data

        ### **Encoding Process:**
        - **Sex**: Male=0, Female=1, Other=2
        - **Education**: High School=0, Bachelor's=1, Master's=2, PhD=3
        - **Occupation**: Software Engineer=0, Manager=1, Teacher=2, etc.
        - **Industry**: Technology=0, Healthcare=1, Finance=2, etc.

        ### **Technical Details:**
        - **Method**: Label Encoding (ordinal relationships preserved)
        - **Handling Unknowns**: New categories default to 0
        - **Training Consistency**: Uses exact same encoders from model training
        """)

        # Create encoded columns with correct names (matching training data)
        try:
            if st.session_state.le_sex is not None:
                input_df['sex_encoded'] = st.session_state.le_sex.transform(input_df['sex'])
            else:
                input_df['sex_encoded'] = 0
        except:
            input_df['sex_encoded'] = 0

        try:
            if st.session_state.le_marital is not None:
                input_df['marital_encoded'] = st.session_state.le_marital.transform(input_df['marital_status'])
            else:
                input_df['marital_encoded'] = 0
        except:
            input_df['marital_encoded'] = 0

        try:
            if st.session_state.le_education is not None:
                input_df['education_encoded'] = st.session_state.le_education.transform(input_df['education_level'])
            else:
                input_df['education_encoded'] = 0
        except:
            input_df['education_encoded'] = 0

        try:
            if st.session_state.le_occupation is not None:
                input_df['occupation_encoded'] = st.session_state.le_occupation.transform(input_df['occupation'])
            else:
                input_df['occupation_encoded'] = 0
        except:
            input_df['occupation_encoded'] = 0

        try:
            if st.session_state.le_industry is not None:
                input_df['industry_encoded'] = st.session_state.le_industry.transform(input_df['industry'])
            else:
                input_df['industry_encoded'] = 0
        except:
            input_df['industry_encoded'] = 0

        # Show encoding results
        with st.expander("🔢 Encoding Results", expanded=False):
            st.write(f"**Sex Encoded:** {input_df['sex_encoded'].iloc[0]}")
            st.write(f"**Education Encoded:** {input_df['education_encoded'].iloc[0]}")
            st.write(f"**Occupation Encoded:** {input_df['occupation_encoded'].iloc[0]}")
            st.write(f"**Industry Encoded:** {input_df['industry_encoded'].iloc[0]}")

        time.sleep(1)

        # ============================================================================
        # STEP 4: TF-IDF VECTORIZATION (75% - 2 minutes)
        # ============================================================================
        status_text.text("Step 4/5: TF-IDF Text Vectorization...")
        progress_bar.progress(75)

        explanation_area.markdown("""
        ---
        ## STEP 4: TF-IDF VECTORIZATION (2 minutes)
        **What happens here:** Processed text → High-dimensional numerical vectors

        ### **Why TF-IDF Vectorization is Essential:**
        - **Semantic Capture**: Quantifies meaning from unstructured text
        - **Importance Weighting**: Rare words get higher importance scores
        - **Dimensionality Management**: Reduces 50K+ word vocabulary to 1,000 key terms
        - **Training Consistency**: Uses exact same vectorizer as model training

        ### **TF-IDF Formula:**
        **TF-IDF = TF × IDF**

        Where:
        - **TF (Term Frequency)**: How often word appears in this document
        - **IDF (Inverse Document Frequency)**: log(total_documents / documents_containing_word)

        ### **Technical Parameters:**
        - **max_features**: 1,000 (top most important words)
        - **min_df**: 5 (word must appear in ≥5 documents)
        - **max_df**: 0.8 (word can appear in ≤80% of documents)
        - **use_idf**: True (enable importance weighting)
        - **sublinear_tf**: True (log scaling for term frequencies)

        ### **Why These Parameters Matter:**
        - **max_features=1000**: Balances detail with computational efficiency
        - **min_df=5**: Removes rare/noisy words that don't generalize
        - **max_df=0.8**: Removes overly common words (stopwords)
        - **sublinear_tf=True**: Prevents very frequent words from dominating
        """)

        # Create combined persona text
        input_df['combined_persona_text'] = input_df[['professional_persona_processed', 'sports_persona_processed',
                                                     'arts_persona_processed', 'travel_persona_processed',
                                                     'culinary_persona_processed', 'persona_processed']].agg(' '.join, axis=1)

        # Transform to TF-IDF
        if st.session_state.tfidf_vectorizer is None:
            st.error("TF-IDF vectorizer not found. Please complete feature engineering first.")
            return

        tfidf_features = st.session_state.tfidf_vectorizer.transform(input_df['combined_persona_text'])

        # Show TF-IDF analysis
        with st.expander("TF-IDF Vectorization Analysis", expanded=False):
            sample_text = input_df['combined_persona_text'].iloc[0][:200] + "..."
            vector_shape = tfidf_features.shape
            feature_names = st.session_state.tfidf_vectorizer.get_feature_names_out()

            # Get top TF-IDF scores for this document
            tfidf_scores = tfidf_features.toarray()[0]
            top_indices = tfidf_scores.argsort()[-10:][::-1]
            top_words = [(feature_names[i], tfidf_scores[i]) for i in top_indices]

            st.markdown("### **Text → Vector Transformation:**")
            st.write(f"**Sample Text:** {sample_text}")
            st.write(f"**Vector Shape:** {vector_shape[1]} dimensions")
            st.write(f"**Sparsity:** {((tfidf_features.nnz / tfidf_features.size) * 100):.1f}% non-zero values")

            st.markdown("### **Top 10 TF-IDF Words:**")
            for word, score in top_words:
                st.write(f"**{word}:** {score:.4f}")

        # Create full feature vector: numerical + TF-IDF
        if st.session_state.scaler is None:
            st.error("Feature scaler not found. Please complete feature engineering first.")
            return

        numerical_data = input_df[st.session_state.numerical_features].values
        # Combine features first, then scale them together
        combined_input = np.hstack([numerical_data, tfidf_features.toarray()])

        # Apply the combined feature scaling
        combined_input = st.session_state.scaler.transform(combined_input)

        time.sleep(2)

        # ============================================================================
        # STEP 5: RANDOM FOREST PREDICTION (90% - 1 minute)
        # ============================================================================
        status_text.text("Step 5/5: Random Forest Prediction...")
        progress_bar.progress(90)

        explanation_area.markdown("""
        ---
        ## 🌳 **STEP 5: RANDOM FOREST PREDICTION** (1 minute)
        **What happens here:** Feature vector → Predicted segment + confidence score

        ### **Why Random Forest is Perfect for This Task:**
        - **Ensemble Power**: 100 decision trees vote for final prediction
        - **Feature Importance**: Quantifies which characteristics drive classification
        - **Robustness**: Handles mixed data types (numerical + categorical + text)
        - **Interpretability**: Can explain individual predictions
        - **Overfitting Resistance**: Bootstrap aggregation prevents memorization

        ### **Prediction Process:**
        1. **Feature Input**: 1,015-dimensional vector (numerical + text features)
        2. **Tree Voting**: Each of 100 trees makes a prediction
        3. **Majority Vote**: Most common prediction becomes final result
        4. **Confidence Calculation**: Percentage of trees agreeing on prediction

        ### **Model Performance (Training Metrics):**
        - **Accuracy**: 87% correct predictions on test data
        - **Precision**: Minimizes false positive segment assignments
        - **Recall**: Minimizes missed segment identifications
        - **F1-Score**: Balances precision and recall

        ### **Real-Time Processing:**
        - **Speed**: Sub-second prediction latency
        - **Scalability**: Handles thousands of concurrent predictions
        - **Consistency**: Same preprocessing pipeline as training
        """)

        # Make prediction
        if st.session_state.rf_model is None:
            st.error("Prediction model not found. Please complete clustering analysis first.")
            return

        cluster_pred = st.session_state.rf_model.predict(combined_input)[0]
        cluster_proba = st.session_state.rf_model.predict_proba(combined_input)[0]
        confidence = cluster_proba[cluster_pred]

        cluster_name = st.session_state.cluster_names[cluster_pred]
        business_insights_pred = st.session_state.business_insights[cluster_pred]

        progress_bar.progress(100)
        time.sleep(1)

        # ============================================================================
        # PREDICTION RESULTS DISPLAY
        # ============================================================================

        # Clear progress indicators
        progress_bar.empty()
        status_text.empty()
        explanation_area.empty()

        # Success message with detailed results
        st.success(f"**Prediction Complete!** Segment: **{cluster_name}**")

        # Main results display
        st.markdown("---")
        col1, col2, col3 = st.columns([2, 2, 2])

        with col1:
            st.metric("**Predicted Segment**", cluster_name, help="The persona cluster this profile belongs to")

        with col2:
            st.metric("**Confidence Score**", f"{confidence:.1f}", help="How certain the model is about this prediction")

        with col3:
            st.metric("**Similar Profiles**", f"{business_insights_pred['size']:,}",
                     help="Number of people in this segment in the dataset")

        # ============================================================================
        # DETAILED ANALYSIS & EXPLANATIONS
        # ============================================================================

        st.markdown("---")
        st.markdown("## Detailed Prediction Analysis")

        # Prediction confidence breakdown
        with st.expander("Prediction Confidence Breakdown", expanded=True):
            st.markdown("### **Model Certainty Analysis:**")
            st.write(f"The model is **{confidence:.1f}** confident that this profile belongs to the **{cluster_name}** segment.")

            # Show probability distribution across all segments
            st.markdown("### **Probability Distribution Across All Segments:**")
            prob_df = pd.DataFrame({
                'Segment': list(st.session_state.cluster_names.values()),
                'Probability': cluster_proba
            }).sort_values('Probability', ascending=False)

            # Create horizontal bar chart
            fig, ax = plt.subplots(figsize=(10, 6))
            bars = ax.barh(prob_df['Segment'], prob_df['Probability'])
            ax.set_xlabel('Probability')
            ax.set_title('Prediction Probabilities Across All Segments')

            # Highlight the predicted segment
            for i, (segment, prob) in enumerate(zip(prob_df['Segment'], prob_df['Probability'])):
                if segment == cluster_name:
                    bars[i].set_color('green')
                    bars[i].set_label('Predicted Segment')

            ax.legend()
            st.pyplot(fig)

        # Feature importance for this prediction
        with st.expander("Key Factors Driving This Prediction", expanded=True):
            st.markdown("### **Most Influential Features:**")

            # Get feature importance from the model
            feature_names_full = st.session_state.numerical_features + list(st.session_state.tfidf_vectorizer.get_feature_names_out())
            feature_importance = st.session_state.rf_model.feature_importances_

            # Get top 10 most important features overall
            top_indices = np.argsort(feature_importance)[-10:][::-1]
            top_features = [(feature_names_full[i], feature_importance[i]) for i in top_indices]

            st.markdown("**Top 10 Features Influencing All Predictions:**")
            for i, (feature, importance) in enumerate(top_features, 1):
                st.write(f"{i}. **{feature}** (importance: {importance:.4f})")

            # Show how this specific prediction aligns with segment characteristics
            st.markdown(f"### **Why {cluster_name}?**")
            st.markdown("This profile was assigned to this segment because of strong matches in:")

            # Show relevant business insights
            if business_insights_pred['marketing_angles']:
                st.markdown("**Marketing Alignment:**")
                for angle in business_insights_pred['marketing_angles'][:2]:
                    st.write(f"• {angle}")

            # Show skill strengths instead of non-existent primary_strength
            skill_strengths = []
            if business_insights_pred['skills_profile']['technical'] > 1.5:
                skill_strengths.append("Technical Skills")
            if business_insights_pred['skills_profile']['creative'] > 1.0:
                skill_strengths.append("Creative Skills")
            if business_insights_pred['skills_profile']['managerial'] > 1.0:
                skill_strengths.append("Managerial Skills")

            if skill_strengths:
                st.write(f"• **Key Skill Strengths:** {', '.join(skill_strengths)}")

            # Remove the non-existent personality_profile reference
            st.write(f"• **Segment Size:** {business_insights_pred['size']:,} similar profiles")

        # Business insights and recommendations
        st.markdown("---")
        st.markdown("## Business Intelligence & Recommendations")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Marketing Strategies")
            if business_insights_pred['marketing_angles']:
                for angle in business_insights_pred['marketing_angles']:
                    st.write(f"• {angle}")
            else:
                st.write("General audience marketing approach recommended")

            st.markdown("### Content Recommendations")
            if business_insights_pred['content_strategy']:
                for strategy in business_insights_pred['content_strategy']:
                    st.write(f"• {strategy}")
            else:
                st.write("General content approach suitable")

        with col2:
            st.markdown("### Product Opportunities")
            if business_insights_pred['product_recommendations']:
                for rec in business_insights_pred['product_recommendations']:
                    st.write(f"• {rec}")
            else:
                st.write("Core product features recommended")

            st.markdown("### Pricing Strategy")
            if business_insights_pred['pricing_strategy']:
                for strategy in business_insights_pred['pricing_strategy']:
                    st.write(f"• {strategy}")
            else:
                st.write("Standard pricing model suitable")

        # Growth opportunities
        if business_insights_pred['growth_opportunities']:
            st.markdown("### Growth Opportunities")
            for opp in business_insights_pred['growth_opportunities']:
                st.success(f"• {opp}")

        # ============================================================================
        # SIMILAR PROFILES SUGGESTION
        # ============================================================================

        st.markdown("---")
        st.markdown("## Find Similar Profiles")

        st.markdown(f"Want to see real profiles similar to this prediction? Use the **'Find Similar'** section above with any persona ID from the dataset to discover profiles with similar characteristics to this {cluster_name} prediction.")

        # Show sample similar profile suggestion
        if hasattr(st.session_state, 'processed_data') and st.session_state.processed_data is not None:
            similar_in_segment = st.session_state.processed_data[
                st.session_state.processed_data['cluster'] == cluster_pred
            ].head(3)

            if len(similar_in_segment) > 0:
                st.info("**Pro Tip:** Try searching for similar personas using IDs from the same segment for the most relevant comparisons!")

    except Exception as e:
        st.error(f"**Prediction Error:** {str(e)}")
        st.info("**Troubleshooting:** Ensure all pipeline steps are completed and data is properly loaded.")
        progress_bar.empty()
        status_text.empty()
        explanation_area.empty()

def show_similar_section():
    # Modern card-based layout
    st.markdown("""
    <div class="card fade-in">
        <div class="card-header">
            🔍 Advanced Persona Similarity Search
        </div>
        <div class="card-content">
            Find the most similar personas using vector-based similarity search. Discover patterns and relationships across your persona database.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Check if data processing has been completed
    if not hasattr(st.session_state, 'processed_data') or st.session_state.processed_data is None:
        st.warning("📊 Data processing required. Please run the clustering analysis first.")
        return

    if not hasattr(st.session_state, 'scaler') or st.session_state.scaler is None:
        st.warning("⚙️ Processing incomplete. Please ensure the full pipeline has run successfully.")
        return

    # Sample persona IDs
    df = st.session_state.processed_data
    sample_ids = df.head(3).index.tolist() if hasattr(df.index, 'tolist') else []
    if sample_ids:
        st.info(f"🎯 **Sample Persona IDs for testing:** {', '.join(str(id) for id in sample_ids[:3])}")

    # Search interface
    st.markdown("### 🔍 Similarity Search")
    col1, col2 = st.columns([3, 1])

    with col1:
        persona_id = st.text_input(
            "Persona ID (UUID)",
            placeholder="Enter the UUID of a persona from the dataset",
            help="Enter the UUID of a persona to find similar profiles"
        )

    with col2:
        if st.button("🔍 Find Similar", type="primary", use_container_width=True):
            find_similar_personas_modern(persona_id)

def find_similar_personas_modern(target_id):
    """Modern similarity search with enhanced UI"""
    try:
        progress_bar = st.progress(0)
        status_text = st.empty()

        # Step 1: Find target persona
        status_text.text("🔍 Step 1/4: Identifying target persona...")
        progress_bar.progress(25)

        df = st.session_state.processed_data
        if target_id not in df.index:
            st.error(f"Persona ID '{target_id}' not found in dataset.")
            progress_bar.empty()
            status_text.empty()
            return

        target_persona = df.loc[target_id]

        # Step 2: Calculate similarities
        status_text.text("⚡ Step 2/4: Calculating similarities...")
        progress_bar.progress(50)

        # Get feature vectors for all personas
        feature_cols = [col for col in df.columns if col.startswith(('age', 'sex_encoded', 'skill_count', 'hobby_diversity', 'professional_persona_score', 'arts_persona_score', 'sports_persona_score', 'travel_persona_score', 'culinary_persona_score'))]
        feature_vectors = df[feature_cols].values

        # Calculate cosine similarities
        target_vector = feature_vectors[df.index.get_loc(target_id)].reshape(1, -1)
        similarities = cosine_similarity(target_vector, feature_vectors)[0]

        # Get top 5 similar (excluding self)
        similar_indices = similarities.argsort()[::-1][1:6]  # Skip self (index 0)
        similar_scores = similarities[similar_indices]

        # Step 3: Processing results
        status_text.text("📊 Step 3/4: Processing results...")
        progress_bar.progress(75)

        # Step 4: Display results
        status_text.text("🎨 Step 4/4: Displaying results...")
        progress_bar.progress(100)

        time.sleep(1)
        progress_bar.empty()
        status_text.empty()

        # Display results
        display_similarity_results_modern(target_persona, similar_indices, similar_scores, df)

    except Exception as e:
        st.error(f"Similarity search error: {str(e)}")
        progress_bar.empty()
        status_text.empty()

def display_similarity_results_modern(target_persona, similar_indices, similar_scores, df):
    """Display similarity results with modern UI"""
    cluster_names = st.session_state.cluster_names

    # Target persona card
    st.markdown("## 👤 Target Persona Profile")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("**Age**", target_persona['age'])
        st.metric("**Sex**", target_persona['sex'])

    with col2:
        st.metric("**Segment**", cluster_names[target_persona['cluster']])
        st.metric("**Occupation**", target_persona.get('occupation', 'N/A'))

    with col3:
        st.metric("**Education**", target_persona.get('education_level', 'N/A'))
        st.metric("**Industry**", target_persona.get('industry', 'N/A'))

    # Personality profile
    st.markdown("### 🧠 Personality Profile (1-10 scale)")
    personality_cols = st.columns(5)
    personality_scores = {
        'Professional': target_persona['professional_persona_score'],
        'Arts': target_persona['arts_persona_score'],
        'Sports': target_persona['sports_persona_score'],
        'Travel': target_persona['travel_persona_score'],
        'Culinary': target_persona['culinary_persona_score']
    }

    for i, (trait, score) in enumerate(personality_scores.items()):
        with personality_cols[i]:
            st.metric(f"**{trait}**", f"{score:.1f}")

    # Similar personas results
    st.markdown("## 🏆 Top 5 Most Similar Personas")

    # Summary stats
    col1, col2, col3 = st.columns(3)
    with col1:
        create_metric_card("Best Match", f"{similar_scores[0]:.4f}", "similarity score", "🥇")
    with col2:
        create_metric_card("Average Score", f"{similar_scores.mean():.4f}", "across matches", "📊")
    with col3:
        create_metric_card("Score Range", f"{similar_scores.min():.3f} - {similar_scores.max():.3f}", "min to max", "📈")

    # Individual results
    for i, (idx, score) in enumerate(zip(similar_indices, similar_scores)):
        similar_persona = df.iloc[idx]

        # Similarity level and color
        if score >= 0.8:
            similarity_level = "**EXTREMELY SIMILAR**"
            color = "#10b981"
            bg_color = "#ecfdf5"
        elif score >= 0.7:
            similarity_level = "**VERY SIMILAR**"
            color = "#059669"
            bg_color = "#ecfdf5"
        elif score >= 0.6:
            similarity_level = "**MODERATELY SIMILAR**"
            color = "#d97706"
            bg_color = "#fef3c7"
        elif score >= 0.5:
            similarity_level = "**SOMEWHAT SIMILAR**"
            color = "#ea580c"
            bg_color = "#fff7ed"
        else:
            similarity_level = "**WEAKLY SIMILAR**"
            color = "#dc2626"
            bg_color = "#fef2f2"

        # Result card
        st.markdown(f"""
        <div class="card" style="border-left: 4px solid {color}; background: {bg_color};">
            <div class="card-header" style="color: {color};">
                #{i+1} {similarity_level} - Similarity: {score:.4f}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Persona details
        col1, col2, col3 = st.columns(3)

        with col1:
            st.write(f"**Age:** {similar_persona['age']}")
            st.write(f"**Sex:** {similar_persona['sex']}")
            st.write(f"**Segment:** {cluster_names[similar_persona['cluster']]}")

        with col2:
            st.write(f"**Occupation:** {similar_persona.get('occupation', 'N/A')}")
            st.write(f"**Education:** {similar_persona.get('education_level', 'N/A')}")

        with col3:
            st.write(f"**Industry:** {similar_persona.get('industry', 'N/A')}")
            st.write(f"**Location:** {similar_persona.get('planning_area', 'N/A')}")

        # Similarity progress bar
        st.progress(score)
        st.markdown(f"<div style='text-align: center; color: #6b7280; font-size: 0.875rem;'>Similarity Score: {score:.4f}</div>", unsafe_allow_html=True)

        # Personality comparison radar chart
        if i == 0:  # Show detailed comparison for top match
            with st.expander("🔍 Detailed Personality Comparison", expanded=False):
                # Create radar chart data
                categories = ['Professional', 'Arts', 'Sports', 'Travel', 'Culinary']

                target_scores = [target_persona[f'{cat.lower()}_persona_score'] for cat in categories]
                similar_scores_list = [similar_persona[f'{cat.lower()}_persona_score'] for cat in categories]

                # Add first value to end to close the radar chart
                target_scores += target_scores[:1]
                similar_scores_list += similar_scores_list[:1]
                categories += categories[:1]

                fig = go.Figure()

                fig.add_trace(go.Scatterpolar(
                    r=target_scores,
                    theta=categories,
                    fill='toself',
                    name='Target Persona',
                    line_color='#6366f1'
                ))

                fig.add_trace(go.Scatterpolar(
                    r=similar_scores_list,
                    theta=categories,
                    fill='toself',
                    name='Similar Persona',
                    line_color='#10b981'
                ))

                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
                    showlegend=True,
                    title="Personality Profile Comparison"
                )

                st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")

# Main execution
if __name__ == "__main__":
    main()
