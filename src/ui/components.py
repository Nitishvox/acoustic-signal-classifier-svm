"""
Reusable UI Components, CSS Injection, Metric Cards, and Status Banners.
"""
import streamlit as st
from config.settings import (
    COLOR_PRIMARY_DARK, COLOR_CARD_BG, COLOR_MINE_RED,
    COLOR_ROCK_GREEN, COLOR_ACCENT_CYAN, COLOR_ACCENT_AMBER
)


def inject_custom_css():
    """Injects high-contrast dark theme CSS styles with micro-interactions and mobile responsiveness."""
    st.markdown(f"""
    <style>
        /* Base Dark Theme */
        .stApp {{
            background-color: {COLOR_PRIMARY_DARK};
            color: #E0E6ED;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }}

        /* Sticky Persistent Status Bar */
        .persistent-status-bar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: linear-gradient(90deg, #131722 0%, #1A202C 100%);
            border: 1px solid #2D3748;
            border-radius: 10px;
            padding: 10px 18px;
            margin-bottom: 20px;
            font-size: 0.88rem;
            color: #CBD5E0;
            box-shadow: 0 2px 8px rgba(0,0,0,0.25);
            flex-wrap: wrap;
            gap: 10px;
        }}
        .status-badge {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 10px;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.82rem;
        }}
        .status-badge-blue {{
            background-color: rgba(0, 229, 255, 0.12);
            color: #00E5FF;
            border: 1px solid rgba(0, 229, 255, 0.3);
        }}
        .status-badge-green {{
            background-color: rgba(0, 230, 118, 0.12);
            color: #00E676;
            border: 1px solid rgba(0, 230, 118, 0.3);
        }}
        .status-badge-purple {{
            background-color: rgba(179, 136, 255, 0.12);
            color: #B388FF;
            border: 1px solid rgba(179, 136, 255, 0.3);
        }}

        /* Enhanced Top Metric Cards */
        .metric-card {{
            background: linear-gradient(135deg, {COLOR_CARD_BG} 0%, #161922 100%);
            padding: 18px;
            border-radius: 12px;
            border: 1px solid #2E3646;
            box-shadow: 0 4px 14px rgba(0,0,0,0.35);
            text-align: left;
            position: relative;
            overflow: hidden;
            transition: transform 0.2s ease, border-color 0.2s ease;
        }}
        .metric-card:hover {{
            transform: translateY(-2px);
            border-color: #00E5FF;
        }}
        .metric-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 6px;
        }}
        .metric-icon {{
            font-size: 1.3rem;
            opacity: 0.85;
        }}
        .metric-label {{
            font-size: 0.82rem;
            color: #8C9BAE;
            text-transform: uppercase;
            letter-spacing: 0.8px;
            font-weight: 600;
        }}
        .metric-value {{
            font-size: 1.9rem;
            font-weight: 800;
            color: #FFFFFF;
            margin: 2px 0 6px 0;
            line-height: 1.1;
        }}
        .metric-delta {{
            font-size: 0.8rem;
            font-weight: 600;
            display: inline-flex;
            align-items: center;
            gap: 4px;
            padding: 2px 6px;
            border-radius: 4px;
        }}
        .delta-positive {{
            background-color: rgba(0, 230, 118, 0.15);
            color: #00E676;
        }}
        .delta-neutral {{
            background-color: rgba(0, 229, 255, 0.15);
            color: #00E5FF;
        }}

        /* Outcome Badges */
        .badge-mine {{
            background: linear-gradient(135deg, rgba(255, 23, 68, 0.2) 0%, rgba(255, 23, 68, 0.08) 100%);
            color: {COLOR_MINE_RED};
            padding: 10px 18px;
            border-radius: 10px;
            border: 1px solid {COLOR_MINE_RED};
            font-weight: 800;
            font-size: 1.1rem;
            letter-spacing: 0.5px;
            display: inline-block;
            box-shadow: 0 0 12px rgba(255, 23, 68, 0.2);
        }}
        .badge-rock {{
            background: linear-gradient(135deg, rgba(0, 230, 118, 0.2) 0%, rgba(0, 230, 118, 0.08) 100%);
            color: {COLOR_ROCK_GREEN};
            padding: 10px 18px;
            border-radius: 10px;
            border: 1px solid {COLOR_ROCK_GREEN};
            font-weight: 800;
            font-size: 1.1rem;
            letter-spacing: 0.5px;
            display: inline-block;
            box-shadow: 0 0 12px rgba(0, 230, 118, 0.2);
        }}

        /* Diagnostic Grid Cards */
        .diagnostic-card {{
            background-color: #161A23;
            border: 1px solid #283040;
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 12px;
            transition: all 0.2s ease;
        }}
        .diagnostic-card:hover {{
            background-color: #1A202C;
            border-color: #3B475D;
        }}
        .diagnostic-title {{
            font-weight: 700;
            font-size: 0.95rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 4px;
        }}
        .diagnostic-desc {{
            font-size: 0.84rem;
            color: #A0AEC0;
            line-height: 1.4;
        }}

        /* Empty State Box */
        .empty-state-box {{
            background: rgba(22, 26, 35, 0.6);
            border: 2px dashed #2E3748;
            border-radius: 12px;
            padding: 36px 20px;
            text-align: center;
            margin: 15px 0;
        }}
        .empty-state-icon {{
            font-size: 2.8rem;
            margin-bottom: 12px;
            opacity: 0.7;
        }}
        .empty-state-title {{
            font-size: 1.15rem;
            font-weight: 700;
            color: #E2E8F0;
            margin-bottom: 6px;
        }}
        .empty-state-subtitle {{
            font-size: 0.88rem;
            color: #8C9BAE;
            max-width: 450px;
            margin: 0 auto;
        }}

        /* Diff Change Card */
        .diff-card {{
            background-color: #171C26;
            border-left: 4px solid #00E5FF;
            border-radius: 8px;
            padding: 12px 16px;
            margin: 12px 0;
        }}

        /* Mobile Viewport Optimization */
        @media (max-width: 768px) {{
            .persistent-status-bar {{
                flex-direction: column;
                align-items: flex-start;
            }}
            .metric-card {{
                padding: 14px;
            }}
            .metric-value {{
                font-size: 1.5rem;
            }}
        }}
    </style>
    """, unsafe_allow_html=True)


def render_persistent_status_bar(model_version: str, dataset_source: str, engine_mode: str, buffer_size: int = 0):
    """Renders persistent status bar showing model state, source, and engine mode."""
    st.markdown(f"""
    <div class="persistent-status-bar">
        <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap;">
            <span class="status-badge status-badge-blue">⚓ Model: <b>{model_version}</b></span>
            <span class="status-badge status-badge-green">📦 Source: <b>{dataset_source}</b></span>
            <span class="status-badge status-badge-purple">⚙️ Engine: <b>{engine_mode}</b></span>
        </div>
        <div style="display: flex; align-items: center; gap: 12px;">
            <span style="color: #718096; font-size: 0.8rem;">Field Buffer: <b>{buffer_size} samples</b></span>
            <span style="color: #48BB78; font-size: 0.8rem;">● System Online</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_metric_card(label: str, value: str, delta: str = "", icon: str = "📊", delta_type: str = "positive"):
    """Renders a production-grade styled metric KPI card with icon and delta indicators."""
    delta_class = "delta-positive" if delta_type == "positive" else "delta-neutral"
    delta_html = f'<div class="metric-delta {delta_class}">{delta}</div>' if delta else ""
    st.markdown(
        f'<div class="metric-card">'
        f'  <div class="metric-header">'
        f'    <span class="metric-label">{label}</span>'
        f'    <span class="metric-icon">{icon}</span>'
        f'  </div>'
        f'  <div class="metric-value">{value}</div>'
        f'  {delta_html}'
        f'</div>',
        unsafe_allow_html=True
    )


def render_risk_alert(mine_probability: float):
    """Renders risk assessment level banner based on mine probability."""
    if mine_probability >= 0.80:
        st.error("⚠️ **Risk Status: HIGH-RISK MINE** (High acoustic resonance signature)")
    elif mine_probability >= 0.50:
        st.warning("⚡ **Risk Status: MODERATE MINE RISK** (Elevated acoustic reflection)")
    elif mine_probability >= 0.35:
        st.info("🔍 **Risk Status: BORDERLINE ACOUSTIC SIGNAL** (Acoustic overlap boundary zone)")
    else:
        st.success("🛡️ **Risk Status: SAFE ROCK TARGET** (Natural seabed resonance profile)")


def render_empty_state(title: str, subtitle: str, icon: str = "🎯"):
    """Renders an empty state placeholder card with icon and callout."""
    st.markdown(f"""
    <div class="empty-state-box">
        <div class="empty-state-icon">{icon}</div>
        <div class="empty-state-title">{title}</div>
        <div class="empty-state-subtitle">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)


def render_diagnostic_card(title: str, value: str, description: str, status_badge: str = "✅ PASSED"):
    """Renders a structured diagnostic test card."""
    is_passed = "PASSED" in status_badge or "✅" in status_badge
    is_warning = "⚠️" in status_badge or "BOTTLE" in status_badge
    
    badge_color = "#00E676" if is_passed else ("#FFB300" if is_warning else "#00E5FF")
    badge_bg = "rgba(0, 230, 118, 0.15)" if is_passed else ("rgba(255, 179, 0, 0.15)" if is_warning else "rgba(0, 229, 255, 0.15)")
    
    st.markdown(f"""
    <div class="diagnostic-card">
        <div class="diagnostic-title">
            <span>{title} <b style="color: #FFFFFF; margin-left: 6px;">`{value}`</b></span>
            <span style="background: {badge_bg}; color: {badge_color}; padding: 2px 8px; border-radius: 4px; font-size: 0.76rem; border: 1px solid {badge_color}; font-weight: 700;">{status_badge}</span>
        </div>
        <div class="diagnostic-desc">{description}</div>
    </div>
    """, unsafe_allow_html=True)


def render_model_card_sidebar(active_pipeline, model_version: str):
    """Renders a compact model card summary in the sidebar."""
    with st.sidebar.expander("📋 Model Architecture Card", expanded=False):
        st.markdown(f"""
        **Version**: `{model_version}`  
        **Pipeline Steps**:
        1. `StandardScaler()` (Feature Normalization)
        2. `PCA(n_components=43, var=99.1%)`
        3. `SVC(kernel='rbf', C=25.33, gamma=0.0126)`
        
        **Target Performance**:
        - 10-Fold CV Acc: `89.90%`
        - Mine Sensitivity: `91.89%`
        - ROC-AUC: `0.9485`
        
        **Deployment**: ONNX `[None, 60]`
        """)
