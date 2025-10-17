# frontend/app.py — GAMMA-KYC Frontend 
import io
import json
import time
from typing import Dict, Any, List, Optional

import requests
import pandas as pd
from PIL import Image
import streamlit as st

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="GAMMA-KYC • Compliance Copilot",
    page_icon="✅",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------
# Backend base (with sidebar override)
# -----------------------------
DEFAULT_BACKEND_BASE = st.secrets.get("backend_base", "http://127.0.0.1:8000")
if "backend_base" not in st.session_state:
    st.session_state.backend_base = DEFAULT_BACKEND_BASE

TIMEOUT = (15, 180)  # (connect, read) seconds

# -----------------------------
# Accessibility / theme helpers
# -----------------------------
def apply_accessibility(high_contrast: bool, font_scale: float, dyslexic_font: bool):
    # Only inject once per run
    if st.session_state.get("_acc_css_applied"):
        return

    contrast_css = """
    :root, .stApp {
      --bg: #0b0d0f; --fg: #f3f4f6; --card: #151922; --muted: #9ca3af; --accent: #60a5fa;
    }
    .stApp { background-color: var(--bg); color: var(--fg); }
    .stMarkdown, .stText, .stDataFrame, .stTable, .stSelectbox, p, span, div {
      color: var(--fg) !important;
    }
    .stButton>button, .stDownloadButton>button {
      background-color: var(--accent) !important; color: #0b0d0f !important; border: 0 !important;
    }
    .stAlert { background-color: var(--card) !important; border: 1px solid #374151 !important; }
    """
    font_css = f"html, body, [class*='css'] {{ font-size: {font_scale}rem; }}"
    dys_css = """
    @font-face {
      font-family: 'OpenDyslexic';
      src: local('OpenDyslexic-Regular'), url('https://fonts.cdnfonts.com/s/17408/OpenDyslexic-Regular.woff') format('woff');
    }
    * { font-family: 'OpenDyslexic', system-ui, -apple-system, Segoe UI, Roboto, Ubuntu, Cantarell, 'Helvetica Neue', Arial, 'Noto Sans', 'Liberation Sans', sans-serif; }
    """
    st.markdown(
        "<style>" +
        (contrast_css if high_contrast else "") +
        font_css +
        (dyslexic_font and dys_css or "") +
        "</style>",
        unsafe_allow_html=True,
    )
    st.session_state["_acc_css_applied"] = True

# -----------------------------
# Small utils
# -----------------------------
def human_bytes(n: Optional[int]) -> str:
    if n is None:
        return "-"
    units = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    f = float(n)
    while f >= 1024 and i < len(units) - 1:
        f /= 1024.0
        i += 1
    return f"{f:.1f}{units[i]}"

def to_download_button_bytes(obj: Any, filename: str, label: str):
    data = json.dumps(obj, indent=2).encode("utf-8")
    st.download_button(label=label, data=data, file_name=filename, mime="application/json")

def fields_to_csv(fields: Dict[str, Any]) -> bytes:
    # Flatten complex values to strings for CSV
    flat = {k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in fields.items()}
    df = pd.DataFrame([flat])
    return df.to_csv(index=False).encode("utf-8")

def flags_badges(flags: List[Dict[str, Any]]):
    if not flags:
        st.success("No deterministic rule flags.", icon="🟢")
        return
    for f in flags:
        ftype = f.get("type", "flag")
        expl = f.get("explanation", "")
        conf = f.get("confidence", 0.0)
        st.write(f"**{ftype}** — {expl} _(conf: {conf:.2f})_")

def infer_doc_type_from_fields(fields: Dict[str, Any]) -> Optional[str]:
    txt = " ".join([f"{k} {v}" for k, v in fields.items()]).lower()
    if "aadhaar" in txt or "uidai" in txt: return "aadhaar"
    if "income tax department" in txt or "permanent account number" in txt: return "pan"
    if "passport" in txt: return "passport"
    if "elector" in txt or "election commission" in txt or "epic" in txt: return "voter"
    return None

# -----------------------------
# Backend calls
# -----------------------------
def _http_error_box(e: Exception):
    st.error(f"Request failed to `{st.session_state.backend_base}`:\n\n{e}", icon="⛔")

def call_backend_ingest(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    files = {"file": (filename, file_bytes)}
    r = requests.post(f"{st.session_state.backend_base}/ingest", files=files, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()

def call_backend_analyze(doc_id: str, usecase: str, mock: bool) -> Dict[str, Any]:
    r = requests.post(
        f"{st.session_state.backend_base}/analyze",
        params={"doc_id": doc_id, "usecase": usecase, "mock": str(mock).lower()},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()

def call_backend_analyze_agent(doc_id: str, usecase: str, mock: bool) -> Dict[str, Any]:
    r = requests.post(
        f"{st.session_state.backend_base}/analyze_agent",
        params={"doc_id": doc_id, "usecase": usecase, "mock": str(mock).lower()},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()

# -----------------------------
# Preview helpers
# -----------------------------
def preview_image_or_pdf(file_bytes: bytes, filename: str):
    suffix = filename.lower().split(".")[-1]
    if suffix in ("png", "jpg", "jpeg", "webp"):
        try:
            img = Image.open(io.BytesIO(file_bytes))
            st.image(img, caption=filename, width="stretch")
        except Exception:
            st.caption("Preview unavailable for this image.")
    elif suffix == "pdf":
        st.caption("PDF preview (first page).")
        try:
            from pdf2image import convert_from_bytes
            pages = convert_from_bytes(file_bytes, first_page=1, last_page=1, dpi=160)
            if pages:
                st.image(pages[0], caption=f"{filename} (page 1)", width="stretch")
        except Exception:
            st.caption("Install `pdf2image` and system poppler to preview PDFs. Upload still works.")
    else:
        st.caption("Preview not supported for this format, but analysis still works.")

# -----------------------------
# Gauge (matplotlib) for anomaly
# -----------------------------
def render_gauge(score: Optional[float], threshold: Optional[float]):
    import matplotlib.pyplot as plt
    if score is None:
        st.info("Anomaly score not available.")
        return
    thr = threshold if threshold is not None else 0.5
    fig, ax = plt.subplots(figsize=(5.2, 0.66))
    ax.barh([0], [max(0.0, min(1.0, float(score)))], height=0.3)
    ax.axvline(thr, linestyle="--")
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel("Anomaly score (0=clean, 1=anomalous)")
    st.pyplot(fig, clear_figure=True)

# -----------------------------
# Governance composer
# -----------------------------
def compose_governance_if_missing(resp: Dict[str, Any]) -> Dict[str, Any]:
    gov = resp.get("governance") or {}
    if gov.get("summary"):
        return gov

    flags = resp.get("flags", []) or []
    ml = resp.get("ml_anomaly", {}) or {}
    score = ml.get("score", None)
    thr = ml.get("threshold", 0.5)

    lines = ["Governance Summary:"]
    if flags:
        lines.append("* Deterministic Flags:")
        for f in flags:
            lines.append(f"- {f.get('type','flag')} :: {f.get('explanation','')}")
    else:
        lines.append("* Deterministic Flags: None")

    if score is not None:
        lines.append(f"* ML Anomaly: score={score:.2f}, threshold={thr:.2f}")
    else:
        lines.append("* ML Anomaly: unavailable")

    critical = any(f.get("type","").lower() in {"expiry_invalid","id_mismatch","fake_seal"} for f in flags)
    rec = "Review" if (critical or (score is not None and thr is not None and score >= thr)) else "Approve"

    return {"summary": "\n".join(lines), "recommended_action": rec}

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("GAMMA-KYC")
st.sidebar.caption("Governance-Aware Multi-Agent Multimodal AI")

st.sidebar.subheader("Backend")
backend_url_input = st.sidebar.text_input(
    "Backend URL",
    st.session_state.backend_base,
    help="Override at runtime. Also configurable via ~/.streamlit/secrets.toml → backend_base=..."
)
# Update the session state if user changed it
if backend_url_input and backend_url_input != st.session_state.backend_base:
    st.session_state.backend_base = backend_url_input

st.sidebar.subheader("Mode")
mode = st.sidebar.radio("Analysis mode", ["Agentic (/analyze_agent)", "Deterministic (/analyze)"], index=0)
usecase = st.sidebar.selectbox("Usecase", ["kyc", "invoice", "hr"], index=0)
use_mock = st.sidebar.toggle("Mock OCR (offline demo)", value=False)

st.sidebar.divider()
st.sidebar.subheader("Accessibility")
hc = st.sidebar.toggle("High contrast", value=False)
fs = st.sidebar.slider("Font scale", 0.8, 1.6, 1.0, 0.05)
dys = st.sidebar.toggle("Dyslexic-friendly font", value=False)
apply_accessibility(hc, fs, dys)

st.sidebar.divider()
batch_mode = st.sidebar.toggle("Batch mode (multi-file)", value=False)
tts_enabled = st.sidebar.toggle("Read governance aloud (TTS)", value=False,
                                help="Uses your browser's built-in speech synthesis. No extra packages needed.")
st.sidebar.caption("Tip: keep your system sound on for TTS.")

# Optional manual doc-type override
doc_type_override = st.sidebar.selectbox("Doc type override (optional)", ["auto", "aadhaar", "pan", "passport", "voter"], index=0)

# -----------------------------
# Main
# -----------------------------
st.title("Compliance Copilot — GAMMA-KYC")
st.write("Upload a KYC document (image/PDF). The app runs OCR + rule checks + ML anomaly and produces an **audit-ready** summary.")

if batch_mode:
    uploads = st.file_uploader("Upload documents", type=["png","jpg","jpeg","pdf"], accept_multiple_files=True)
else:
    one = st.file_uploader("Upload a document", type=["png","jpg","jpeg","pdf"], accept_multiple_files=False)
    uploads = [one] if one else []

if not uploads:
    st.info("Select or drop files to begin.")
    st.stop()

# -----------------------------
# Processing loop
# -----------------------------
for idx, up in enumerate(uploads, 1):
    if up is None:
        continue

    st.divider()
    st.caption(f"Processing item {idx} of {len(uploads)}")
    left, right = st.columns([1.0, 1.65], vertical_alignment="top")

    with left:
        st.subheader("Document")
        st.caption(f"**File**: {up.name} • **Size**: {human_bytes(up.size)}")
        bytes_ = up.read()
        preview_image_or_pdf(bytes_, up.name)

        with st.spinner("Uploading to backend..."):
            try:
                r_ing = call_backend_ingest(bytes_, up.name)
            except Exception as e:
                _http_error_box(e)
                continue

        doc_id = r_ing.get("doc_id")
        st.caption(f"doc_id: `{doc_id}`")
        if not doc_id:
            st.error("Backend did not return a doc_id.", icon="⛔")
            continue

        with st.spinner("Analyzing…"):
            t0 = time.time()
            try:
                if mode.startswith("Agentic"):
                    resp = call_backend_analyze_agent(doc_id, usecase, use_mock)
                else:
                    resp = call_backend_analyze(doc_id, usecase, use_mock)
            except Exception as e:
                _http_error_box(e)
                continue
            app_latency_ms = int((time.time() - t0) * 1000)

    with right:
        st.subheader("Results")
        tabs = st.tabs(["Overview", "Fields", "Flags & Anomaly", "Governance", "Exports"])

        with tabs[0]:
            fields = resp.get("fields", {}) or {}
            ml = resp.get("ml_anomaly", {}) or {}
            metrics = resp.get("metrics", {}) or {}

            # Optional doc type override flows back into CSV/exports (not backend)
            inferred = infer_doc_type_from_fields(fields)
            if doc_type_override != "auto":
                dtype = doc_type_override
                fields = {**fields, "doc_type": dtype}
            else:
                dtype = inferred or fields.get("doc_type") or "unknown"

            chip = f"`{str(dtype).upper()}`"
            st.markdown(f"**Detected Doc Type:** {chip}")

            gov = compose_governance_if_missing(resp)
            rec = gov.get("recommended_action", "Approve")
            color = "🟢" if rec.lower() == "approve" else "🟠"
            st.markdown(f"**Decision:** {color} {rec}")

            c1, c2, c3, c4 = st.columns(4)
            s = ml.get("score", None); thr = ml.get("threshold", None)
            c1.metric("Anomaly score", f"{s:.2f}" if s is not None else "—")
            c2.metric("Threshold", f"{thr:.2f}" if thr is not None else "—")
            c3.metric("Latency (backend)", f"{metrics.get('latency_ms','-')} ms")
            c4.metric("Latency (UI)", f"{app_latency_ms} ms")

            # Quality / pipeline breadcrumbs
            used_enhancement = resp.get("used_enhancement") or metrics.get("used_enhancement")
            ocr_source = metrics.get("ocr_source", "unknown")
            st.caption(f"Pipeline: enhancement **{'ON' if used_enhancement else 'OFF'}**, OCR source: **{ocr_source}**")

            render_gauge(ml.get("score"), ml.get("threshold"))

        with tabs[1]:
            fields = resp.get("fields", {}) or {}
            if fields:
                clean = {k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in fields.items()}
                df = pd.DataFrame([clean]).T.reset_index()
                df.columns = ["Field", "Value"]
                st.dataframe(df, width="stretch", hide_index=True)
            else:
                st.warning("No structured fields extracted.", icon="⚠️")

        with tabs[2]:
            left2, right2 = st.columns([1.1, 0.9], vertical_alignment="top")
            with left2:
                st.markdown("**Deterministic flags**")
                flags_badges(resp.get("flags", []) or [])
            with right2:
                st.markdown("**ML anomaly**")
                score = ml.get("score", None)
                thr = ml.get("threshold", None)
                if score is not None:
                    st.metric("Score", f"{score:.2f}")
                if thr is not None:
                    st.caption(f"Decision threshold: {thr:.2f}")
                render_gauge(score, thr)
                reasons = ml.get("reasons", []) or []
                if reasons:
                    st.write("**Reasons:**")
                    for r in reasons:
                        st.write(f"- {r}")
                else:
                    st.caption("No explicit reasons returned.")

        with tabs[3]:
            gov = compose_governance_if_missing(resp)
            summary_text = gov.get("summary", "N/A")
            st.code(summary_text)
            st.info(f"Recommended action: **{gov.get('recommended_action', 'Approve')}**")

            # --- Optional TTS (Web Speech API in browser) ---
            if tts_enabled:
                st.components.v1.html(
                    f"""
                    <script>
                    const summary = {json.dumps(summary_text)};
                    function speak(txt) {{
                        if (!("speechSynthesis" in window)) {{
                            alert("Speech synthesis not supported in this browser.");
                            return;
                        }}
                        const u = new SpeechSynthesisUtterance(txt);
                        u.rate = 1.0; u.pitch = 1.0;
                        speechSynthesis.cancel();
                        speechSynthesis.speak(u);
                    }}
                    </script>
                    <button onclick="speak(summary)" style="padding:10px 14px;border-radius:10px;border:0;background:#60a5fa;color:#0b0d0f;font-weight:600;cursor:pointer;">
                        🔊 Read summary aloud
                    </button>
                    """,
                    height=60
                )

        with tabs[4]:
            c1, c2 = st.columns(2)
            to_download_button_bytes(resp, f"{doc_id}_analysis.json", "⬇️ Download JSON report")
            fields = resp.get("fields", {}) or {}
            csv_bytes = fields_to_csv(fields) if fields else b""
            st.download_button("⬇️ Download fields CSV", csv_bytes, file_name=f"{doc_id}_fields.csv", disabled=not bool(fields))

st.success("Ready.", icon="✅")
