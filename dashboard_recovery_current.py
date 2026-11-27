import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.camera import Camera
from src.face_detection import FaceDetector
from src.signal_processing import estimate_bpm, estimate_chrom_bpm


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PulseVision",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# MEASUREMENT SETTINGS
# ============================================================

MIN_SAMPLES = 180
MAX_SAMPLES = 300

# BPM is calculated approximately once every second
BPM_UPDATE_SECONDS = 1.0

# Graph updates slower than camera to reduce flickering
GRAPH_UPDATE_SECONDS = 0.75

# Number of BPM candidates needed before locking
LOCK_WINDOW = 6

# Maximum standard deviation allowed for lock
LOCK_STD_THRESHOLD = 4.0

# Reject sudden BPM jumps
MAX_BPM_JUMP = 20.0

MIN_VALID_BPM = 45.0
MAX_VALID_BPM = 180.0

# Reset signal if face disappears too long
FACE_LOST_RESET_SECONDS = 2.0


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
<style>
:root {
    --bg: #000000;
    --surface: #0b0b0b;
    --border: #292929;
    --text: #ffffff;
    --muted: #999999;
}

.stApp {
    background: #000000;
    color: #ffffff;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -1.5px;
}

.subtitle {
    color: #999999;
    font-size: 15px;
    margin-bottom: 24px;
}

.system-ready {
    color: #ffffff;
    font-weight: 600;
    text-align: right;
    padding-top: 15px;
}

.bpm-card {
    background: #0b0b0b;
    border: 1px solid #303030;
    border-radius: 18px;
    padding: 32px 24px;
    text-align: center;
    min-height: 230px;
}

.bpm-card:hover {
    border-color: #666666;
}

.bpm-number {
    font-size: 68px;
    font-weight: 800;
    color: #ffffff;
    line-height: 1.1;
    letter-spacing: -2px;
}

.bpm-unit {
    color: #999999;
    font-size: 14px;
    margin-top: 10px;
}

.badge {
    display: inline-block;
    margin-top: 18px;
    padding: 7px 18px;
    border-radius: 30px;
    font-weight: 600;
    font-size: 13px;
    background: #171717;
    border: 1px solid #383838;
    color: #ffffff;
}

.normal, .low, .high, .waiting, .locked {
    color: #ffffff;
    background: #171717;
    border: 1px solid #383838;
}

.detected, .complete {
    padding: 14px;
    border-radius: 10px;
    color: #ffffff;
    background: #101010;
    border: 1px solid #333333;
    font-weight: 600;
}

.not-detected, .stabilizing {
    padding: 14px;
    border-radius: 10px;
    color: #cccccc;
    background: #101010;
    border: 1px solid #333333;
}

section[data-testid="stSidebar"] {
    background: #050505;
    border-right: 1px solid #222222;
}

section[data-testid="stSidebar"] * {
    color: #eeeeee;
}

div[data-testid="stMetric"] {
    background: #0b0b0b;
    border: 1px solid #292929;
    padding: 18px;
    border-radius: 14px;
}

div[data-testid="stMetric"] label {
    color: #999999 !important;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #ffffff !important;
}

.stButton > button {
    background: #ffffff;
    color: #000000;
    border: 1px solid #ffffff;
    border-radius: 9px;
    font-weight: 650;
    padding: 9px 20px;
}

.stButton > button:hover {
    background: #cccccc;
    color: #000000;
    border-color: #cccccc;
}

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"],
.stTextArea textarea {
    background: #101010 !important;
    color: #ffffff !important;
    border-color: #333333 !important;
    border-radius: 9px !important;
}

.stTabs [data-baseweb="tab"] {
    color: #999999;
}

.stTabs [aria-selected="true"] {
    color: #ffffff !important;
    border-bottom-color: #ffffff !important;
}

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border: 1px solid #292929;
    border-radius: 12px;
    overflow: hidden;
}

hr {
    border-color: #292929;
}

::-webkit-scrollbar {
    width: 7px;
}

::-webkit-scrollbar-track {
    background: #000000;
}

::-webkit-scrollbar-thumb {
    background: #333333;
    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {
    background: #555555;
}

/* PulseVision neutral notification panels */
div[data-testid="stAlert"] {
    background: #101010 !important;
    border: 1px solid #303030 !important;
    border-left: 3px solid #777777 !important;
    border-radius: 10px !important;
    color: #eeeeee !important;
}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span {
    color: #eeeeee !important;
}

/* Neutralize sidebar instruction panels */
section[data-testid="stSidebar"] div[data-testid="stAlert"] {
    background: #101010 !important;
    border: 1px solid #303030 !important;
    border-radius: 10px !important;
}

</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# AUTHENTICATION GATE
# ============================================================

import database

if "authenticated_user" not in st.session_state:
    st.session_state.authenticated_user = None

if st.session_state.authenticated_user is None:

    # Premium login-page styling. Applied only before login.
    st.markdown("""
    <style>
    /* Login page background */
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 15% 15%, #202020 0%, transparent 42%),
            radial-gradient(ellipse at 90% 85%, #101010 0%, transparent 38%),
            #000000 !important;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
    }

    [data-testid="stSidebar"] {
        display: none !important;
    }

    .block-container {
        max-width: 1120px !important;
        padding-top: 3rem !important;
        padding-bottom: 3rem !important;
    }

    /* Brand heading */
    .hr-brand {
        color: #f0fbff;
        font-size: clamp(34px, 4vw, 54px);
        font-weight: 800;
        letter-spacing: -1.8px;
        line-height: 1.1;
        margin: 12px 0;
    }

    .hr-brand span {
        color: #ffffff;
    }

    .hr-tagline {
        color: #b1cbd8;
        font-size: 17px;
        line-height: 1.7;
        max-width: 470px;
    }

    .hr-eyebrow {
        display: inline-block;
        color: #ffffff;
        border: 1px solid rgba(84, 240, 220, 0.35);
        background: rgba(30, 190, 180, 0.09);
        border-radius: 30px;
        padding: 7px 13px;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1.6px;
    }

    .hr-heart {
        color: #ffffff;
        font-size: 54px;
        margin: 12px 0 6px;
        text-shadow: 0 0 25px rgba(57, 230, 208, 0.35);
    }

    .hr-status {
        color: #91b5c5;
        font-size: 13px;
        margin-top: 12px;
    }

    /* Login form surface */
    div[data-testid="stForm"] {
        background: rgba(13, 39, 54, 0.78);
        border: 1px solid rgba(87, 159, 181, 0.30);
        border-radius: 20px;
        padding: 24px;
        box-shadow: 0 18px 60px rgba(0, 0, 0, 0.25);
    }

    div[data-testid="stTabs"] button {
        color: #b6d2df !important;
        font-weight: 600 !important;
    }

    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: #52edda !important;
    }

    div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        background-color: #ffffff !important;
    }

    .stTextInput label {
        color: #d8edf5 !important;
        font-weight: 600 !important;
    }

    .stTextInput input {
        background: #0a202d !important;
        color: #f0fbff !important;
        border: 1px solid #285165 !important;
        border-radius: 10px !important;
        min-height: 44px;
    }

    .stTextInput input:focus {
        border-color: #ffffff !important;
        box-shadow: 0 0 0 1px #ffffff !important;
    }

    .stButton > button,
    [data-testid="stFormSubmitButton"] button {
        background: linear-gradient(100deg, #0fa6b7, #39d9c5) !important;
        color: #05202a !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 800 !important;
        min-height: 46px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }

    .stButton > button:hover,
    [data-testid="stFormSubmitButton"] button:hover {
        box-shadow: 0 6px 24px rgba(57, 230, 208, 0.20);
        transform: translateY(-1px);
    }

    div[data-testid="stAlert"] {
        border-radius: 10px;
    }

    .hr-footer {
        color: #7898a8;
        font-size: 12px;
        text-align: center;
        margin-top: 24px;
    }

    @media (max-width: 700px) {
        .block-container {
            padding-top: 1.5rem !important;
        }

        .hr-brand {
            font-size: 36px;
        }

        div[data-testid="stForm"] {
            padding: 16px;
        }
    }
    </style>
    """, unsafe_allow_html=True)

    # Two-column welcome and authentication layout.
    left, right = st.columns([1.05, 1], gap="large")

    with left:
        st.markdown("""
        <div style="padding-top: 32px;">
            <div class="hr-eyebrow">AI-POWERED WELLNESS</div>
            <div class="hr-heart">♥</div>
            <div class="hr-brand">Heart Rate<br><span>AI.</span></div>
            <div class="hr-tagline">
                Your personal wellness space, powered by intelligent
                heart-rate monitoring and real-time signal analysis.
            </div>
            <div style="margin-top: 28px; max-width: 440px;">
                <svg viewBox="0 0 440 100"
                     style="width:100%; height:auto;"
                     xmlns="http://www.w3.org/2000/svg"
                     role="img" aria-label="Heartbeat waveform">
                    <defs>
                        <linearGradient id="hrline" x1="0" y1="0" x2="1" y2="0">
                            <stop offset="0%" stop-color="#0fa6b7"/>
                            <stop offset="100%" stop-color="#55f0d9"/>
                        </linearGradient>
                    </defs>
                    <path d="M0 53 L70 53 L92 53 L108 39
                             L124 69 L145 12 L169 83
                             L188 53 L225 53 L246 53
                             L261 42 L277 62 L294 53
                             L440 53"
                          fill="none" stroke="url(#hrline)"
                          stroke-width="3" stroke-linecap="round"
                          stroke-linejoin="round"/>
                    <path d="M0 53 L440 53"
                          fill="none" stroke="#245064"
                          stroke-width="1" stroke-dasharray="4 8"/>
                </svg>
            </div>
            <div class="hr-status">●  Intelligent monitoring · Personal health insights</div>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown(
            '<div style="padding-top: 20px;"></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div style="color:#f0fbff;font-size:27px;'
            'font-weight:750;margin-bottom:5px;">Welcome back</div>'
            '<div style="color:#a9c6d4;font-size:14px;'
            'margin-bottom:22px;">Sign in to continue to your wellness space.</div>',
            unsafe_allow_html=True,
        )

        login_tab, register_tab = st.tabs(["Sign In", "Create Account"])

        with login_tab:
            with st.form("login_form"):
                login_username = st.text_input(
                    "Username",
                    key="login_username",
                    placeholder="Enter your username",
                )
                login_password = st.text_input(
                    "Password",
                    type="password",
                    key="login_password",
                    placeholder="Enter your password",
                )
                login_submitted = st.form_submit_button(
                    "Sign In  →",
                    type="primary",
                    use_container_width=True,
                )

            if login_submitted:
                if not login_username.strip() or not login_password:
                    st.warning("Please enter your username and password.")
                else:
                    user = database.authenticate_user(
                        login_username.strip(), login_password
                    )
                    if user:
                        st.session_state.authenticated_user = user
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")

            st.caption(
                "Use your registered account. Administrator access continues "
                "to use your existing account role."
            )

        with register_tab:
            with st.form("register_form"):
                register_name = st.text_input(
                    "Full name",
                    key="register_name",
                    placeholder="Enter your full name",
                )
                register_username = st.text_input(
                    "Choose a username",
                    key="register_username",
                    placeholder="Create a username",
                )
                register_password = st.text_input(
                    "Create a password (at least 8 characters)",
                    type="password",
                    key="register_password",
                    placeholder="Create a strong password",
                )
                register_confirm = st.text_input(
                    "Confirm password",
                    type="password",
                    key="register_confirm",
                    placeholder="Re-enter your password",
                )
                register_submitted = st.form_submit_button(
                    "Create Account  →",
                    type="primary",
                    use_container_width=True,
                )

            if register_submitted:
                if not all([
                    register_name.strip(),
                    register_username.strip(),
                    register_password,
                    register_confirm,
                ]):
                    st.warning("Please fill in all fields.")
                elif len(register_password) < 8:
                    st.warning("Your password must be at least 8 characters.")
                elif register_password != register_confirm:
                    st.error("The passwords do not match.")
                else:
                    success, message = database.register_user(
                        register_name.strip(),
                        register_username.strip(),
                        register_password,
                    )
                    if success:
                        st.success(
                            message + " You can now sign in using the Sign In tab."
                        )
                    else:
                        st.error(message)

        st.markdown(
            '<div class="hr-footer">'
            'PULSEVISION · INTELLIGENCE FOR YOUR WELLNESS'
            '</div>',
            unsafe_allow_html=True,
        )

    st.stop()

current_user = st.session_state.authenticated_user
st.session_state.user_id = current_user["id"]
st.session_state.user_role = current_user["role"]
st.session_state.user_name = current_user["full_name"]



# SESSION STATE
# ============================================================

defaults = {

    "running": False,

    "camera": None,
    "detector": None,

    "signal_buffer": [],
    "timestamp_buffer": [],
    "rgb_buffer": [],

    "candidate_bpms": [],

    "raw_bpm": None,
    "locked_bpm": None,
    "bpm_locked": False,

    "actual_fps": None,

    "all_bpm": [],
    "current_bpm": None,

    "session_start": None,

    "last_bpm_time": 0.0,
    "last_graph_time": 0.0,

    "last_face_time": 0.0,
    "face_was_lost": False,

    "history": [],
}


for key, value in defaults.items():

    if key not in st.session_state:

        st.session_state[key] = value


# ============================================================
# RESET MEASUREMENT
# ============================================================

def reset_measurement():

    st.session_state.signal_buffer = []

    st.session_state.timestamp_buffer = []

    st.session_state.rgb_buffer = []

    st.session_state.candidate_bpms = []

    st.session_state.raw_bpm = None

    st.session_state.locked_bpm = None

    st.session_state.bpm_locked = False

    st.session_state.actual_fps = None

    st.session_state.current_bpm = None

    st.session_state.all_bpm = []

    st.session_state.history = []

    st.session_state.last_bpm_time = 0.0

    st.session_state.last_graph_time = 0.0

    st.session_state.last_face_time = (
        time.perf_counter()
    )

    st.session_state.face_was_lost = False

    st.session_state.session_start = None


# ============================================================
# CAMERA CLEANUP
# ============================================================

def close_camera():

    camera = st.session_state.camera

    if camera is None:
        return

    try:

        if hasattr(camera, "close"):

            camera.close()

        elif hasattr(camera, "release"):

            camera.release()

        elif hasattr(camera, "cap"):

            if camera.cap is not None:

                camera.cap.release()

    except Exception:

        pass

    st.session_state.camera = None


#============================================================
# DETECTOR CLEANUP
# ============================================================

def close_detector():

    detector = st.session_state.detector

    if detector is None:
        return

    try:
#
        detector.close()

    except Exception:

        pass

    st.session_state.detector = None


# ============================================================
# ACTUAL FPS
# ============================================================

def calculate_actual_fps(timestamps):

    if timestamps is None:

        return None

    if len(timestamps) < 30:

        return None

    times = np.asarray(
        timestamps,
        dtype=np.float64
    )

    differences = np.diff(times)

    if len(differences) == 0:

        return None

    differences = differences[
        (differences > 0.001)
        &
        (differences < 0.2)
    ]

    if len(differences) < 10:

        return None

    median_interval = np.median(
        differences
    )

    if median_interval <= 0:

        return None

    fps = 1.0 / median_interval

    if fps < 5 or fps > 120:

        return None

    return float(fps)


# ============================================================
# FOREHEAD ROI
# ============================================================

def get_forehead_roi(
    frame,
    face_landmarks
):

    if frame is None:

        return None

    if face_landmarks is None:

        return None

    h, w, _ = frame.shape

    landmark_ids = [
        10,
        338,
        297,
        332,
        284,
    ]

    points = []

    try:

        for idx in landmark_ids:

            landmark = (
                face_landmarks.landmark[idx]
            )

            px = int(
                landmark.x * w
            )

            py = int(
                landmark.y * h
            )

            points.append(
                (px, py)
            )

    except Exception:

        return None

    if not points:

        return None

    points = np.asarray(
        points,
        dtype=np.int32
    )

    x, y, rw, rh = cv2.boundingRect(
        points
    )

    # ========================================================
    # SAME LARGER ROI USED BY WORKING TEST
    # ========================================================

    center_x = (
        x + rw // 2
    )

    roi_width = max(
        int(rw * 0.80),
        30
    )

    roi_height = max(
        int(rh * 0.90),
        15
    )

    x = (
        center_x
        -
        roi_width // 2
    )

    rw = roi_width

    rh = roi_height

    y = (
        y
        +
        int(rh * 0.10)
    )

    # Boundary checks

    x = max(
        0,
        x
    )

    y = max(
        0,
        y
    )

    x2 = min(
        w,
        x + rw
    )

    y2 = min(
        h,
        y + rh
    )

    if x2 <= x:

        return None

    if y2 <= y:

        return None

    roi = frame[
        y:y2,
        x:x2
    ]

    if roi.size == 0:

        return None

    return (
        roi,
        x,
        y,
        x2,
        y2
    )


# ============================================================
# GREEN SIGNAL
# ============================================================

def extract_green_value(roi):

    if roi is None:

        return None

    if roi.size == 0:

        return None

    green_channel = (
        roi[:, :, 1]
    )

    value = float(
        np.mean(
            green_channel
        )
    )

    if not np.isfinite(
        value
    ):

        return None

    return value


# ============================================================
# RGB SIGNAL (EXPERIMENTAL)
# ============================================================

def extract_rgb_values(roi):
    """Return mean red, green, and blue values from the forehead ROI."""

    if roi is None or roi.size == 0:
        return None

    # OpenCV frames use BGR channel order.
    means = np.mean(roi, axis=(0, 1))

    if len(means) < 3 or not np.isfinite(means[:3]).all():
        return None

    blue, green, red = map(float, means[:3])

    return {
        "red": red,
        "green": green,
        "blue": blue,
    }


# ============================================================
# VALID BPM
# ============================================================

def is_valid_bpm(bpm):

    if bpm is None:

        return False

    try:

        bpm = float(
            bpm
        )

    except Exception:

        return False

    if not np.isfinite(
        bpm
    ):

        return False

    if bpm < MIN_VALID_BPM:

        return False

    if bpm > MAX_VALID_BPM:

        return False

    return True


# ============================================================
# ADD BPM CANDIDATE
# ============================================================

def add_bpm_candidate(
    raw_bpm
):

    if not is_valid_bpm(
        raw_bpm
    ):

        return False

    raw_bpm = float(
        raw_bpm
    )

    candidates = (
        st.session_state.candidate_bpms
    )

    # ========================================================
    # JUMP REJECTION
    # ========================================================

    if len(candidates) >= 3:

        recent = candidates[
            -LOCK_WINDOW:
        ]

        recent_median = float(
            np.median(
                recent
            )
        )

        difference = abs(
            raw_bpm
            -
            recent_median
        )

        if difference > MAX_BPM_JUMP:

            print(
                "Rejected BPM jump: "
                f"{recent_median:.1f} "
                f"-> {raw_bpm:.1f}"
            )

            return False

    candidates.append(
        raw_bpm
    )

    if len(candidates) > 20:

        candidates.pop(0)

    return True


# ============================================================
# CHECK BPM LOCK
# ============================================================

def check_bpm_lock():

    candidates = (
        st.session_state.candidate_bpms
    )

    if len(candidates) < LOCK_WINDOW:

        return None

    recent = np.asarray(
        candidates[
            -LOCK_WINDOW:
        ],
        dtype=np.float64
    )

    if not np.all(
        np.isfinite(recent)
    ):

        return None

    median_bpm = float(
        np.median(
            recent
        )
    )

    deviation = float(
        np.std(
            recent
        )
    )

    bpm_range = float(
        np.ptp(
            recent
        )
    )

    print(
        "LOCK CHECK | "
        f"Values="
        f"{np.round(recent, 1).tolist()} | "
        f"Median={median_bpm:.1f} | "
        f"STD={deviation:.2f} | "
        f"Range={bpm_range:.1f}"
    )

    if deviation <= LOCK_STD_THRESHOLD:

        return round(
            median_bpm,
            1
        )

    return None


# ============================================================
# SIGNAL QUALITY
# ============================================================

def calculate_quality():

    signal = (
        st.session_state.signal_buffer
    )

    n = len(signal)

    if n == 0:

        return 0

    if n < 60:

        return 30

    if n < 120:

        return 50

    if n < MIN_SAMPLES:

        return 70

    arr = np.asarray(
        signal,
        dtype=np.float64
    )

    if len(arr) < 20:

        return 50

    # Remove overall trend before judging signal variation

    x = np.arange(
        len(arr),
        dtype=np.float64
    )

    try:

        coefficients = np.polyfit(
            x,
            arr,
            1
        )

        trend = np.polyval(
            coefficients,
            x
        )

        clean = (
            arr
            -
            trend
        )

    except Exception:

        clean = (
            arr
            -
            np.mean(arr)
        )

    std = float(
        np.std(clean)
    )

    if std < 0.05:

        return 35

    diff = np.diff(
        clean
    )

    if len(diff) == 0:

        return 40

    motion = float(
        np.std(diff)
    )

    relative_motion = (
        motion
        /
        (std + 1e-8)
    )

    if relative_motion < 0.30:

        return 95

    if relative_motion < 0.50:

        return 85

    if relative_motion < 0.75:

        return 70

    if relative_motion < 1.0:

        return 55

    return 35


# ============================================================
# BPM CARD
# ============================================================

def get_bpm_status(bpm):
    """
    Return display category for BPM.
    """

    if bpm is None:
        return "WAITING"

    bpm = float(bpm)

    if bpm < 60:
        return "LOW"

    if bpm <= 100:
        return "NORMAL"

    return "HIGH"


def render_bpm(target_box):
    """
    Render the Current Heart Rate card.
    """

    # --------------------------------------------------------
    # LOCKED BPM
    # --------------------------------------------------------

    if (
        st.session_state.bpm_locked
        and
        st.session_state.locked_bpm is not None
    ):

        bpm = float(
            st.session_state.locked_bpm
        )

        status = get_bpm_status(
            bpm
        )

        bpm_text = f"{bpm:.1f}"

        badge_class = (
            f"badge {status.lower()}"
        )

        badge_text = (
            f"🔒 LOCKED • {status}"
        )

    # --------------------------------------------------------
    # RAW / STABILIZING BPM
    # --------------------------------------------------------

    elif (
        st.session_state.raw_bpm
        is not None
    ):

        bpm = float(
            st.session_state.raw_bpm
        )

        status = get_bpm_status(
            bpm
        )

        bpm_text = f"{bpm:.1f}"

        badge_class = (
            "badge waiting"
        )

        badge_text = (
            f"● STABILIZING • {status}"
        )

    # --------------------------------------------------------
    # NO BPM YET
    # --------------------------------------------------------

    else:

        bpm_text = "--"

        badge_class = (
            "badge waiting"
        )

        if st.session_state.running:

            badge_text = (
                "● MEASURING"
            )

        else:

            badge_text = (
                "● READY"
            )

    # --------------------------------------------------------
    # IMPORTANT:
    # HTML is intentionally constructed without indentation.
    # This prevents Streamlit from displaying <div> as text.
    # --------------------------------------------------------

    html = (
        '<div class="bpm-card">'
        f'<div class="bpm-number">{bpm_text}</div>'
        '<div class="bpm-unit">'
        'BEATS PER MINUTE'
        '</div>'
        f'<span class="{badge_class}">'
        f'{badge_text}'
        '</span>'
        '</div>'
    )

    target_box.markdown(
        html,
        unsafe_allow_html=True
    )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        "## ❤️ PulseVision"
    )

    st.caption(
        "Contactless heart-rate estimation "
        "using facial video and rPPG."
    )

    st.divider()

    st.markdown(
        "### Measurement Settings"
    )

    required_samples = st.slider(
        "Required samples",
        MIN_SAMPLES,
        MAX_SAMPLES,
        MIN_SAMPLES,
        20,
        help=(
            "BPM estimation begins after this "
            "number of samples."
        )
    )

    show_roi = st.toggle(
        "Show forehead ROI",
        True
    )

    show_signal = st.toggle(
        "Show live signal",
        True
    )

    st.divider()

    st.markdown(
        "### Stability Settings"
    )

    st.caption(
        f"Candidates required: {LOCK_WINDOW}"
    )

    st.caption(
        f"Lock deviation: ≤ "
        f"{LOCK_STD_THRESHOLD:.1f} BPM"
    )

    st.caption(
        f"Jump rejection: "
        f">{MAX_BPM_JUMP:.0f} BPM"
    )

    st.divider()

    st.info(
        """
**For better readings**

• Keep your head still  
• Look directly at the camera  
• Keep hands away from your face  
• Use steady front lighting  
• Avoid strong backlighting  
• Wait until the BPM is locked
"""
    )




    st.divider()

    st.markdown("### My Account")
    st.write(f"**{st.session_state.user_name}**")
    st.caption(f"Role: {st.session_state.user_role.title()}")

    if st.button("Log out", key="logout_button", use_container_width=True):
        st.session_state.running = False
        close_camera()
        close_detector()
        st.session_state.authenticated_user = None
        st.session_state.pop("user_id", None)
        st.session_state.pop("user_role", None)
        st.session_state.pop("user_name", None)
        st.rerun()


# ============================================================
# HEADER
# ============================================================

header_left, header_right = (
    st.columns(
        [5, 1]
    )
)

with header_left:

    st.markdown(
        '<div class="main-title">'
        '❤️ PulseVision'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Real-Time Contactless Cardiovascular Monitoring'
        '</div>',
        unsafe_allow_html=True
    )


with header_right:

    st.markdown(
        '<div class="system-ready">'
        '● SYSTEM READY'
        '</div>',
        unsafe_allow_html=True
    )


# ============================================================
# CONTROL BUTTONS
# ============================================================

button1, button2, button3, _ = (
    st.columns(
        [1, 1, 1, 3]
    )
)


with button1:

    start = st.button(
        "▶ Start",
        type="primary",
        width="stretch"
    )


with button2:

    stop = st.button(
        "■ Stop",
        width="stretch"
    )


with button3:

    reset = st.button(
        "↻ New Measurement",
        width="stretch"
    )


# ============================================================
# BUTTON ACTIONS
# ============================================================

if reset:

    st.session_state.running = False

    close_camera()

    close_detector()

    reset_measurement()


if stop:

    st.session_state.running = False

    close_camera()

    close_detector()


if (
    start
    and
    not st.session_state.running
):

    close_camera()

    close_detector()

    reset_measurement()

    camera = Camera()

    detector = FaceDetector()

    try:

        opened = camera.open()

    except Exception as e:

        opened = False

        st.error(
            f"Camera error: {e}"
        )

    if opened:

        st.session_state.camera = (
            camera
        )

        st.session_state.detector = (
            detector
        )

        st.session_state.running = True

        st.session_state.session_start = (
            time.time()
        )

        st.session_state.last_face_time = (
            time.perf_counter()
        )

    else:

        st.error(
            "Could not open camera."
        )

        try:

            detector.close()

        except Exception:

            pass


# ============================================================
# MAIN DASHBOARD LAYOUT
# ============================================================

left, right = st.columns(
    [1.7, 1],
    gap="medium"
)


# ============================================================
# CAMERA COLUMN
# ============================================================

with left:

    st.markdown(
        "### 📷 Live Camera"
    )

    camera_box = st.empty()

    camera_status = st.empty()


# ============================================================
# BPM COLUMN
# ============================================================

with right:

    st.markdown(
        "### ❤️ Current Heart Rate"
    )

    bpm_box = st.empty()

    measurement_status_box = (
        st.empty()
    )

    quality_box = st.empty()

    progress_text = st.empty()

    progress_bar = st.empty()


render_bpm(
    bpm_box
)


# ============================================================
# SIGNAL GRAPH
# ============================================================

st.divider()

st.markdown(
    "### 📈 Live Pulse Signal"
)

graph_box = st.empty()


# ============================================================
# DIAGNOSTICS
# ============================================================

st.markdown(
    "### 🔬 Measurement Diagnostics"
)

d1, d2, d3, d4 = st.columns(4)

fps_box = d1.empty()

samples_box = d2.empty()

candidate_box = d3.empty()

raw_box = d4.empty()


# ============================================================
# SESSION STATISTICS
# ============================================================

st.markdown(
    "### 📊 Session Statistics"
)

m1, m2, m3, m4 = (
    st.columns(4)
)

avg_box = m1.empty()

min_box = m2.empty()

max_box = m3.empty()

time_box = m4.empty()


# ============================================================
# HISTORY
# ============================================================

st.divider()

st.markdown(
    "### 📝 Measurement History"
)

history_box = st.empty()


# ============================================================
# UPDATE STATISTICS
# ============================================================

def update_statistics():

    values = (
        st.session_state.all_bpm
    )

    if values:

        avg_box.metric(
            "Average BPM",
            f"{np.mean(values):.1f}"
        )

        min_box.metric(
            "Minimum BPM",
            f"{np.min(values):.1f}"
        )

        max_box.metric(
            "Maximum BPM",
            f"{np.max(values):.1f}"
        )

    else:

        avg_box.metric(
            "Average BPM",
            "—"
        )

        min_box.metric(
            "Minimum BPM",
            "—"
        )

        max_box.metric(
            "Maximum BPM",
            "—"
        )

    if (
        st.session_state.session_start
        is not None
    ):

        duration = int(
            time.time()
            -
            st.session_state.session_start
        )

    else:

        duration = 0

    time_box.metric(
        "Session",
        f"{duration} sec"
    )


# ============================================================
# UPDATE QUALITY / PROGRESS
# ============================================================

def update_quality():

    count = len(
        st.session_state.signal_buffer
    )

    quality = (
        calculate_quality()
    )

    if quality >= 80:

        label = "GOOD"

    elif quality >= 50:

        label = "FAIR"

    else:

        label = "LOW"

    quality_box.markdown(
        f"**Signal Quality:** "
        f"{label} • {quality}%"
    )

    # Once minimum samples are collected, progress represents
    # stabilization instead of raw sample collection.

    if count < required_samples:

        progress = min(
            count / required_samples,
            1.0
        )

        progress_text.caption(
            f"Signal collection: "
            f"{count}/{required_samples} samples"
        )

    elif not st.session_state.bpm_locked:

        candidate_count = len(
            st.session_state.candidate_bpms
        )

        progress = min(
            candidate_count
            /
            LOCK_WINDOW,
            1.0
        )

        progress_text.caption(
            f"BPM stabilization: "
            f"{candidate_count}/{LOCK_WINDOW} "
            f"accepted estimates"
        )

    else:

        progress = 1.0

        progress_text.caption(
            "✓ Measurement complete"
        )

    progress_bar.progress(
        float(progress)
    )


# ============================================================
# UPDATE GRAPH
# ============================================================

def update_graph():

    if not show_signal:

        graph_box.info(
            "Live signal display disabled."
        )

        return

    signal = (
        st.session_state.signal_buffer
    )

    if len(signal) < 2:

        graph_box.info(
            "Waiting for pulse signal..."
        )

        return

    # Keep only recent data
    recent_signal = signal[
        -MAX_SAMPLES:
    ]

    df = pd.DataFrame(
        {
            "Green Intensity":
                recent_signal
        }
    )

    graph_box.line_chart(
        df,
        height=270,
        width="stretch"
    )


# ============================================================
# UPDATE HISTORY
# ============================================================

def update_history():

    history = (
        st.session_state.history
    )

    if not history:

        history_box.info(
            "No completed BPM measurement yet."
        )

        return

    df = pd.DataFrame(
        history[-20:]
    )

    history_box.dataframe(
        df,
        width="stretch",
        hide_index=True
    )


# ============================================================
# UPDATE DIAGNOSTICS
# ============================================================

def update_diagnostics():

    fps = (
        st.session_state.actual_fps
    )

    if fps is None:

        fps_value = "—"

    else:

        fps_value = (
            f"{fps:.1f}"
        )

    fps_box.metric(
        "Actual FPS",
        fps_value
    )

    samples_box.metric(
        "Samples",
        len(
            st.session_state.signal_buffer
        )
    )

    candidate_box.metric(
        "Stable Candidates",
        (
            f"{min(len(st.session_state.candidate_bpms), LOCK_WINDOW)}"
            f"/{LOCK_WINDOW}"
        )
    )

    raw = (
        st.session_state.raw_bpm
    )

    if raw is None:

        raw_value = "—"

    else:

        raw_value = (
            f"{raw:.1f}"
        )

    raw_box.metric(
        "Raw BPM",
        raw_value
    )


# ============================================================
# INITIAL DISPLAY
# ============================================================

update_statistics()

update_quality()

update_graph()

update_history()

update_diagnostics()


if not st.session_state.running:

    if st.session_state.bpm_locked:

        camera_box.success(
            "Measurement complete. "
            "Click New Measurement to measure again."
        )

    else:

        camera_box.info(
            "Camera stopped. "
            "Click Start to begin."
        )


# ============================================================
# LIVE MEASUREMENT
# ============================================================

if st.session_state.running:

    camera = (
        st.session_state.camera
    )

    detector = (
        st.session_state.detector
    )

    while st.session_state.running:

        # ====================================================
        # READ CAMERA
        # ====================================================

        success, frame = (
            camera.read()
        )

        if not success:

            time.sleep(
                0.02
            )

            continue

        current_time = (
            time.perf_counter()
        )

        frame = cv2.flip(
            frame,
            1
        )

        # ====================================================
        # FACE DETECTION
        # ====================================================

        try:

            face_landmarks = (
                detector.detect(
                    frame
                )
            )

        except Exception as e:

            face_landmarks = None

            print(
                "Face detection error:",
                e
            )

        roi_found = False

        green_value = None

        # ====================================================
        # FOREHEAD ROI
        # ====================================================

        if face_landmarks is not None:

            roi_result = (
                get_forehead_roi(
                    frame,
                    face_landmarks
                )
            )

            if roi_result is not None:

                (
                    roi,
                    x,
                    y,
                    x2,
                    y2
                ) = roi_result

                roi_found = True

                st.session_state.last_face_time = (
                    current_time
                )

                st.session_state.face_was_lost = (
                    False
                )

                # ============================================
                # DRAW FOREHEAD ROI
                # ============================================

                if show_roi:

                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        "FOREHEAD ROI",
                        (
                            x,
                            max(
                                30,
                                y - 10
                            )
                        ),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

                # ============================================
                # GREEN CHANNEL
                # ============================================

                green_value = (
                    extract_green_value(
                        roi
                    )
                )

                rgb_value = extract_rgb_values(roi)

                # ============================================
                # COLLECT SIGNAL ONLY UNTIL BPM LOCKS
                # ============================================

                if (
                    green_value is not None
                    and
                    not st.session_state.bpm_locked
                ):

                    st.session_state.signal_buffer.append(
                        green_value
                    )

                    st.session_state.rgb_buffer.append(rgb_value)

                    st.session_state.timestamp_buffer.append(
                        current_time
                    )

                    if (
                        len(
                            st.session_state.signal_buffer
                        )
                        >
                        MAX_SAMPLES
                    ):

                        st.session_state.signal_buffer.pop(
                            0
                        )

                        st.session_state.timestamp_buffer.pop(0)

                        if st.session_state.rgb_buffer:
                            st.session_state.rgb_buffer.pop(0)

        # ====================================================
        # FACE LOST HANDLING
        # ====================================================

        if (
            not roi_found
            and
            not st.session_state.bpm_locked
        ):

            lost_duration = (
                current_time
                -
                st.session_state.last_face_time
            )

            if (
                lost_duration
                >
                FACE_LOST_RESET_SECONDS
                and
                not st.session_state.face_was_lost
            ):

                print(
                    "Face lost too long. "
                    "Signal measurement reset."
                )

                st.session_state.signal_buffer = []

                st.session_state.timestamp_buffer = []

                st.session_state.rgb_buffer = []

                st.session_state.candidate_bpms = []

                st.session_state.raw_bpm = None

                st.session_state.actual_fps = None

                st.session_state.last_bpm_time = 0.0

                st.session_state.face_was_lost = (
                    True
                )

        # ====================================================
        # ACTUAL TIMESTAMP FPS
        # ====================================================

        if not st.session_state.bpm_locked:

            st.session_state.actual_fps = (
                calculate_actual_fps(
                    st.session_state.timestamp_buffer
                )
            )

        # ====================================================
        # DRAW CAMERA INFORMATION
        # ====================================================

        sample_count = len(
            st.session_state.signal_buffer
        )

        cv2.putText(
            frame,
            (
                f"Samples: "
                f"{sample_count}/"
                f"{required_samples}"
            ),
            (25, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        actual_fps = (
            st.session_state.actual_fps
        )

        if actual_fps is not None:

            cv2.putText(
                frame,
                (
                    f"FPS: "
                    f"{actual_fps:.1f}"
                ),
                (25, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 220, 0),
                2
            )

        if green_value is not None:

            cv2.putText(
                frame,
                (
                    f"Green: "
                    f"{green_value:.2f}"
                ),
                (25, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

        # ====================================================
        # BPM ESTIMATION
        # ====================================================

        now = time.time()

        if (
            not st.session_state.bpm_locked
            and
            len(
                st.session_state.signal_buffer
            )
            >=
            required_samples
            and
            st.session_state.actual_fps
            is not None
            and
            (
                now
                -
                st.session_state.last_bpm_time
            )
            >=
            BPM_UPDATE_SECONDS
        ):

            # ================================================
            # ESTIMATE RAW BPM
            # ================================================

            try:

                estimated_bpm = (
                    estimate_bpm(
                        st.session_state.signal_buffer,
                        st.session_state.actual_fps
                    )
                )

                # Experimental CHROM comparison; green remains the live estimate.
                chrom_bpm = estimate_chrom_bpm(
                    st.session_state.rgb_buffer,
                    st.session_state.actual_fps
                )

                if chrom_bpm is not None:
                    print(
                        f"EXPERIMENTAL CHROM BPM={chrom_bpm:.1f} | "
                        f"GREEN BPM={estimated_bpm}"
                    )

            except Exception as e:

                print(
                    "estimate_bpm ERROR:",
                    repr(e)
                )

                estimated_bpm = None

            # ================================================
            # DIAGNOSTICS
            # ================================================

            arr = np.asarray(
                st.session_state.signal_buffer,
                dtype=np.float64
            )

            if estimated_bpm is None:

                st.session_state.raw_bpm = (
                    None
                )

                print(
                    "Estimator returned None | "
                    f"FPS="
                    f"{st.session_state.actual_fps:.2f} | "
                    f"Samples={len(arr)} | "
                    f"Mean={np.mean(arr):.2f} | "
                    f"STD={np.std(arr):.4f} | "
                    f"Range={np.ptp(arr):.4f}"
                )

            else:

                raw_bpm = float(
                    estimated_bpm
                )

                st.session_state.raw_bpm = (
                    raw_bpm
                )

                print(
                    f"Raw BPM={raw_bpm:.1f} | "
                    f"FPS="
                    f"{st.session_state.actual_fps:.2f} | "
                    f"Samples={len(arr)} | "
                    f"STD={np.std(arr):.4f} | "
                    f"Range={np.ptp(arr):.4f}"
                )

                # ============================================
                # ADD CANDIDATE
                # ============================================

                accepted = (
                    add_bpm_candidate(
                        raw_bpm
                    )
                )

                if accepted:

                    print(
                        "Accepted BPM | "
                        f"Candidates="
                        f"{len(st.session_state.candidate_bpms)}"
                    )

                    # ========================================
                    # CHECK LOCK
                    # ========================================

                    possible_lock = (
                        check_bpm_lock()
                    )

                    if possible_lock is not None:

                        st.session_state.locked_bpm = (
                            possible_lock
                        )

                        st.session_state.current_bpm = (
                            possible_lock
                        )

                        st.session_state.bpm_locked = (
                            True
                        )

                        # Store one final BPM measurement
                        st.session_state.all_bpm.append(
                            possible_lock
                        )

                        st.session_state.history.append(
                            {
                                "Time":
                                    time.strftime(
                                        "%H:%M:%S"
                                    ),

                                "BPM":
                                    round(
                                        possible_lock,
                                        1
                                    ),

                                "Signal Quality":
                                    f"{calculate_quality()}%",

                                "Status":
                                    (
                                        "LOW"
                                        if possible_lock < 60
                                        else
                                        "NORMAL"
                                        if possible_lock <= 100
                                        else
                                        "HIGH"
                                    )
                            }
                        )

                        print()

                        print(
                            "=" * 55
                        )

                        print(
                            "MEASUREMENT COMPLETE"
                        )

                        print(
                            "FINAL LOCKED BPM: "
                            f"{possible_lock:.1f}"
                        )

                        print(
                            "=" * 55
                        )

                        print()

            st.session_state.last_bpm_time = (
                now
            )

        # ====================================================
        # CAMERA OVERLAY - BPM STATE
        # ====================================================

        if st.session_state.bpm_locked:

            locked = (
                st.session_state.locked_bpm
            )

            cv2.putText(
                frame,
                (
                    f"BPM: "
                    f"{locked:.1f}"
                ),
                (25, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "MEASUREMENT COMPLETE",
                (25, 175),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

        elif (
            len(
                st.session_state.signal_buffer
            )
            <
            required_samples
        ):

            cv2.putText(
                frame,
                "BPM: Collecting signal...",
                (25, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

        elif len(
            st.session_state.candidate_bpms
        ) == 0:

            cv2.putText(
                frame,
                "BPM: Analyzing...",
                (25, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

        else:

            candidate_progress = min(
                len(
                    st.session_state.candidate_bpms
                ),
                LOCK_WINDOW
            )

            cv2.putText(
                frame,
                (
                    "BPM: Stabilizing "
                    f"{candidate_progress}/"
                    f"{LOCK_WINDOW}"
                ),
                (25, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

        # ====================================================
        # DISPLAY CAMERA
        # ====================================================

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        camera_box.image(
            rgb_frame,
            channels="RGB",
            width="stretch"
        )

        # ====================================================
        # CAMERA STATUS
        # ====================================================

        if st.session_state.bpm_locked:

            camera_status.markdown(
                '<div class="complete">'
                '✓ Measurement complete • '
                'BPM successfully locked'
                '</div>',
                unsafe_allow_html=True
            )

        elif roi_found:

            camera_status.markdown(
                '<div class="detected">'
                '● Forehead detected • '
                'Signal collecting'
                '</div>',
                unsafe_allow_html=True
            )

        else:

            camera_status.markdown(
                '<div class="not-detected">'
                '● Face/forehead not detected • '
                'Look directly at the camera'
                '</div>',
                unsafe_allow_html=True
            )

        # ====================================================
        # MEASUREMENT STATUS
        # ====================================================

        if st.session_state.bpm_locked:

            measurement_status_box.markdown(
                '<div class="complete">'
                '✓ MEASUREMENT COMPLETE<br>'
                'Final heart rate has been locked.'
                '</div>',
                unsafe_allow_html=True
            )

        elif len(
            st.session_state.signal_buffer
        ) < required_samples:

            measurement_status_box.markdown(
                '<div class="stabilizing">'
                'Collecting pulse signal...'
                '</div>',
                unsafe_allow_html=True
            )

        elif len(
            st.session_state.candidate_bpms
        ) < LOCK_WINDOW:

            count = len(
                st.session_state.candidate_bpms
            )

            measurement_status_box.markdown(
                (
                    '<div class="stabilizing">'
                    'Stabilizing heart rate... '
                    f'{count}/{LOCK_WINDOW}'
                    '</div>'
                ),
                unsafe_allow_html=True
            )

        # ====================================================
        # UPDATE BPM CARD
        # ====================================================

        render_bpm(
            bpm_box
        )

        update_quality()

        update_statistics()

        update_diagnostics()

        # ====================================================
        # GRAPH / HISTORY
        # ====================================================

        if (
            now
            -
            st.session_state.last_graph_time
            >=
            GRAPH_UPDATE_SECONDS
        ):

            update_graph()

            update_history()

            st.session_state.last_graph_time = (
                now
            )

        # ====================================================
        # CPU CONTROL
        # ====================================================

        time.sleep(
            0.02
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "PulseVision • Contactless rPPG Monitoring • "
    "Educational and Research Prototype"
)