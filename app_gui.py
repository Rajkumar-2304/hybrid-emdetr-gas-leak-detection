import os
import sys
import glob
import json
import time
import tempfile
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

# Setup paths
APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from HybridEMDETR.gui_engine import HybridEMDETRInferenceEngine

# Page configuration
st.set_page_config(
    page_title="HybridEMDETR - Infrared Gas Leak Detection GUI",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling for Industrial Gas Inspection
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1e293b 0%, #0f172a 100%);
        padding: 18px 24px;
        border-radius: 10px;
        border-left: 6px solid #e11d48;
        margin-bottom: 20px;
    }
    .main-title {
        color: #f8fafc;
        font-size: 26px;
        font-weight: 700;
        margin: 0;
        padding: 0;
    }
    .sub-title {
        color: #94a3b8;
        font-size: 14px;
        margin-top: 4px;
    }
    .status-badge-ok {
        background-color: #064e3b;
        color: #6ee7b7;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 13px;
        font-weight: 600;
        display: inline-block;
    }
    .status-badge-alert {
        background-color: #7f1d1d;
        color: #fca5a5;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 13px;
        font-weight: 600;
        display: inline-block;
    }
    .metric-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 12px 16px;
        text-align: center;
    }
    .metric-value {
        font-size: 22px;
        font-weight: bold;
        color: #38bdf8;
    }
    .metric-label {
        font-size: 12px;
        color: #94a3b8;
        text-transform: uppercase;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_engine():
    """Cache the model engine across interactions."""
    config_path = os.path.join(APP_DIR, "HybridEMDETR", "configs", "config.yaml")
    ckpt_path = os.path.join(APP_DIR, "HybridEMDETR", "checkpoints", "checkpoint_last.pth")
    return HybridEMDETRInferenceEngine(config_path=config_path, checkpoint_path=ckpt_path)


@st.cache_data
def load_test_annotations():
    """Cache test annotations for Ground Truth explorer."""
    ann_file = os.path.join(APP_DIR, "IIGDataset", "coco", "annotations", "all_test.json")
    if os.path.exists(ann_file):
        with open(ann_file, "r") as f:
            data = json.load(f)
        return data
    return None


# Initialize Engine
try:
    engine = load_engine()
    model_loaded = True
except Exception as e:
    st.error(f"Failed to load HybridEMDETR model: {str(e)}")
    model_loaded = False


# ── Top Banner ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <div class="main-title">🔥 HybridEMDETR: Real-Time Infrared Gas Leak Detection System</div>
    <div class="sub-title">
        Physics-Guided Weak Signal Attention (LCNR) • Hex-DWSP Receptive Expansion • SCASM Adaptive Suppression
    </div>
</div>
""", unsafe_allow_html=True)


# ── Sidebar Controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ System Configuration")

    if model_loaded:
        st.markdown(f'<span class="status-badge-ok">● Online ({engine.device.type.upper()})</span>', unsafe_allow_html=True)
        st.caption(f"Checkpoint: Epoch {engine.trained_epoch} (300 Epochs Trained)")
    else:
        st.markdown('<span class="status-badge-alert">● Model Error</span>', unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("🎯 Detection Thresholds")
    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.01,
        max_value=0.99,
        value=0.15,
        step=0.01,
        help="Minimum confidence score required to detect a gas plume."
    )
    nms_threshold = st.slider(
        "NMS IoU Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
        help="Intersection-over-Union threshold for non-maximum suppression of duplicate queries."
    )

    st.markdown("---")
    st.subheader("🌈 Physics LCNR Attention")
    show_heatmap = st.checkbox("Overlay LCNR Heatmap", value=True)
    heatmap_alpha = st.slider("Heatmap Opacity", min_value=0.1, max_value=0.9, value=0.45, step=0.05)
    colormap_choice = st.selectbox("Colormap", ["JET", "INFERNO", "MAGMA", "VIRIDIS", "HOT"], index=0)

    cm_dict = {
        "JET": cv2.COLORMAP_JET,
        "INFERNO": cv2.COLORMAP_INFERNO,
        "MAGMA": cv2.COLORMAP_MAGMA,
        "VIRIDIS": cv2.COLORMAP_VIRIDIS,
        "HOT": cv2.COLORMAP_HOT,
    }
    selected_colormap = cm_dict[colormap_choice]

    st.markdown("---")
    st.caption("Industrial Gas Leak Detection GUI • Antigravity AI Engine")


# ── Main Tabs ─────────────────────────────────────────────────────────────────
tab_img, tab_vid, tab_dataset, tab_bench = st.tabs([
    "📸 Single Image Inspection",
    "🎥 Infrared Video Tracking",
    "📊 Test Dataset Explorer",
    "📈 Benchmarks & Analytics"
])


# ═════════════════════════════════════════════════════════════════════════════
# TAB 1: Single Image Inspection
# ═════════════════════════════════════════════════════════════════════════════
with tab_img:
    st.subheader("Infrared Image Gas Leak Inspection")

    col_src, col_preset = st.columns([1, 2])
    with col_src:
        img_source_mode = st.radio("Image Source", ["Select Sample from Dataset", "Upload Custom Image"], horizontal=True)

    selected_img_path = None
    input_bgr = None

    if img_source_mode == "Select Sample from Dataset":
        with col_preset:
            dataset_categories = {
                "Oil Pump Seal (Bengyoufeng)": os.path.join(APP_DIR, "IIGDataset", "coco", "bengyoufeng", "byf1"),
                "Gas Station (Jiayouzhan)": os.path.join(APP_DIR, "IIGDataset", "coco", "jiayouzhan"),
                "Ventilation Port (Guantongfengkou)": os.path.join(APP_DIR, "IIGDataset", "coco", "guantongfengkou"),
                "Open Chimney Plume (Lutianyanchong)": os.path.join(APP_DIR, "IIGDataset", "coco", "lutianyanchong"),
            }

            category = st.selectbox("Industrial Scenario", list(dataset_categories.keys()))
            cat_dir = dataset_categories[category]

            # Find images in folder
            all_imgs = []
            if os.path.exists(cat_dir):
                for root, _, files in os.walk(cat_dir):
                    for f in files:
                        if f.lower().endswith((".jpg", ".png", ".bmp")):
                            all_imgs.append(os.path.join(root, f))

            all_imgs = sorted(all_imgs)
            if all_imgs:
                # Provide a slider to scrub through images
                sample_idx = st.slider(f"Sample Image Index ({len(all_imgs)} available)", 0, len(all_imgs) - 1, min(100, len(all_imgs)-1))
                selected_img_path = all_imgs[sample_idx]
                st.caption(f"File: `{os.path.basename(selected_img_path)}`")
                input_bgr = cv2.imread(selected_img_path)
            else:
                st.warning(f"No sample images found in {cat_dir}")
    else:
        uploaded_file = st.file_uploader("Upload Infrared Image (Grayscale / BGR)", type=["jpg", "jpeg", "png", "bmp", "tif"])
        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            input_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if input_bgr is not None and model_loaded:
        # Run Prediction
        pred_res = engine.predict(
            input_bgr,
            conf_threshold=conf_threshold,
            nms_threshold=nms_threshold
        )

        rendered = engine.render_visualizations(
            input_bgr,
            pred_res,
            show_boxes=True,
            show_heatmap=show_heatmap,
            heatmap_alpha=heatmap_alpha,
            colormap=selected_colormap
        )

        detections = pred_res["detections"]
        num_leaks = len(detections)

        # Alarm banner
        st.markdown("---")
        if num_leaks > 0:
            max_conf = max(d["score"] for d in detections) * 100.0
            st.markdown(
                f'<div class="status-badge-alert" style="font-size:16px; padding:10px 16px; margin-bottom:12px;">'
                f'⚠️ ALERT: Gas Leak Detected! &nbsp;|&nbsp; Plumes: {num_leaks} &nbsp;|&nbsp; Peak Confidence: {max_conf:.1f}%'
                f'</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="status-badge-ok" style="font-size:16px; padding:10px 16px; margin-bottom:12px;">'
                f'✅ NORMAL: No Gas Leak Plumes Detected Above {conf_threshold:.2f} Threshold'
                f'</div>',
                unsafe_allow_html=True
            )

        # Metric summary cards
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{num_leaks}</div><div class="metric-label">Detected Plumes</div></div>', unsafe_allow_html=True)
        with m2:
            max_score = f"{max([d['score'] for d in detections]):.2f}" if num_leaks > 0 else "0.00"
            st.markdown(f'<div class="metric-card"><div class="metric-value">{max_score}</div><div class="metric-label">Max Confidence</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{pred_res["latency_ms"]:.1f} ms</div><div class="metric-label">Inference Latency</div></div>', unsafe_allow_html=True)
        with m4:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{pred_res["fps"]:.1f}</div><div class="metric-label">Frame Rate (FPS)</div></div>', unsafe_allow_html=True)

        st.markdown("### Visual Inspection Views")
        v1, v2, v3 = st.columns(3)

        with v1:
            st.caption("Raw Infrared Frame")
            st.image(cv2.cvtColor(input_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

        with v2:
            st.caption(f"HybridEMDETR Detection (Boxes + Tags)")
            # Boxes only without heatmap overlay for pure detection view
            clean_box_vis = engine.render_visualizations(
                input_bgr, pred_res, show_boxes=True, show_heatmap=False
            )["annotated"]
            st.image(cv2.cvtColor(clean_box_vis, cv2.COLOR_BGR2RGB), use_container_width=True)

        with v3:
            st.caption(f"LCNR Weak Signal Heatmap ({colormap_choice})")
            if rendered["heatmap"] is not None:
                st.image(cv2.cvtColor(rendered["heatmap"], cv2.COLOR_BGR2RGB), use_container_width=True)
            else:
                st.info("Heatmap not available")

        # Overlay View
        if show_heatmap:
            st.markdown("#### Blended Detection Overlay (IR + Heatmap + Plume Box)")
            st.image(cv2.cvtColor(rendered["annotated"], cv2.COLOR_BGR2RGB), use_container_width=True)

        # Detection Details Table
        if num_leaks > 0:
            st.markdown("### 📋 Plume Quantitative Analysis")
            table_data = []
            for i, det in enumerate(detections, 1):
                x1, y1, x2, y2 = det["bbox"]
                table_data.append({
                    "Plume ID": f"#{i}",
                    "Confidence": f"{det['score'] * 100.0:.2f}%",
                    "Bounding Box [x1, y1, x2, y2]": f"[{x1}, {y1}, {x2}, {y2}]",
                    "Plume Area (px)": f"{det['area_px']:.1f}",
                    "Frame Coverage": f"{det['area_pct']:.2f}%",
                })
            st.dataframe(pd.DataFrame(table_data), use_container_width=True)

            # Download buttons
            d1, d2 = st.columns(2)
            with d1:
                is_success, buffer = cv2.imencode(".png", rendered["annotated"])
                if is_success:
                    st.download_button(
                        label="💾 Download Annotated Inspection Image",
                        data=buffer.tobytes(),
                        file_name="hybrid_emdetr_leak_annotated.png",
                        mime="image/png"
                    )
            with d2:
                json_report = json.dumps(pred_res["detections"], indent=2)
                st.download_button(
                    label="📄 Download Detection JSON Report",
                    data=json_report,
                    file_name="hybrid_emdetr_report.json",
                    mime="application/json"
                )


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2: Video Leak Tracking
# ═════════════════════════════════════════════════════════════════════════════
with tab_vid:
    st.subheader("Infrared Video Continuous Leak Tracking")

    vid_col1, vid_col2 = st.columns([1, 2])
    with vid_col1:
        vid_source = st.radio("Video Source", ["Sample Video from IOD/IIG", "Upload Custom Video"], horizontal=True)

    selected_video_path = None
    if vid_source == "Sample Video from IOD/IIG":
        video_dir = os.path.join(APP_DIR, "IIGDataset", "video")
        sample_videos = {}
        if os.path.exists(video_dir):
            for vf in sorted(os.listdir(video_dir)):
                if vf.lower().endswith((".mp4", ".avi")):
                    sample_videos[vf] = os.path.join(video_dir, vf)

        with vid_col2:
            if sample_videos:
                chosen_vname = st.selectbox("Select Sample IR Leak Video", list(sample_videos.keys()))
                selected_video_path = sample_videos[chosen_vname]
                st.caption(f"Selected: `{selected_video_path}`")
            else:
                st.warning("No sample videos found in IIGDataset/video")
    else:
        uploaded_vid = st.file_uploader("Upload Infrared Video (MP4 / AVI)", type=["mp4", "avi"])
        if uploaded_vid is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_vid.read())
            selected_video_path = tfile.name

    if selected_video_path and os.path.exists(selected_video_path):
        cap = cv2.VideoCapture(selected_video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        orig_fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        st.info(f"Video Loaded: **{os.path.basename(selected_video_path)}** | Total Frames: **{total_frames}** | Native FPS: **{orig_fps:.1f}**")

        c_opt1, c_opt2, c_opt3 = st.columns(3)
        with c_opt1:
            frame_stride = st.number_input("Frame Stride (Skip frames)", min_value=1, max_value=10, value=2)
        with c_opt2:
            max_frames = st.number_input("Max Frames to Process", min_value=10, max_value=max(10, total_frames), value=min(120, total_frames))
        with c_opt3:
            overlay_heat_vid = st.checkbox("Overlay LCNR Heatmap in Video", value=False)

        run_vid_button = st.button("🚀 Start Continuous Video Leak Tracking")

        if run_vid_button:
            st.markdown("### Real-Time Continuous Tracking Stream")
            stream_placeholder = st.empty()
            metric_placeholder = st.empty()
            progress_bar = st.progress(0.0)

            history_frames = []
            history_confidences = []
            history_leak_count = []

            generator = engine.process_video_stream(
                selected_video_path,
                conf_threshold=conf_threshold,
                nms_threshold=nms_threshold,
                frame_stride=frame_stride,
                show_heatmap=overlay_heat_vid,
            )

            processed_count = 0
            start_total_t = time.perf_counter()

            for frame_idx, annotated_frame, pred in generator:
                processed_count += 1
                progress = min(1.0, float(frame_idx) / max(1, max_frames))
                progress_bar.progress(progress)

                # Record temporal metrics
                dets = pred["detections"]
                top_conf = max([d["score"] for d in dets]) if len(dets) > 0 else 0.0
                history_frames.append(frame_idx)
                history_confidences.append(top_conf)
                history_leak_count.append(len(dets))

                # Render current frame
                rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                stream_placeholder.image(rgb_frame, use_container_width=True)

                elapsed = time.perf_counter() - start_total_t
                curr_fps = processed_count / max(1e-4, elapsed)

                status_text = "⚠️ LEAK ACTIVE" if len(dets) > 0 else "✅ CLEAR"
                metric_placeholder.markdown(
                    f"**Frame:** `{frame_idx}/{total_frames}` &nbsp;|&nbsp; "
                    f"**Status:** `{status_text}` &nbsp;|&nbsp; "
                    f"**Plumes:** `{len(dets)}` &nbsp;|&nbsp; "
                    f"**Top Conf:** `{top_conf * 100.0:.1f}%` &nbsp;|&nbsp; "
                    f"**Processing FPS:** `{curr_fps:.1f}`"
                )

                if frame_idx >= max_frames:
                    break

            st.success(f"Video tracking complete! Processed {processed_count} frames.")

            # Temporal leak activity chart
            st.markdown("### 📈 Temporal Leak Activity Profile")
            chart_df = pd.DataFrame({
                "Frame": history_frames,
                "Gas Leak Confidence": history_confidences,
                "Plume Count": history_leak_count,
            }).set_index("Frame")
            st.line_chart(chart_df)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 3: Test Dataset Explorer & Ground Truth Comparison
# ═════════════════════════════════════════════════════════════════════════════
with tab_dataset:
    st.subheader("COCO Test Dataset Explorer with Ground Truth Verification")
    st.caption("Inspect how HybridEMDETR performs against annotated Ground Truth on the 1,077 test images.")

    test_ann = load_test_annotations()
    if test_ann is not None:
        images_info = test_ann.get("images", [])
        ann_list = test_ann.get("annotations", [])

        # Build mapping
        img_id_to_anns = {}
        for a in ann_list:
            img_id_to_anns.setdefault(a["image_id"], []).append(a)

        col_nav1, col_nav2 = st.columns([3, 1])
        with col_nav1:
            img_cursor = st.slider("Select Test Image Index (from 1,077 images)", 0, len(images_info) - 1, 0)
        with col_nav2:
            st.metric("Total Test Images", len(images_info))

        cur_img_info = images_info[img_cursor]
        cur_img_id = cur_img_info["id"]
        rel_path = cur_img_info["file_name"].replace("hongwai/", "").replace("hongwai\\", "")
        full_img_path = os.path.join(APP_DIR, "IIGDataset", "coco", rel_path)

        if not os.path.exists(full_img_path):
            full_img_path = os.path.join(APP_DIR, "IIGDataset", "coco", cur_img_info["file_name"])

        gt_boxes = img_id_to_anns.get(cur_img_id, [])

        st.caption(f"Image ID: `{cur_img_id}` | File: `{cur_img_info['file_name']}` | Ground Truth Boxes: `{len(gt_boxes)}`")

        if os.path.exists(full_img_path):
            test_img_bgr = cv2.imread(full_img_path)
            if test_img_bgr is not None:
                # Run prediction
                pred = engine.predict(test_img_bgr, conf_threshold=conf_threshold, nms_threshold=nms_threshold)

                # 1. Ground truth image
                gt_vis = test_img_bgr.copy()
                for gt in gt_boxes:
                    gx, gy, gw, gh = [int(v) for v in gt["bbox"]]
                    cv2.rectangle(gt_vis, (gx, gy), (gx + gw, gy + gh), (0, 255, 0), 2)
                    cv2.putText(gt_vis, "GT: Gas Plume", (gx, max(15, gy - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

                # 2. Predicted image
                pred_vis = test_img_bgr.copy()
                for det in pred["detections"]:
                    px1, py1, px2, py2 = [int(v) for v in det["bbox"]]
                    score = det["score"]
                    cv2.rectangle(pred_vis, (px1, py1), (px2, py2), (0, 165, 255), 2)
                    cv2.putText(pred_vis, f"Pred: {score:.2f}", (px1, max(15, py1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)

                # Side by side display
                c_gt, c_pred, c_heat = st.columns(3)
                with c_gt:
                    st.caption("🟢 Ground Truth Annotation")
                    st.image(cv2.cvtColor(gt_vis, cv2.COLOR_BGR2RGB), use_container_width=True)
                with c_pred:
                    st.caption("🟠 HybridEMDETR Prediction")
                    st.image(cv2.cvtColor(pred_vis, cv2.COLOR_BGR2RGB), use_container_width=True)
                with c_heat:
                    st.caption("🔥 LCNR Attention Heatmap")
                    rendered_t = engine.render_visualizations(test_img_bgr, pred, show_boxes=False, show_heatmap=True, colormap=selected_colormap)
                    st.image(cv2.cvtColor(rendered_t["annotated"], cv2.COLOR_BGR2RGB), use_container_width=True)

                # Quantitative verification
                st.markdown("#### Comparison Summary")
                st.write(f"- **Ground Truth Objects:** {len(gt_boxes)}")
                st.write(f"- **Model Detections:** {len(pred['detections'])}")
                st.write(f"- **Inference Speed:** {pred['latency_ms']:.1f} ms ({pred['fps']:.1f} FPS)")
        else:
            st.error(f"Image not found at path: {full_img_path}")
    else:
        st.warning("Test annotations file not found.")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 4: Benchmarks & Analytics
# ═════════════════════════════════════════════════════════════════════════════
with tab_bench:
    st.subheader("Model Performance Benchmarks & Physics-Guided Stratification")

    st.markdown("""
    The **HybridEMDETR** architecture introduces several key novelties tailored specifically for infrared gas leak detection:
    - **Hex-DWSP (Hexagonal Depthwise Separable Pooling):** Expands receptive field across multi-directional gas plume dispersion patterns.
    - **LCNR-Guided Attention Head:** Explicitly constrains attention using Local Contrast-to-Noise Ratio (LCNR) physics modeling.
    - **SCASM (Spatially Constrained Adaptive Suppression Module):** Suppresses high-contrast background clutter (e.g. heated metal pipes).
    - **UMFF (Unified Multiscale Feature Fusion):** Reconstructs subtle boundary details of transparent gas plumes.
    - **Foreground-Aware Query Seeding:** Accelerates convergence by initializing DETR object queries from LCNR weak-signal priors.
    """)

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        st.metric("COCO Overall AP", "0.1479")
    with b2:
        st.metric("AP50 (Gas Plume)", "0.4693", "+24.2% vs Base")
    with b3:
        st.metric("AP75", "0.0437")
    with b4:
        st.metric("AP Large (Plumes)", "0.2358")

    st.markdown("---")
    st.markdown("### Published Evaluation Curves & Plots")

    plot_dir = os.path.join(APP_DIR, "HybridEMDETR", "outputs", "plots")

    p1, p2 = st.columns(2)
    with p1:
        bm_chart = os.path.join(plot_dir, "comparative_benchmark_barchart.png")
        if os.path.exists(bm_chart):
            st.caption("📊 Comparative Benchmark vs Baseline DETR Models")
            st.image(bm_chart, use_container_width=True)

        train_chart = os.path.join(plot_dir, "training_progression_curve.png")
        if os.path.exists(train_chart):
            st.caption("📉 300-Epoch Training & Convergence Curve")
            st.image(train_chart, use_container_width=True)

    with p2:
        lcnr_chart = os.path.join(plot_dir, "lcnr_stratified_tertiles.png")
        if os.path.exists(lcnr_chart):
            st.caption("🔬 Physics-Guided LCNR Tertiles Performance Stratification")
            st.image(lcnr_chart, use_container_width=True)

        montage_chart = os.path.join(plot_dir, "model_predictions_montage.png")
        if os.path.exists(montage_chart):
            st.caption("🖼️ Multi-Scenario Prediction Montage")
            st.image(montage_chart, use_container_width=True)
