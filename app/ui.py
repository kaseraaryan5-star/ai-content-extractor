import streamlit as st

# streamlit run app/ui.py ya project root se, dono tarah chale
try:
    from app.vision_utils import ask_video, describe_video
except ModuleNotFoundError:
    from vision_utils import ask_video, describe_video

st.set_page_config(page_title="YouTube Video Q&A", layout="wide")

st.title("📹 YouTube Video Q&A")
st.write("Paste a YouTube link and ask questions about the video.")

# Sidebar: video URL + ek baar analyze
with st.container():
    st.header("1. Video URL")
    video_url = st.text_input("YouTube Video URL:", placeholder="https://www.youtube.com/watch?v=...")

    if st.button("Analyze Video"):
        if video_url:
            bar = st.progress(0, text="Starting...")

            def on_progress(done, total):
                bar.progress(done / total, text=f"{done}/{total} segments processed")

            try:
                describe_video(video_url, progress=on_progress)
                bar.progress(1.0, text="Ready!")
                st.success("Done! You can now ask questions about this video.")
            except Exception as e:
                st.error(f"Error: {e}")
        else:
            st.warning("Please enter a YouTube URL first.")

    st.caption("Click Analyze first. After that, questions about this video are answered quickly.")

# Main chat interface
st.header("2. Chat with Video")
query = st.text_input("What would you like to know about the video?")

if query:
    if not video_url:
        st.warning("Please enter a YouTube URL above first.")
    else:
        st.markdown("### Answer:")
        try:
            with st.spinner("Generating answer..."):
                st.write_stream(ask_video(video_url, query))
        except Exception as e:
            st.error(f"Error: {e}")

# --- v3.0.0: Multi-Video Cross-Source Synthesis & Study-Guide Explorer ---
st.divider()
with st.expander("🎬 v3.0.0: Multi-Video Cross-Source Synthesis & Study-Guide Generator", expanded=False):
    st.caption(
        "Synthesize consensus concepts and unique timestamped citations across multiple videos, "
        "or generate a structured revision study guide."
    )
    from app.multi_video_synthesis import build_structured_study_guide, compare_video_transcripts

    if st.button("Run Cross-Video Synthesis Demo", key="v3_synth_btn"):
        sample_videos = [
            {
                "video_id": "vid_rag_101",
                "title": "Production RAG Architecture",
                "segments": [
                    {"timestamp": "01:15", "text": "Hybrid vector retrieval with Qdrant and Redis caching reduces latency."},
                    {"timestamp": "04:40", "text": "Deterministic citation verification prevents hallucinated line numbers."},
                ],
            },
            {
                "video_id": "vid_agents_202",
                "title": "Guarded LangGraph Agents",
                "segments": [
                    {"timestamp": "02:10", "text": "Redis caching and Qdrant retrieval speed up multi-agent pipelines."},
                    {"timestamp": "06:05", "text": "Prompt-injection guardrails filter untrusted external tool outputs."},
                ],
            },
        ]
        comp = compare_video_transcripts(sample_videos)
        st.subheader("Consensus Topics Across Videos")
        st.dataframe(comp["consensus_topics"], use_container_width=True)
        guide = build_structured_study_guide("AI Systems Revision Guide", sample_videos[0]["segments"])
        st.subheader("Timestamped Study Guide")
        st.json(guide)
