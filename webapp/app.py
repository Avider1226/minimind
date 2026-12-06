import os
import sys
import tempfile
from pathlib import Path
from threading import Thread

import streamlit as st
import torch
from transformers import AutoTokenizer, TextIteratorStreamer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402

LOCAL_MODEL = ROOT / "out" / "full_sft_768.pth"
MODEL_URL = os.getenv("MINIMIND_MODEL_URL", "")
try:
    MODEL_URL = st.secrets.get("MINIMIND_MODEL_URL", MODEL_URL)
except Exception:
    # Local runs may not have a Streamlit secrets file.
    pass
TOKENIZER_DIR = ROOT / "model"

st.set_page_config(page_title="MiniMind · 在线体验", page_icon="🧠", layout="centered")
st.markdown("<style>.block-container{max-width:820px;padding-top:2rem}[data-testid='stChatMessage']{border-radius:14px}</style>", unsafe_allow_html=True)


def get_model_path():
    if LOCAL_MODEL.exists():
        return LOCAL_MODEL
    if not MODEL_URL:
        raise FileNotFoundError("找不到模型。部署时请设置 MINIMIND_MODEL_URL。")
    cache_dir = Path(tempfile.gettempdir()) / "minimind-model"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_path = cache_dir / "full_sft_768.pth"
    if not model_path.exists():
        import requests
        with requests.get(MODEL_URL, stream=True, timeout=(20, 600)) as response:
            response.raise_for_status()
            with model_path.open("wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
    return model_path


@st.cache_resource(show_spinner="正在加载模型，首次加载需要一些时间……")
def load_model():
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    config = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False, flash_attn=False)
    model = MiniMindForCausalLM(config)
    model.load_state_dict(torch.load(get_model_path(), map_location="cpu", weights_only=True), strict=True)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
    return model, tokenizer


st.title("🧠 MiniMind 在线体验")
st.caption("由 3070 Ti 从头预训练并经过 SFT 微调的 64M 参数模型。回答可能有误，请核实重要信息。")
with st.sidebar:
    st.subheader("生成设置")
    temperature = st.slider("温度", 0.1, 1.2, 0.7, 0.1)
    max_new_tokens = st.slider("最大生成长度", 32, 512, 256, 32)
    if st.button("清空对话", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.markdown("---")
    st.markdown("[GitHub 源码](https://github.com/Avider1226/minimind)")

if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("给 MiniMind 发送消息")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        response_box = st.empty()
        try:
            model, tokenizer = load_model()
            history = [{"role": "system", "content": "你是 MiniMind，一个乐于助人的中文 AI 助手。请尽量准确、简洁地回答。"}]
            history.extend(st.session_state.messages[-9:])
            text = tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(text, return_tensors="pt")
            streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
            generation = {
                "input_ids": inputs["input_ids"], "attention_mask": inputs["attention_mask"],
                "max_new_tokens": max_new_tokens, "do_sample": True,
                "temperature": temperature, "top_p": 0.9, "repetition_penalty": 1.08,
                "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id,
                "streamer": streamer,
            }
            Thread(target=model.generate, kwargs=generation, daemon=True).start()
            answer = ""
            for part in streamer:
                answer += part
                response_box.markdown(answer + "▌")
            response_box.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
        except Exception as exc:
            response_box.error(f"模型暂时无法回答：{exc}")

st.markdown("<div style='text-align:center;color:#888;font-size:.82rem;margin-top:2rem'>MiniMind 是学习与研究项目，不应用于高风险决策。</div>", unsafe_allow_html=True)
