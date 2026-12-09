import os
import re
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
from scipy.sparse import hstack, csr_matrix

st.set_page_config(page_title="G24 Malware Family Classifier", layout="wide")

FAMILY_NAMES = {
    1: "Ramnit",
    2: "Lollipop",
    3: "Kelihos_ver3",
    4: "Vundo",
    5: "Simda",
    6: "Tracur",
    7: "Kelihos_ver1",
    8: "Obfuscator.ACY",
    9: "Gatak",
}

# Exact parser definitions from Part A / Cell 20
SECTION_RE = re.compile(r"^([.\w]+):[0-9A-Fa-f]+", re.MULTILINE)
ASM_LINE_RE = re.compile(
    r"^[.\w]+:[0-9A-Fa-f]+\s+(?:[0-9A-Fa-f]{2}\s+)*([a-z]{2,8})\b", re.MULTILINE
)

X86_OPCODES = {
    "mov", "movzx", "movsx", "movsb", "movsw", "movsd", "lea", "xchg",
    "push", "pop", "pusha", "popa", "pushad", "popad", "pushf", "popf",
    "add", "sub", "mul", "imul", "div", "idiv", "inc", "dec", "neg", "adc", "sbb",
    "and", "or", "xor", "not", "shl", "shr", "sal", "sar", "rol", "ror", "rcl", "rcr",
    "cmp", "test", "bt", "bts", "btr", "btc", "bsf", "bsr",
    "jmp", "je", "jne", "jz", "jnz", "jg", "jge", "jl", "jle",
    "ja", "jae", "jb", "jbe", "js", "jns", "jo", "jno", "jp", "jnp", "jcxz", "jecxz",
    "call", "ret", "retn", "retf", "leave", "enter", "int", "iret", "iretd",
    "nop", "hlt", "wait", "clc", "stc", "cmc", "cld", "std", "cli", "sti",
    "rep", "repe", "repz", "repne", "repnz", "stosb", "stosw", "stosd",
    "lodsb", "lodsw", "lodsd", "scasb", "scasw", "scasd", "cmpsb", "cmpsw", "cmpsd",
    "loop", "loope", "loopz", "loopne", "loopnz",
    "cbw", "cwde", "cwd", "cdq", "setz", "setnz", "sete", "setne", "setg", "setl",
    "cmovz", "cmovnz", "cmove", "cmovne", "fld", "fst", "fstp", "fadd", "fsub", "fmul", "fdiv", "fcomp"
}


def find_saved_models_dir():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(base_dir, "G24_saved_models"),
        os.path.join(base_dir, "colab_export_G24", "G24_saved_models"),
        r"C:\codes\AI Project\G24_saved_models",
        "saved_models",
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path
    raise FileNotFoundError(
        "Could not find 'saved_models' directory. Place 'saved_models' alongside G24_demo.py."
    )


@st.cache_resource
def load_artifacts():
    models_dir = find_saved_models_dir()
    with open(os.path.join(models_dir, "feature_config.json"), "r", encoding="utf-8") as f:
        numeric_cols = json.load(f)["numeric_cols"]
    tfidf = joblib.load(os.path.join(models_dir, "tfidf_vectorizer.pkl"))
    scaler = joblib.load(os.path.join(models_dir, "numeric_scaler.pkl"))
    model_m3 = tf.keras.models.load_model(os.path.join(models_dir, "model_m3.keras"))
    return numeric_cols, tfidf, scaler, model_m3


def extract_sample_features_from_content(bytes_raw: bytes, asm_raw: bytes):
    bytes_size = len(bytes_raw)
    asm_size = len(asm_raw)

    tokens = bytes_raw.decode("utf-8", errors="ignore").split()
    hex_tokens = [t for t in tokens if len(t) == 2]
    q_marks = hex_tokens.count("??")
    clean_hex = "".join("00" if t == "??" else t for t in hex_tokens)
    arr = np.frombuffer(bytes.fromhex(clean_hex), dtype=np.uint8)

    total_bytes = max(len(arr), 1)
    q_ratio = q_marks / total_bytes
    zero_ratio = float(np.sum(arr == 0)) / total_bytes
    ff_ratio = float(np.sum(arr == 255)) / total_bytes
    hist_bins = np.histogram(arr, bins=[0, 64, 128, 192, 256])[0] / total_bytes

    counts = np.bincount(arr, minlength=256)
    probs = counts[counts > 0] / total_bytes
    entropy = float(-np.sum(probs * np.log2(probs)))

    width = 256
    height = max(1, int(np.ceil(len(arr) / width)))
    padded = np.pad(arr, (0, height * width - len(arr)), constant_values=0)
    img_64 = np.array(Image.fromarray(padded.reshape((height, width))).resize((64, 64)))

    asm_text = asm_raw.decode("utf-8", errors="ignore")
    line_count = asm_text.count("\n") + 1
    sections = set(SECTION_RE.findall(asm_text))
    opcodes = [op for op in ASM_LINE_RE.findall(asm_text) if op in X86_OPCODES]

    op_count = len(opcodes)
    unique_ops = len(set(opcodes))
    branch_ratio = sum(1 for op in opcodes if op in ("call", "jmp")) / max(op_count, 1)

    numeric_feats = {
        "bytes_size": bytes_size,
        "total_bytes": len(arr),
        "q_ratio": q_ratio,
        "zero_ratio": zero_ratio,
        "ff_ratio": ff_ratio,
        "byte_entropy": entropy,
        "hist_bin0": float(hist_bins[0]),
        "hist_bin1": float(hist_bins[1]),
        "hist_bin2": float(hist_bins[2]),
        "hist_bin3": float(hist_bins[3]),
        "asm_size": asm_size,
        "asm_lines": line_count,
        "opcode_count": op_count,
        "unique_opcodes": unique_ops,
        "section_count": len(sections),
        "branch_ratio": branch_ratio,
    }
    return img_64, " ".join(opcodes), numeric_feats


st.title("Group 24 — Multimodal Malware Family Classifier (M3 Fusion)")
st.markdown(
    "Upload a malware sample's **`.bytes`** and **`.asm`** files to generate its 64×64 binary visualization, "
    "predicted family, and class probability distribution."
)

try:
    numeric_cols, tfidf, scaler, model_m3 = load_artifacts()
except Exception as e:
    st.error(f"Error loading model artifacts: {e}")
    st.stop()

col1, col2 = st.columns(2)
with col1:
    bytes_file = st.file_uploader("Upload <Id>.bytes file", type=["bytes"])
with col2:
    asm_file = st.file_uploader("Upload <Id>.asm file", type=["asm"])

if bytes_file is not None and asm_file is not None:
    bytes_id = os.path.splitext(bytes_file.name)[0]
    asm_id = os.path.splitext(asm_file.name)[0]
    if bytes_id != asm_id:
        st.warning(f"Filename mismatch: `{bytes_file.name}` vs `{asm_file.name}`. Ensure both files belong to the same sample.")

    with st.spinner("Extracting multimodal features and running M3 Fusion inference..."):
        img_64, opcode_str, num_dict = extract_sample_features_from_content(
            bytes_file.getvalue(), asm_file.getvalue()
        )

        # Transform using frozen training preprocessors
        X_num = scaler.transform(pd.DataFrame([num_dict])[numeric_cols].to_numpy(dtype="float32"))
        X_txt = tfidf.transform([opcode_str])
        X_dense = hstack([X_txt, csr_matrix(X_num)]).toarray().astype("float32")
        X_img = (img_64.astype("float32") / 255.0)[np.newaxis, ..., np.newaxis]

        probs = model_m3.predict([X_dense, X_img], verbose=0)[0]
        pred_class = int(np.argmax(probs)) + 1
        pred_family = FAMILY_NAMES[pred_class]
        confidence = float(probs[pred_class - 1])

    st.divider()
    res_col1, res_col2 = st.columns([1, 2])

    with res_col1:
        st.subheader("Generated 64×64 Grayscale Image")
        st.image(img_64, caption=f"Sample: {bytes_id} (64×64, row width=256)", width=260, clamp=True)

    with res_col2:
        st.subheader("Prediction Result")
        st.success(f"**Predicted Class:** `{pred_class}` — **{pred_family}** (Confidence: `{confidence:.2%}`)")

        prob_df = pd.DataFrame({
            "Class": list(range(1, 10)),
            "Family Name": [FAMILY_NAMES[c] for c in range(1, 10)],
            "Probability": [float(p) for p in probs],
        })
        st.dataframe(
            prob_df.style.format({"Probability": "{:.6f}"}),
            use_container_width=True,
            hide_index=True,
        )
        st.bar_chart(prob_df.set_index("Family Name")["Probability"])

        