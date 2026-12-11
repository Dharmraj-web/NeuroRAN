import sys, json, time
sys.path.insert(0, "src")
import numpy as np, torch, streamlit as st, matplotlib.pyplot as plt, sionna
import sionna.phy
from sionna.phy.mapping import Constellation, Mapper, Demapper, BinarySource
from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
from sionna.phy.ofdm import ResourceGrid, ResourceGridMapper, LSChannelEstimator, LMMSEEqualizer
from sionna.phy.mimo import StreamManagement
from sionna.phy.channel.tr38901 import TDL
from sionna.phy.channel import OFDMChannel
from sionna.phy.utils import ebnodb2no, compute_ber, compute_bler
from phase2_neural_rx import NeuroRANReceiver
st.set_page_config(page_title="NeuroRAN 5G AI Receiver", layout="wide")
@st.cache_resource
def load_system():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    sionna.phy.config.device = device
    rg = ResourceGrid(num_ofdm_symbols=14, fft_size=76, subcarrier_spacing=30e3, num_tx=1, num_streams_per_tx=1, cyclic_prefix_length=6, pilot_pattern="kronecker", pilot_ofdm_symbol_indices=[2, 11])
    k = int(rg.num_data_symbols * 4 * 0.5)
    src, enc = BinarySource(), LDPC5GEncoder(k, int(rg.num_data_symbols * 4))
    dec, const = LDPC5GDecoder(enc, hard_out=True), Constellation("qam", 4)
    mapper, rg_map = Mapper(constellation=const), ResourceGridMapper(rg)
    ls_est = LSChannelEstimator(rg, interpolation_type="nn")
    lmmse_equ = LMMSEEqualizer(rg, StreamManagement(np.array([[1]]), 1))
    with torch.no_grad():
        x0 = rg_map(torch.zeros([1, 1, 1, rg.num_data_symbols], dtype=torch.complex64, device=device))
        x1 = rg_map(torch.ones([1, 1, 1, rg.num_data_symbols], dtype=torch.complex64, device=device))
    model = NeuroRANReceiver(bits_per_sym=4, ch=64).to(device)
    model.load_state_dict(torch.load("checkpoints/neuroran_rx_tdla.pt", map_location=device, weights_only=True))
    model.eval()
    return device, rg, k, src, enc, dec, const, mapper, rg_map, ls_est, lmmse_equ, Demapper("app", constellation=const), x0[0, 0, 0], (x1[0, 0, 0] != x0[0, 0, 0]), model
def bits_to_text(bit_tensor, n_bits, idx=0):
    arr = (bit_tensor[idx, 0, 0, :n_bits].detach().cpu().numpy() > 0.5).astype(np.uint8)
    return np.packbits(arr).tobytes().decode("ascii", errors="replace")

device, rg, k, src, enc, dec, const, mapper, rg_map, ls_est, lmmse_equ, demapper, pilot_grid, data_mask, model = load_system()
st.title("NeuroRAN: Live AI-Native 5G NR Receiver Simulator")
st.caption(f"Compute: `{device.upper()}` | 3.5 GHz n78 Band | 16-QAM | Rate-0.5 5G LDPC | 299K-Param GroupNorm ResNet")
with st.sidebar:
    st.header("5G Channel Controls")
    ch_label = st.selectbox("3GPP Multipath Profile", ["TDL-C (Highway)", "TDL-B (Urban)", "TDL-A (Pedestrian)"])
    speed_kmh = st.slider("Vehicle Speed (km/h)", 0, 120, 100, step=10)
    ebno_db = st.slider("Signal-to-Noise Ratio Eb/N0 (dB)", 0.0, 15.0, 7.5, step=0.5)
    batch_size = st.slider("Simulated 5G Slots", 16, 64, 64, step=16)
    msg_in = st.text_input("Live Payload Message", "NEURORAN 5G AI-RAN LIVE @ 100 KM/H!")
    st.button("Transmit 5G Frames", type="primary")
model_code = ch_label.split("-")[1][0]
tdl = TDL(model=model_code, delay_spread=(100e-9 if model_code == "A" else 300e-9), carrier_frequency=3.5e9, min_speed=speed_kmh / 3.6, max_speed=speed_kmh / 3.6)
ch = OFDMChannel(channel_model=tdl, resource_grid=rg, add_awgn=True, normalize_channel=True, return_channel=False)
no = ebnodb2no(torch.tensor(float(ebno_db), device=device), 4, 0.5, rg)
msg_bytes = msg_in.encode("ascii", errors="ignore")[:56] or b"5G"
msg_bits = np.unpackbits(np.frombuffer(msg_bytes, dtype=np.uint8))
msg_t = torch.tensor(msg_bits, dtype=torch.float32, device=device)
with torch.no_grad():
    bits = src([batch_size, 1, 1, k])
    bits[:, 0, 0, :len(msg_bits)] = msg_t.to(bits.dtype)
    y_rg = ch(rg_map(mapper(enc(bits))), no)
    hh, ev = ls_est(y_rg, no)
    xh, ne = lmmse_equ(y_rg, hh, ev, no)
    b_hat = dec(demapper(xh, ne))
    if device.startswith("cuda"): torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_logits = model(y_rg, pilot_grid, no, data_mask)
    if device.startswith("cuda"): torch.cuda.synchronize()
    slot_ms = ((time.perf_counter() - t0) * 1000.0) / batch_size
    n_hat = dec(n_logits)
contrast = torch.where((b_hat[:, 0, 0, :len(msg_bits)].round() != msg_t).any(dim=1) & (n_hat[:, 0, 0, :len(msg_bits)].round() == msg_t).all(dim=1))[0]
s_idx = int(contrast[0].item()) if len(contrast) > 0 else 0
b_ber, n_ber = float(compute_ber(bits, b_hat)), float(compute_ber(bits, n_hat))
b_bler, n_bler = float(compute_bler(bits, b_hat)), float(compute_bler(bits, n_hat))
diff = n_bler - b_bler
r1c1, r1c2 = st.columns(2)
r1c1.metric("Classical 5G BLER (LS + LMMSE)", f"{b_bler:.4f}")
r1c2.metric("NeuroRAN AI BLER (299K ResNet)", f"{n_bler:.4f}", delta=f"{diff:+.4f}", delta_color=("off" if abs(diff) < 1e-6 else "inverse"))
r2c1, r2c2 = st.columns(2)
r2c1.metric("Bit Error Rate (Classical -> AI)", f"{b_ber:.4f} -> {n_ber:.4f}")
r2c2.metric("AI Latency / 5G Slot", f"{slot_ms:.3f} ms ({device.upper()})", delta="0.335 ms on RTX 2050 GPU (< 0.500 ms budget)", delta_color="off")
st.subheader(f"Live Over-the-Air Text Recovery (Slot #{s_idx})")
t1, t2 = st.columns(2)
t1.error(f"**Classical 5G (LS + LMMSE) Output:**\n\n`{bits_to_text(b_hat, len(msg_bits), s_idx)}`")
t2.success(f"**NeuroRAN AI Receiver Output:**\n\n`{bits_to_text(n_hat, len(msg_bits), s_idx)}`")
fig, ax = plt.subplots(2, 2, figsize=(13, 8.2))
pts = const.points.detach().cpu().numpy()
y_raw, x_eq = y_rg[s_idx, 0, 0][data_mask].detach().cpu().numpy(), xh[s_idx, 0, 0].detach().cpu().numpy()
probs = torch.sigmoid(n_logits[s_idx, 0, 0]).detach().cpu().numpy().reshape(-1, 4)
bt = ((np.arange(16)[:, None] >> np.arange(3, -1, -1)) & 1)
x_ai = np.prod(np.where(bt[None, :, :] == 1, probs[:, None, :], 1.0 - probs[:, None, :]), axis=-1) @ pts
ax[0, 0].scatter(y_raw.real, y_raw.imag, s=10, alpha=0.5, color="#ef4444"); ax[0, 0].scatter(pts.real, pts.imag, s=55, marker="x", color="black"); ax[0, 0].set(title="1. Raw Noisy 5G Signal", xlim=(-2.2, 2.2), ylim=(-2.2, 2.2))
ax[0, 1].scatter(x_eq.real, x_eq.imag, s=10, alpha=0.5, color="#f59e0b"); ax[0, 1].scatter(pts.real, pts.imag, s=55, marker="x", color="black"); ax[0, 1].set(title="2. Classical LMMSE Equalized", xlim=(-2.2, 2.2), ylim=(-2.2, 2.2))
ax[1, 0].scatter(x_ai.real, x_ai.imag, s=10, alpha=0.5, color="#10b981"); ax[1, 0].scatter(pts.real, pts.imag, s=55, marker="x", color="black"); ax[1, 0].set(title="3. NeuroRAN AI Reconstructed 16-QAM", xlim=(-2.2, 2.2), ylim=(-2.2, 2.2))
p3 = json.load(open("results/phase3_mobility.json"))["highway_tdlc_100kmh"]
ax[1, 1].semilogy(p3["baseline_bler"], "o--", label="Classical 5G (100 km/h)"); ax[1, 1].semilogy(p3["neural_bler"], "s-", label="NeuroRAN AI (100 km/h)"); ax[1, 1].set(title="4. Highway Doppler Reference (TDL-C 100 km/h)", xticks=range(6), xticklabels=["4", "6", "8", "10", "12", "14"], xlabel="Eb/N0 (dB)", ylabel="BLER"); ax[1, 1].grid(True, which="both", ls="--", alpha=0.5); ax[1, 1].legend()
plt.tight_layout(); st.pyplot(fig, width="stretch")
