import json, time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sionna
from sionna.phy.mapping import Constellation, Mapper, Demapper, BinarySource
from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
from sionna.phy.ofdm import ResourceGrid, ResourceGridMapper, LSChannelEstimator, LMMSEEqualizer
from sionna.phy.mimo import StreamManagement
from sionna.phy.channel.tr38901 import TDL
from sionna.phy.channel import OFDMChannel
from sionna.phy.utils import ebnodb2no, compute_ber, compute_bler
from phase2_neural_rx import NeuroRANReceiver


def eval_channel(tdl_model, speed_mps, label, rg, model, pilot_grid, data_mask, k, enc, dec, mapper, rg_map, src, const, ebno_dbs, device):
    bps, coderate, batch_size, num_batches = 4, 0.5, 64, 20
    tdl = TDL(model=tdl_model, delay_spread=300e-9, carrier_frequency=3.5e9, min_speed=speed_mps, max_speed=speed_mps)
    ch = OFDMChannel(channel_model=tdl, resource_grid=rg, add_awgn=True, normalize_channel=True, return_channel=False)
    ls_est = LSChannelEstimator(rg, interpolation_type="nn")
    lmmse_equ = LMMSEEqualizer(rg, StreamManagement(np.array([[1]]), 1))
    demapper = Demapper("app", constellation=const)

    b_bler, n_bler, b_ber, n_ber = [], [], [], []
    print(f"\n=== {label} (TDL-{tdl_model}, {speed_mps * 3.6:.0f} km/h) ===")
    print("SNR (dB) | Classical BLER -> Neural BLER | Classical BER -> Neural BER")
    with torch.no_grad():
        for ebno_db in ebno_dbs:
            no = ebnodb2no(torch.tensor(float(ebno_db), device=device), bps, coderate, rg)
            tb_ber = tn_ber = tb_bler = tn_bler = 0.0
            for _ in range(num_batches):
                bits = src([batch_size, 1, 1, k])
                y_rg = ch(rg_map(mapper(enc(bits))), no)
                hh, ev = ls_est(y_rg, no)
                xh, ne = lmmse_equ(y_rg, hh, ev, no)
                b_hat = dec(demapper(xh, ne))
                n_hat = dec(model(y_rg, pilot_grid, no, data_mask))
                tb_ber += float(compute_ber(bits, b_hat))
                tn_ber += float(compute_ber(bits, n_hat))
                tb_bler += float(compute_bler(bits, b_hat))
                tn_bler += float(compute_bler(bits, n_hat))
            b_ber.append(tb_ber / num_batches)
            n_ber.append(tn_ber / num_batches)
            b_bler.append(tb_bler / num_batches)
            n_bler.append(tn_bler / num_batches)
            print(f" {ebno_db:5.1f}   |     {b_bler[-1]:.5f}    ->    {n_bler[-1]:.5f}   |    {b_ber[-1]:.5f}   ->   {n_ber[-1]:.5f}")
    return {"baseline_bler": b_bler, "neural_bler": n_bler, "baseline_ber": b_ber, "neural_ber": n_ber}


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    sionna.phy.config.device = device
    print(f"[NeuroRAN Phase 3] Zero-Shot Mobility Stress Test on: {device}")

    bps, coderate = 4, 0.5
    rg = ResourceGrid(
        num_ofdm_symbols=14, fft_size=76, subcarrier_spacing=30e3,
        num_tx=1, num_streams_per_tx=1, cyclic_prefix_length=6,
        pilot_pattern="kronecker", pilot_ofdm_symbol_indices=[2, 11],
    )
    n = int(rg.num_data_symbols * bps)
    k = int(n * coderate)

    src = BinarySource()
    enc = LDPC5GEncoder(k, n)
    dec = LDPC5GDecoder(enc, hard_out=True)
    const = Constellation("qam", bps)
    mapper = Mapper(constellation=const)
    rg_map = ResourceGridMapper(rg)

    with torch.no_grad():
        x0 = rg_map(torch.zeros([1, 1, 1, rg.num_data_symbols], dtype=torch.complex64, device=device))
        x1 = rg_map(torch.ones([1, 1, 1, rg.num_data_symbols], dtype=torch.complex64, device=device))
        pilot_grid = x0[0, 0, 0]
        data_mask = x1[0, 0, 0] != pilot_grid

    model = NeuroRANReceiver(bits_per_sym=bps, ch=64).to(device)
    model.load_state_dict(torch.load("checkpoints/neuroran_rx_tdla.pt", map_location=device, weights_only=True))
    model.eval()

    dummy_y = torch.randn(64, 1, 1, 14, 76, dtype=torch.complex64, device=device)
    dummy_no = torch.tensor(0.01, device=device)
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_y, pilot_grid, dummy_no, data_mask)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            _ = model(dummy_y, pilot_grid, dummy_no, data_mask)
        torch.cuda.synchronize()
        ms_per_batch = (time.perf_counter() - t0) * 1000.0 / 100.0
    print(f"[Latency] Batch-64 Inference: {ms_per_batch:.3f} ms ({ms_per_batch / 64.0:.4f} ms/slot vs 0.5000 ms 5G slot budget)")

    ebno_dbs = np.arange(4, 15, 2, dtype=np.float32)
    urban = eval_channel("B", 8.33, "Urban Traffic", rg, model, pilot_grid, data_mask, k, enc, dec, mapper, rg_map, src, const, ebno_dbs, device)
    highway = eval_channel("C", 27.78, "Highway Doppler", rg, model, pilot_grid, data_mask, k, enc, dec, mapper, rg_map, src, const, ebno_dbs, device)

    out = {"ebno_db": ebno_dbs.tolist(), "batch64_ms": round(ms_per_batch, 4), "urban_tdlb_30kmh": urban, "highway_tdlc_100kmh": highway}
    with open("results/phase3_mobility.json", "w") as f:
        json.dump(out, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for i, (res, title) in enumerate([(urban, "Urban Multipath (TDL-B, 30 km/h)"), (highway, "Highway Mobility (TDL-C, 100 km/h)")]):
        ax[i].semilogy(ebno_dbs, np.maximum(res["baseline_bler"], 1e-4), "o--", lw=2, label="Classical 5G (LS + LMMSE)")
        ax[i].semilogy(ebno_dbs, np.maximum(res["neural_bler"], 1e-4), "s-", lw=2.2, label="NeuroRAN AI (Zero-Shot)")
        ax[i].set(title=title, xlabel="Eb/N0 (dB)", ylabel="Block Error Rate (BLER)")
        ax[i].grid(True, which="both", ls="--", alpha=0.6)
        ax[i].legend()
    plt.tight_layout()
    plt.savefig("results/phase3_mobility_comparison.png", dpi=200)
    print("\n[Saved] results/phase3_mobility.json and results/phase3_mobility_comparison.png")


if __name__ == "__main__":
    main()
