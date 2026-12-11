import json
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sionna
from sionna.phy.mapping import Constellation, Mapper, Demapper, BinarySource
from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
from sionna.phy.ofdm import (
    ResourceGrid,
    ResourceGridMapper,
    LSChannelEstimator,
    LMMSEEqualizer,
)
from sionna.phy.mimo import StreamManagement
from sionna.phy.channel.tr38901 import TDL
from sionna.phy.channel import OFDMChannel
from sionna.phy.utils import ebnodb2no, compute_ber, compute_bler


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    sionna.phy.config.device = device
    print(f"[NeuroRAN Phase 1] Running 3GPP 5G NR Link Simulator on: {device}")

    # 1. 5G NR OFDM Resource Grid (1 slot = 14 symbols, 30 kHz SCS, n78 3.5 GHz)
    num_bits_per_symbol = 4  # 16-QAM
    coderate = 0.5
    rg = ResourceGrid(
        num_ofdm_symbols=14,
        fft_size=76,
        subcarrier_spacing=30e3,
        num_tx=1,
        num_streams_per_tx=1,
        cyclic_prefix_length=6,
        pilot_pattern="kronecker",
        pilot_ofdm_symbol_indices=[2, 11],
    )

    n = int(rg.num_data_symbols * num_bits_per_symbol)
    k = int(n * coderate)

    # 2. Transmitter & Classical 5G Receiver Blocks
    binary_source = BinarySource()
    encoder = LDPC5GEncoder(k, n)
    constellation = Constellation("qam", num_bits_per_symbol)
    mapper = Mapper(constellation=constellation)
    rg_mapper = ResourceGridMapper(rg)

    tdl = TDL(
        model="A",
        delay_spread=100e-9,
        carrier_frequency=3.5e9,
        min_speed=0.0,
        max_speed=3.0,
    )
    channel = OFDMChannel(
        channel_model=tdl,
        resource_grid=rg,
        add_awgn=True,
        normalize_channel=True,
        return_channel=False,
    )

    ls_est = LSChannelEstimator(rg, interpolation_type="nn")
    sm = StreamManagement(np.array([[1]]), 1)
    lmmse_equ = LMMSEEqualizer(rg, sm)
    demapper = Demapper("app", constellation=constellation)
    decoder = LDPC5GDecoder(encoder, hard_out=True)

    # 3. SNR Sweep (Eb/N0 from 0 dB to 14 dB)
    ebno_dbs = np.arange(0, 15, 2, dtype=np.float32)
    batch_size = 64
    num_batches = 25  # 1,600 5G slots per SNR point

    ber_list, bler_list = [], []
    start_time = time.time()

    with torch.no_grad():
        for ebno_db in ebno_dbs:
            no = ebnodb2no(
                torch.tensor(float(ebno_db), device=device),
                num_bits_per_symbol=num_bits_per_symbol,
                coderate=coderate,
                resource_grid=rg,
            )
            total_ber, total_bler = 0.0, 0.0

            for _ in range(num_batches):
                bits = binary_source([batch_size, 1, 1, k])
                codewords = encoder(bits)
                symbols = mapper(codewords)
                x_rg = rg_mapper(symbols)

                y_rg = channel(x_rg, no)
                h_hat, err_var = ls_est(y_rg, no)
                x_hat, no_eff = lmmse_equ(y_rg, h_hat, err_var, no)
                llr = demapper(x_hat, no_eff)
                bits_hat = decoder(llr)

                total_ber += float(compute_ber(bits, bits_hat))
                total_bler += float(compute_bler(bits, bits_hat))

            avg_ber = total_ber / num_batches
            avg_bler = total_bler / num_batches
            ber_list.append(avg_ber)
            bler_list.append(avg_bler)
            print(
                f"Eb/N0: {ebno_db:4.1f} dB | "
                f"Baseline BER: {avg_ber:.5f} | "
                f"Baseline BLER: {avg_bler:.5f}"
            )

    elapsed = time.time() - start_time
    print(f"\n[Done] Simulated {len(ebno_dbs) * batch_size * num_batches} 5G slots in {elapsed:.2f}s")

    # 4. Save Metrics & Plot for Phase 2 Comparison
    metrics = {
        "ebno_db": ebno_dbs.tolist(),
        "baseline_ber": ber_list,
        "baseline_bler": bler_list,
        "runtime_sec": round(elapsed, 2),
    }
    with open("results/phase1_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    plt.figure(figsize=(8, 5))
    plt.semilogy(ebno_dbs, np.maximum(ber_list, 1e-6), "o-", linewidth=2, label="Classical 5G (LS + LMMSE)")
    plt.semilogy(ebno_dbs, np.maximum(bler_list, 1e-5), "s--", linewidth=2, label="Classical 5G BLER")
    plt.grid(True, which="both", linestyle="--", alpha=0.6)
    plt.xlabel("Eb/N0 (dB)")
    plt.ylabel("Error Rate (Log Scale)")
    plt.title("NeuroRAN Phase 1: 3GPP 5G NR Baseline (TDL-A, 16-QAM, LDPC)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/phase1_baseline_ber.png", dpi=200)
    print("[Saved] results/phase1_metrics.json and results/phase1_baseline_ber.png")


if __name__ == "__main__":
    main()
