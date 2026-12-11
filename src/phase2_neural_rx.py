import json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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


class ResBlock2D(nn.Module):
    def __init__(self, ch, dil):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=dil, dilation=dil, bias=False),
            nn.GroupNorm(8, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=dil, dilation=dil, bias=False),
            nn.GroupNorm(8, ch),
        )

    def forward(self, x):
        return F.gelu(x + self.net(x))


class NeuroRANReceiver(nn.Module):
    def __init__(self, bits_per_sym=4, ch=64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(5, ch, 3, padding=1), nn.GELU())
        self.blocks = nn.Sequential(
            ResBlock2D(ch, (1, 1)),
            ResBlock2D(ch, (1, 2)),
            ResBlock2D(ch, (2, 2)),
            ResBlock2D(ch, (1, 1)),
        )
        self.head = nn.Conv2d(ch, bits_per_sym, 1)

    def forward(self, y_rg, pilot_grid, no, data_mask):
        y = y_rg[:, 0, 0]
        bsz, n_sym, n_sub = y.shape
        p = pilot_grid.expand(bsz, n_sym, n_sub)
        no_map = torch.log10(torch.clamp(no.reshape(-1, 1, 1), min=1e-8)).expand(bsz, n_sym, n_sub)
        inp = torch.stack([y.real, y.imag, p.real, p.imag, no_map], dim=1)
        llr_grid = self.head(self.blocks(self.stem(inp)))
        llr_data = llr_grid[:, :, data_mask].permute(0, 2, 1).contiguous()
        return llr_data.reshape(bsz, 1, 1, -1)


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    sionna.phy.config.device = device
    print(f"[NeuroRAN Phase 2] Training GroupNorm AI Receiver on: {device}")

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
    const = Constellation("qam", bps)
    mapper = Mapper(constellation=const)
    rg_map = ResourceGridMapper(rg)
    tdl = TDL(model="A", delay_spread=100e-9, carrier_frequency=3.5e9, min_speed=0.0, max_speed=3.0)
    ch = OFDMChannel(channel_model=tdl, resource_grid=rg, add_awgn=True, normalize_channel=True, return_channel=False)
    dec = LDPC5GDecoder(enc, hard_out=True)

    with torch.no_grad():
        x0 = rg_map(torch.zeros([1, 1, 1, rg.num_data_symbols], dtype=torch.complex64, device=device))
        x1 = rg_map(torch.ones([1, 1, 1, rg.num_data_symbols], dtype=torch.complex64, device=device))
        pilot_grid = x0[0, 0, 0]
        data_mask = x1[0, 0, 0] != pilot_grid
        tcw = enc(src([8, 1, 1, k]))
        no_t = ebnodb2no(torch.tensor(10.0, device=device), bps, coderate, rg)
        ty = ch(rg_map(mapper(tcw)), no_t)
        hh, ev = LSChannelEstimator(rg, interpolation_type="nn")(ty, no_t)
        xh, ne = LMMSEEqualizer(rg, StreamManagement(np.array([[1]]), 1))(ty, hh, ev, no_t)
        llr_ref = Demapper("app", constellation=const)(xh, ne)
        llr_sign = 1.0 if float(compute_ber(tcw, (llr_ref > 0).float())) < 0.5 else -1.0

    model = NeuroRANReceiver(bits_per_sym=bps, ch=64).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[Model] NeuroRANReceiver parameters: {param_count:,}")

    num_steps, batch_size = 800, 64
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_steps, eta_min=1e-4)

    train_start = time.time()
    model.train()
    for step in range(1, num_steps + 1):
        ebno_db = float(np.random.uniform(0.0, 15.0))
        no = ebnodb2no(torch.tensor(ebno_db, device=device), bps, coderate, rg)
        with torch.no_grad():
            cw = enc(src([batch_size, 1, 1, k]))
            y_rg = ch(rg_map(mapper(cw)), no)

        logits = model(y_rg, pilot_grid, no, data_mask)
        target = cw if llr_sign > 0 else (1.0 - cw)
        loss = F.binary_cross_entropy_with_logits(logits, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % 200 == 0 or step == 1:
            print(f"Step {step:3d}/{num_steps} | Random SNR: {ebno_db:4.1f} dB | BCE Loss: {loss.item():.4f}")

    train_sec = time.time() - train_start
    torch.save(model.state_dict(), "checkpoints/neuroran_rx_tdla.pt")
    print(f"[Saved] Model checkpoint -> checkpoints/neuroran_rx_tdla.pt (trained in {train_sec:.1f}s)\n")

    with open("results/phase1_metrics.json") as f:
        p1 = json.load(f)
    ebno_dbs = np.array(p1["ebno_db"], dtype=np.float32)
    base_ber, base_bler = p1["baseline_ber"], p1["baseline_bler"]
    ai_ber, ai_bler = [], []

    model.eval()
    print("SNR (dB) | Baseline BER -> Neural BER | Baseline BLER -> Neural BLER")
    print("-" * 72)
    with torch.no_grad():
        for idx, ebno_db in enumerate(ebno_dbs):
            no = ebnodb2no(torch.tensor(float(ebno_db), device=device), bps, coderate, rg)
            t_ber, t_bler = 0.0, 0.0
            for _ in range(25):
                bits = src([batch_size, 1, 1, k])
                y_rg = ch(rg_map(mapper(enc(bits))), no)
                bits_hat = dec(model(y_rg, pilot_grid, no, data_mask))
                t_ber += float(compute_ber(bits, bits_hat))
                t_bler += float(compute_bler(bits, bits_hat))
            ai_ber.append(t_ber / 25)
            ai_bler.append(t_bler / 25)
            print(f" {ebno_db:5.1f}   |   {base_ber[idx]:.5f}  ->  {ai_ber[-1]:.5f}  |    {base_bler[idx]:.5f}   ->   {ai_bler[-1]:.5f}")

    with open("results/phase2_metrics.json", "w") as f:
        json.dump({"ebno_db": ebno_dbs.tolist(), "baseline_ber": base_ber, "neural_ber": ai_ber, "baseline_bler": base_bler, "neural_bler": ai_bler, "train_time_sec": round(train_sec, 2), "params": param_count}, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for i, (b_m, n_m, yl, tt, fl) in enumerate([(base_ber, ai_ber, "BER", "Bit Error Rate", 1e-6), (base_bler, ai_bler, "BLER", "Block Error Rate", 1e-5)]):
        ax[i].semilogy(ebno_dbs, np.maximum(b_m, fl), "o--", lw=2, label="Classical 5G (LS + LMMSE)")
        ax[i].semilogy(ebno_dbs, np.maximum(n_m, fl), "s-", lw=2.2, label="NeuroRAN AI Receiver")
        ax[i].set(title=tt, xlabel="Eb/N0 (dB)", ylabel=f"{yl} (Log Scale)")
        ax[i].grid(True, which="both", ls="--", alpha=0.6)
        ax[i].legend()
    plt.tight_layout()
    plt.savefig("results/phase2_comparison.png", dpi=200)
    print("\n[Saved] results/phase2_metrics.json and results/phase2_comparison.png")


if __name__ == "__main__":
    main()
