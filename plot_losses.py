import csv
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def moving_average(values, window):
    out = []
    total = 0.0
    for i in range(len(values)):
        total += values[i]
        if i >= window:
            total -= values[i - window]
        count = min(i + 1, window)
        out.append(total / count)
    return out


def plot_losses(log_path, path):
    loss_g = []
    loss_d = []
    epochs = []
    f = open(log_path, newline="")
    for row in csv.DictReader(f):
        loss_d.append(float(row["loss_d"]))
        loss_g.append(float(row["loss_g"]))
        epochs.append(int(row["epoch"]))
    f.close()

    iters_per_epoch = 1
    for e in epochs:
        if e == epochs[0]:
            iters_per_epoch += 1
    iters_per_epoch = max(iters_per_epoch - 1, 1)

    x = []
    for i in range(len(loss_g)):
        x.append(epochs[0] + i / iters_per_epoch)

    window = iters_per_epoch
    plt.figure(figsize=(8, 4))
    plt.plot(x, loss_g, color="tab:blue", alpha=0.15, linewidth=0.5)
    plt.plot(x, loss_d, color="tab:orange", alpha=0.15, linewidth=0.5)
    plt.plot(x, moving_average(loss_g, window), color="tab:blue", label="Generator")
    plt.plot(x, moving_average(loss_d, window), color="tab:orange", label="Discriminator")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.ylim(0, 10)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=str, default="outputs/losses.csv")
    parser.add_argument("--out", type=str, default="outputs/loss_curve.png")
    args = parser.parse_args()
    plot_losses(args.log, args.out)
