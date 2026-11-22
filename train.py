import os
import csv
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.utils as vutils
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from dataset import WikiArtDataset
from models import Generator, Discriminator, weights_init


def save_checkpoint(path, netG, netD, optG, optD, epoch):
    torch.save({
        "epoch": epoch,
        "netG": netG.state_dict(),
        "netD": netD.state_dict(),
        "optG": optG.state_dict(),
        "optD": optD.state_dict(),
        "nz": config.NZ,
        "ngf": config.NGF,
        "nc": config.NC,
    }, path)


def plot_losses(log_path, path):
    loss_g = []
    loss_d = []
    f = open(log_path, newline="")
    for row in csv.DictReader(f):
        loss_d.append(float(row["loss_d"]))
        loss_g.append(float(row["loss_g"]))
    f.close()
    plt.figure(figsize=(8, 4))
    plt.plot(loss_g, label="Generator")
    plt.plot(loss_d, label="Discriminator")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sample_dir = os.path.join(config.OUT_DIR, "samples")
    ckpt_dir = os.path.join(config.OUT_DIR, "checkpoints")
    os.makedirs(sample_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    data = WikiArtDataset(config.DATA_DIR, config.IMAGE_SIZE)
    print("dataset size:", len(data))
    loader = DataLoader(data, batch_size=config.BATCH_SIZE, shuffle=True,
                        num_workers=config.NUM_WORKERS, drop_last=True)

    netG = Generator(config.NZ, config.NGF, config.NC).to(device)
    netD = Discriminator(config.NDF, config.NC).to(device)
    netG.apply(weights_init)
    netD.apply(weights_init)

    optG = torch.optim.Adam(netG.parameters(), lr=config.LR_G, betas=(config.BETA1, config.BETA2))
    optD = torch.optim.Adam(netD.parameters(), lr=config.LR_D, betas=(config.BETA1, config.BETA2))
    criterion = nn.BCEWithLogitsLoss()

    start_epoch = 0
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device)
        netG.load_state_dict(ckpt["netG"])
        netD.load_state_dict(ckpt["netD"])
        optG.load_state_dict(ckpt["optG"])
        optD.load_state_dict(ckpt["optD"])
        start_epoch = ckpt["epoch"] + 1

    fixed_noise = torch.randn(64, config.NZ, 1, 1, device=device)

    log_path = os.path.join(config.OUT_DIR, "losses.csv")
    log_file = open(log_path, "a", newline="")
    log = csv.writer(log_file)
    if start_epoch == 0:
        log.writerow(["epoch", "iter", "loss_d", "loss_g", "d_x", "d_g_z"])

    for epoch in range(start_epoch, args.epochs):
        for i, real in enumerate(loader):
            real = real.to(device)
            b = real.size(0)
            ones = torch.ones(b, device=device)
            zeros = torch.zeros(b, device=device)

            noise = torch.randn(b, config.NZ, 1, 1, device=device)
            fake = netG(noise)

            optD.zero_grad()
            out_real = netD(real)
            out_fake = netD(fake.detach())
            loss_d = criterion(out_real, ones) + criterion(out_fake, zeros)
            loss_d.backward()
            optD.step()

            optG.zero_grad()
            out = netD(fake)
            loss_g = criterion(out, ones)
            loss_g.backward()
            optG.step()

            d_x = torch.sigmoid(out_real).mean().item()
            d_g_z = torch.sigmoid(out_fake).mean().item()
            log.writerow([epoch, i, loss_d.item(), loss_g.item(), d_x, d_g_z])

            if i % 50 == 0:
                print("[%d/%d][%d/%d] loss_d %.4f loss_g %.4f D(x) %.3f D(G(z)) %.3f"
                      % (epoch, args.epochs, i, len(loader), loss_d.item(), loss_g.item(), d_x, d_g_z))

        log_file.flush()

        if epoch % config.SAMPLE_EVERY == 0 or epoch == args.epochs - 1:
            netG.eval()
            with torch.no_grad():
                samples = netG(fixed_noise)
            netG.train()
            vutils.save_image(samples, os.path.join(sample_dir, "epoch_%03d.png" % epoch),
                              nrow=8, normalize=True, value_range=(-1, 1))

        if (epoch + 1) % config.CHECKPOINT_EVERY == 0 or epoch == args.epochs - 1:
            save_checkpoint(os.path.join(ckpt_dir, "epoch_%03d.pt" % epoch), netG, netD, optG, optD, epoch)
        save_checkpoint(os.path.join(ckpt_dir, "last.pt"), netG, netD, optG, optD, epoch)

    log_file.close()
    plot_losses(log_path, os.path.join(config.OUT_DIR, "loss_curve.png"))
    print("done")


if __name__ == "__main__":
    main()
