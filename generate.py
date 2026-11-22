import os
import argparse
import torch
import torchvision.utils as vutils

from models import Generator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/last.pt")
    parser.add_argument("--num", type=int, default=64)
    parser.add_argument("--out", type=str, default="outputs/generated")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--grid_only", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device)
    netG = Generator(ckpt["nz"], ckpt["ngf"], ckpt["nc"]).to(device)
    netG.load_state_dict(ckpt["netG"])
    netG.eval()

    os.makedirs(args.out, exist_ok=True)
    noise = torch.randn(args.num, ckpt["nz"], 1, 1, device=device)
    with torch.no_grad():
        images = netG(noise)

    vutils.save_image(images, os.path.join(args.out, "grid.png"),
                      nrow=8, normalize=True, value_range=(-1, 1))

    if not args.grid_only:
        for i in range(args.num):
            vutils.save_image(images[i], os.path.join(args.out, "%05d.png" % i),
                              normalize=True, value_range=(-1, 1))

    print("saved", args.num, "images to", args.out)


if __name__ == "__main__":
    main()
