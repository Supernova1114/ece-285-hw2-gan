import os
import argparse
import torch
import torch.nn.functional as F
from ignite.metrics import FID, InceptionScore
from torchvision.transforms.functional import normalize
import torchvision.utils as vutils

import config
from dataset import WikiArtDataset
from models import Generator, weights_init


def to_inception(images):
    images = (images + 1.0) / 2.0
    images = images.clamp(0.0, 1.0)
    images = F.interpolate(images, size=299, mode="bilinear", align_corners=False)
    images = normalize(images, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return images


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/last.pt")
    parser.add_argument("--mode", type=str, default="gan", choices=["gan", "untrained", "real"])
    parser.add_argument("--num", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    netG = Generator(config.NZ, config.NGF, config.NC).to(device)
    epoch = -1
    if args.mode == "gan":
        ckpt = torch.load(args.checkpoint, map_location=device)
        netG.load_state_dict(ckpt["netG"])
        epoch = ckpt["epoch"]
    else:
        netG.apply(weights_init)
    netG.eval()

    data = WikiArtDataset(config.DATA_DIR, config.IMAGE_SIZE)
    num = args.num
    if args.mode == "real":
        num = min(num, len(data) // 2)
    else:
        num = min(num, len(data))
    perm = torch.randperm(len(data))
    real_images = data.images[perm[:num]]
    other_real = data.images[perm[num:2 * num]]

    fid = FID(device=device)
    inception_score = InceptionScore(device=device)

    done = 0
    while done < num:
        b = min(args.batch_size, num - done)
        real = real_images[done:done + b].to(device).float() / 127.5 - 1.0
        if args.mode == "real":
            fake = other_real[done:done + b].to(device).float() / 127.5 - 1.0
        else:
            noise = torch.randn(b, config.NZ, 1, 1, device=device)
            with torch.no_grad():
                fake = netG(noise)

        fake = to_inception(fake)
        real = to_inception(real)
        fid.update((fake, real))
        inception_score.update(fake)

        done += b
        if done % 1000 == 0 or done == num:
            print(done, "/", num)

    fid_value = fid.compute()
    is_value = inception_score.compute()
    print("mode:", args.mode)
    print("FID: %.4f" % fid_value)
    print("IS: %.4f" % is_value)

    os.makedirs(config.OUT_DIR, exist_ok=True)
    f = open(os.path.join(config.OUT_DIR, "eval_" + args.mode + ".txt"), "w")
    f.write("mode: %s\n" % args.mode)
    if args.mode == "gan":
        f.write("checkpoint: %s\n" % args.checkpoint)
        f.write("epoch: %d\n" % epoch)
    f.write("num_images: %d\n" % num)
    f.write("FID: %.4f\n" % fid_value)
    f.write("IS: %.4f\n" % is_value)
    f.close()

    if args.mode == "gan":
        real_row = real_images[:8].to(device).float() / 127.5 - 1.0
        with torch.no_grad():
            fake_row = netG(torch.randn(8, config.NZ, 1, 1, device=device))
        comparison = torch.cat([real_row, fake_row])
        vutils.save_image(comparison, os.path.join(config.OUT_DIR, "comparison_grid.png"),
                          nrow=8, normalize=True, value_range=(-1, 1), padding=2, pad_value=1.0)


if __name__ == "__main__":
    main()
