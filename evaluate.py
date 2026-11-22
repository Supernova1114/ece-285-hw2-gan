import os
import argparse
import torch
import torch.nn.functional as F
from ignite.metrics import FID, InceptionScore
from torchvision.transforms.functional import normalize
import torchvision.utils as vutils

import config
from dataset import WikiArtDataset
from models import Generator


def to_inception(images):
    images = (images + 1.0) / 2.0
    images = images.clamp(0.0, 1.0)
    images = F.interpolate(images, size=299, mode="bilinear", align_corners=False)
    images = normalize(images, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return images


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/last.pt")
    parser.add_argument("--num", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device)
    netG = Generator(ckpt["nz"], ckpt["ngf"], ckpt["nc"]).to(device)
    netG.load_state_dict(ckpt["netG"])
    netG.eval()

    data = WikiArtDataset(config.DATA_DIR, config.IMAGE_SIZE)
    num = min(args.num, len(data))
    perm = torch.randperm(len(data))[:num]
    real_images = data.images[perm]

    fid = FID(device=device)
    inception_score = InceptionScore(device=device)

    done = 0
    while done < num:
        b = min(args.batch_size, num - done)
        real = real_images[done:done + b].to(device).float() / 127.5 - 1.0
        noise = torch.randn(b, ckpt["nz"], 1, 1, device=device)
        with torch.no_grad():
            fake = netG(noise)

        fake = to_inception(fake)
        real = to_inception(real)
        fid.update((fake, real))
        inception_score.update(fake)

        done += b
        print(done, "/", num)

    fid_value = fid.compute()
    is_value = inception_score.compute()
    print("FID: %.4f" % fid_value)
    print("IS: %.4f" % is_value)

    os.makedirs(config.OUT_DIR, exist_ok=True)
    f = open(os.path.join(config.OUT_DIR, "eval.txt"), "w")
    f.write("checkpoint: %s\n" % args.checkpoint)
    f.write("epoch: %d\n" % ckpt["epoch"])
    f.write("num_images: %d\n" % num)
    f.write("FID: %.4f\n" % fid_value)
    f.write("IS: %.4f\n" % is_value)
    f.close()

    real_row = real_images[:8].to(device).float() / 127.5 - 1.0
    with torch.no_grad():
        fake_row = netG(torch.randn(8, ckpt["nz"], 1, 1, device=device))
    comparison = torch.cat([real_row, fake_row])
    vutils.save_image(comparison, os.path.join(config.OUT_DIR, "comparison_grid.png"),
                      nrow=8, normalize=True, value_range=(-1, 1))


if __name__ == "__main__":
    main()
