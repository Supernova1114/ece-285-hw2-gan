import os
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

Image.MAX_IMAGE_PIXELS = None


def find_images(root):
    paths = []
    for folder, _, files in os.walk(root):
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext == ".jpg" or ext == ".jpeg" or ext == ".png":
                paths.append(os.path.join(folder, f))
    paths.sort()
    return paths


class WikiArtDataset(Dataset):
    def __init__(self, root, image_size):
        cache_path = os.path.join(root, "cache_" + str(image_size) + ".pt")
        paths = find_images(root)

        if os.path.exists(cache_path):
            cache = torch.load(cache_path)
            if cache["count"] == len(paths):
                self.images = cache["images"]
            else:
                self.images = self.build(paths, image_size, cache_path)
        else:
            self.images = self.build(paths, image_size, cache_path)

        self.flip = T.RandomHorizontalFlip()

    def build(self, paths, image_size, cache_path):
        print("preprocessing", len(paths), "images")
        resize = T.Compose([T.Resize(image_size), T.CenterCrop(image_size), T.PILToTensor()])
        images = torch.zeros(len(paths), 3, image_size, image_size, dtype=torch.uint8)
        n = 0
        for i in range(len(paths)):
            try:
                img = Image.open(paths[i]).convert("RGB")
                images[n] = resize(img)
                n += 1
            except Exception as e:
                print("skipping", paths[i], e)
        images = images[:n]
        torch.save({"count": len(paths), "images": images}, cache_path)
        return images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        x = self.images[idx].float() / 127.5 - 1.0
        return self.flip(x)
