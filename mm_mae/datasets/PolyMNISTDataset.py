import numpy as np
import argparse
import torch
import os
import glob

from torch.utils.data import Dataset
from torchvision.utils import save_image
from torchvision import datasets, transforms
from PIL import Image

# from scipy import ndimage


def get_transform():
    tf = transforms.Compose([transforms.ToTensor()])
    return tf


class PolyMNIST(Dataset):
    """Multimodal MNIST Dataset."""

    def __init__(
        self,
        transform,
        dir_data: str,
        num_views: int,
        modality_specific_labels: bool,
        split: str,
        missing_ratio: float,
        tokenizer=None,
    ):
        """
        Args:
            unimodal_datapaths (list): list of paths to weakly-supervised unimodal datasets with samples that
                correspond by index. Therefore the numbers of samples of all datapaths should match.
            transform: tranforms on colored MNIST digits.
        """
        super().__init__()
        self.dir_data = os.path.join(dir_data, split)
        print(self.dir_data)

        self.num_modalities = num_views
        self.transform = transform
        self.label_names = "digit"
        self.modality_specific_labels = modality_specific_labels
        self.missing_ratio = missing_ratio
        self.split = split
        self.img_size = 28

        # save all paths to individual files
        self.file_paths = {dp: [] for dp in range(self.num_modalities)}
        for dp in range(self.num_modalities):
            files = glob.glob(os.path.join(self.dir_data, "m" + str(dp), "*.png"))
            self.file_paths[dp] = files
        # assert that each modality has the same number of images
        num_files = len(self.file_paths[dp])
        for files in self.file_paths.values():
            print(num_files, len(files))
            assert len(files) == num_files
        self.num_files = num_files

    @staticmethod
    def _create_mmnist_dataset(
        savepath,
        backgroundimagepath,
        num_modalities,
        train,
        rotate_mnist=False,
        translate_mnist=False,
        add_mod_specific_digit=False,
    ):
        """Created the Multimodal MNIST Dataset under 'savepath' given a directory of background images.

        Args:
            savepath (str): path to directory that the dataset will be written to. Will be created if it does not
                exist.
            backgroundimagepath (str): path to a directory filled with background images. One background images is
                used per modality.
            num_modalities (int): number of modalities to create.
            train (bool): create the dataset based on MNIST training (True) or test data (False).
            rotate_mnist (bool): add a random rotation [-45, ..., 45] degree to each digit.
            translate_mnist (bool): downsample MNIST by a factor of 2 and place it at a random x/y-coordinate

        """

        # load MNIST data
        mnist = datasets.MNIST("/tmp", train=train, download=True, transform=None)

        # load background images
        background_filepaths = sorted(
            glob.glob(os.path.join(backgroundimagepath, "*.jpg"))
        )  # TODO: handle more filetypes
        print("\nbackground_filepaths:\n", background_filepaths, "\n")
        if num_modalities > len(background_filepaths):
            raise ValueError(
                "Number of background images must be larger or equal to number of modalities"
            )
        background_images = [Image.open(fp) for fp in background_filepaths]

        # create the folder structure: savepath/m{1..num_modalities}
        for m in range(num_modalities):
            unimodal_path = os.path.join(savepath, "m%d" % m)
            if not os.path.exists(unimodal_path):
                os.makedirs(unimodal_path)
                print("Created directory", unimodal_path)

        # create random pairing of images with the same digit label, add background image, and save to disk
        cnt = 0
        for digit in range(10):
            ixs = (mnist.targets == digit).nonzero()
            for m in range(num_modalities):
                # one permutation per modality and digit label
                ixs_perm = ixs[torch.randperm(len(ixs))]
                # select random digits for every modality to be added
                ixs_ms = torch.arange(len(mnist.targets))[
                    torch.randperm(len(mnist.targets))
                ][: len(ixs_perm)]
                for i, ix in enumerate(ixs_perm):
                    # add background image
                    if add_mod_specific_digit:
                        mnist_img = [mnist.data[ix], mnist.data[ixs_ms[i]].unsqueeze(0)]
                        label_ms = mnist.targets[ixs_ms[i]]
                        filepath = os.path.join(
                            savepath, "m%d/%d.%d_%d.png" % (m, i, digit, label_ms)
                        )
                    else:
                        mnist_img = [mnist.data[ix]]
                        filepath = os.path.join(
                            savepath, "m%d/%d.%d.png" % (m, i, digit)
                        )
                    new_img = PolyMNIST._add_background_image(
                        background_images[m],
                        mnist_img,
                        rotate=rotate_mnist,
                        translate=translate_mnist,
                        add_mod_specific_digit=add_mod_specific_digit,
                    )
                    # save as png
                    save_image(new_img, filepath)
                    # log the progress
                    cnt += 1
                    if cnt % 10000 == 0:
                        print(
                            "Saved %d/%d images to %s"
                            % (cnt, len(mnist) * num_modalities, savepath)
                        )
        assert cnt == len(mnist) * num_modalities

    @staticmethod
    def _add_background_image(
        background_image_pil,
        mnist_image_tensors,
        change_colors=False,
        rotate=False,
        translate=False,
        add_mod_specific_digit=False,
        **kwargs,
    ):
        # rotate mnist image
        if rotate is True:
            deg = np.random.randint(-45, 45)
            mnist_image_pil = Image.fromarray(
                mnist_image_tensors.squeeze(0).numpy(), mode="L"
            )
            mnist_image_pil_rotated = mnist_image_pil.rotate(deg)
            mnist_image_tensor_rotated = (
                transforms.ToTensor()(mnist_image_pil_rotated) * 255.0
            )
            img_out = mnist_image_tensor_rotated

        # translate mnist image: downsamle digit and place it at a random location
        if translate:
            if add_mod_specific_digit:
                img_out = torch.zeros((1, 2 * 28, 2 * 28))  # black out everything
                corner_idxs = np.random.choice(np.arange(4), 2, replace=False)
                for idx, img in zip(corner_idxs, mnist_image_tensors):
                    if idx == 0:
                        img_out[:, :28, :28] = img
                    elif idx == 1:
                        img_out[:, 28 : 2 * 28, :28] = img
                    elif idx == 2:
                        img_out[:, :28, 28 : 2 * 28] = img
                    elif idx == 3:
                        img_out[:, 28 : 2 * 28, 28 : 2 * 28] = img
                img_out = torch.nn.functional.interpolate(
                    img_out.unsqueeze(0).float(),
                    scale_factor=0.5,
                    mode="bilinear",
                ).squeeze(0)
            else:
                scale = kwargs["scale"]
                img = mnist_image_tensors
                img_out = mnist_image_tensors[0] * 0  # black out everything
                img_downsampled = torch.nn.functional.interpolate(
                    img.unsqueeze(0).float(),
                    scale_factor=scale,
                    mode="bilinear",
                )
                # img = img * 0  # black out everything
                x = np.random.randint(0, 28 - int(scale * 28))
                y = np.random.randint(0, 28 - int(scale * 28))
                img_out[:, x : x + int(scale * 28), y : y + int(scale * 28)] = (
                    img_downsampled
                )
        else:
            img_out = mnist_image_tensors

        # binarize mnist image
        img_binarized = (img_out > 128).type(
            torch.bool
        )  # NOTE: mnist is _not_ normalized to [0, 1]

        # squeeze away color channel
        if img_binarized.ndimension() == 2:
            pass
        elif img_binarized.ndimension() == 3:
            img_binarized = img_binarized.squeeze(0)
        else:
            raise ValueError(
                "Unexpected dimensionality of MNIST image:", img_binarized.shape
            )

        # add background image
        x_c = np.random.randint(0, background_image_pil.size[0] - 28)
        y_c = np.random.randint(0, background_image_pil.size[1] - 28)
        new_img = background_image_pil.crop((x_c, y_c, x_c + 28, y_c + 28))
        # Convert the image to float between 0 and 1
        new_img = transforms.ToTensor()(new_img)
        if change_colors:  # Change color distribution
            for j in range(3):
                new_img[:, :, j] = (new_img[:, :, j] + np.random.uniform(0, 1)) / 2.0
        # Invert the colors at the location of the number
        new_img[:, img_binarized] = 1 - new_img[:, img_binarized]

        return new_img

    def __getitem__(self, index):
        """
        Returns a tuple (images, labels) where each element is a list of
        length `self.num_modalities`.
        """
        if self.split == "train":
            mask_vals = torch.rand(self.num_modalities)
        else:
            mask_vals = torch.zeros(self.num_modalities)

        mask = {
            "m%d" % m: (False if mask_vals[m] < self.missing_ratio else True)
            for m in range(self.num_modalities)
        }
        files = [self.file_paths[dp][index] for dp in range(self.num_modalities)]
        labels = [files[m].split(".")[-2] for m in range(self.num_modalities)]
        # if len(files[0].split(".")[-2].split("_")) > 0:
        if self.modality_specific_labels:
            labels_shared = [
                int(files[m].split(".")[-2].split("_")[0])
                for m in range(self.num_modalities)
            ]
            labels_ms = {
                "m%d" % m: int(files[m].split(".")[-2].split("_")[1])
                for m in range(self.num_modalities)
            }
            labels = {"shared": labels_shared[0], "ms": labels_ms}
        else:
            labels = [
                int(files[m].split(".")[-2].split("_")[0])
                for m in range(self.num_modalities)
            ][0]
        images = [
            (
                Image.open(files[m])
                if mask[f"m{m}"]
                else torch.ones([3, self.img_size, self.img_size])
            )
            for m in range(self.num_modalities)
        ]

        # transforms
        if self.transform:
            images = [
                self.transform(images[m]) if mask[f"m{m}"] else images[m]
                for m in range(self.num_modalities)
            ]

        images_dict = {"m%d" % m: images[m] for m in range(self.num_modalities)}
        return (images_dict, labels, mask)

    def __len__(self):
        return self.num_files


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-modalities", type=int, default=5)
    parser.add_argument("--savepath-train", type=str, required=True)
    parser.add_argument("--savepath-test", type=str, required=True)
    parser.add_argument("--backgroundimagepath", type=str, required=True)
    parser.add_argument("--rotate-mnist", default=False, action="store_true")
    parser.add_argument("--translate-mnist", default=False, action="store_true")
    parser.add_argument("--add-mod-specific-digit", default=False, action="store_true")
    args = parser.parse_args()  # use vars to convert args into a dict
    print("\nARGS:\n", args)

    # create dataset
    PolyMNIST._create_mmnist_dataset(
        args.savepath_train,
        args.backgroundimagepath,
        args.num_modalities,
        train=True,
        rotate_mnist=args.rotate_mnist,
        translate_mnist=args.translate_mnist,
        add_mod_specific_digit=args.add_mod_specific_digit,
    )
    PolyMNIST._create_mmnist_dataset(
        args.savepath_test,
        args.backgroundimagepath,
        args.num_modalities,
        train=False,
        rotate_mnist=args.rotate_mnist,
        translate_mnist=args.translate_mnist,
        add_mod_specific_digit=args.add_mod_specific_digit,
    )
    print("Done.")
