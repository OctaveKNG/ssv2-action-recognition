"""
Lecture du dataset depuis les archives tar produites par scripts/pack_dataset.py.

  TarReader       : accès aléatoire aux membres d'un tar non compressé via un
                    index JSON {nom: [offset, size]}, sans dépaqueter.
  SmthSmthDataset : une vidéo = 4 frames RGB + 3 paires de flux TVL1 (x, y),
                    avec augmentation en ligne cohérente sur tout le clip.
"""

import io
import json
import math
import random
from pathlib import Path

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter, RandAugment


class TarReader:
    """
    Lit des membres d'un tar non compressé via un index pré-calculé
    {nom_membre: [offset_data, size]}, sans dépaqueter.

    Le file descriptor est ouvert paresseusement à la première lecture pour rester
    fork-safe avec le DataLoader multi-workers : tant que `__init__` n'ouvre pas
    le fd, chaque worker ouvre le sien après le fork (pas de seek partagé).
    """

    def __init__(self, tar_path: str | Path, index_path: str | Path | None = None):
        self.tar_path = str(tar_path)
        if index_path is None:
            index_path = self.tar_path + ".index.json"
        with open(index_path) as f:
            self.index: dict[str, list[int]] = json.load(f)
        self._fd = None

    def names(self):
        return self.index.keys()

    def read(self, name: str) -> bytes:
        if self._fd is None:
            self._fd = open(self.tar_path, "rb")
        offset, size = self.index[name]
        self._fd.seek(offset)
        return self._fd.read(size)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_fd"] = None
        return state


class SmthSmthDataset(Dataset):
    """
    Lit les vidéos depuis les archives tar produites par pack_dataset.py.

    Retourne TOUJOURS ((tenseurs...), label).
        single-stream : ((x,), label)
        two-stream    : ((frames, flow), label)

    Augmentation en ligne sur le split train :
      - RandomResizedCrop, ColorJitter, RandAugment appliqués avec les mêmes
        paramètres à toutes les frames d'un clip (cohérence temporelle).
      - Pas de flip horizontal (classes left/right dans SSv2).
      - Pour two_stream, le même crop spatial s'applique à RGB et flow ;
        ColorJitter / RandAugment sont réservés au RGB.
      - Random Erasing optionnel (random_erase_prob) : une même boîte de bruit
        sur toutes les frames RGB du clip, après normalisation.
    Val/test : Resize + CenterCrop déterministes, pas d'augmentation.
    """

    VALID_MODES = {"rgb_first", "rgb_stack", "flow", "two_stream"}

    def __init__(
        self,
        archives_root: str = "data/archives",
        split: str = "train",
        mode: str = "rgb_first",
        image_size: int = 112,
        random_erase_prob: float = 0.0,
    ):
        if mode not in self.VALID_MODES:
            raise ValueError(f"mode invalide: {mode} (valides: {self.VALID_MODES})")
        self.mode = mode
        self.split = split
        self.image_size = image_size
        self.is_train = (split == "train")
        self.random_erase_prob = random_erase_prob if self.is_train else 0.0

        archives_root = Path(archives_root)
        needs_flow = mode in {"flow", "two_stream"}

        self.frames_reader = TarReader(archives_root / f"frames_{split}.tar")
        self.flow_reader = (TarReader(archives_root / f"flow_{split}.tar")
                            if needs_flow else None)

        # Inventaire des vidéos depuis l'index frames.
        videos: dict[str, int] = {}
        for name in self.frames_reader.names():
            parts = name.split("/")
            if split == "test":
                if len(parts) == 2:
                    videos.setdefault(parts[0], -1)
            else:
                if len(parts) == 3:
                    arc = f"{parts[0]}/{parts[1]}"
                    if arc not in videos:
                        videos[arc] = int(parts[0].split("_")[0])

        self.samples: list[tuple[str, int]] = sorted(videos.items())

        # Normalisation RGB (stats ImageNet — standard même sans pré-entraînement)
        self._mean_rgb = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self._std_rgb  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

        if self.is_train:
            self._randaugment  = RandAugment(num_ops=2, magnitude=9)
            self._color_jitter = ColorJitter(0.4, 0.4, 0.4, 0.1)

    def __len__(self) -> int:
        return len(self.samples)

    # ---- Chargement PIL ----

    def _pil_rgb(self, name: str) -> Image.Image:
        return Image.open(io.BytesIO(self.frames_reader.read(name))).convert("RGB")

    def _pil_gray(self, name: str) -> Image.Image:
        return Image.open(io.BytesIO(self.flow_reader.read(name))).convert("L")

    # ---- Transforms spatiaux cohérents ----

    def _spatial(self, pils: list) -> list:
        """Même crop aléatoire (train) ou center-crop (val) pour toutes les images."""
        if self.is_train:
            i, j, h, w = T.RandomResizedCrop.get_params(
                pils[0], scale=(0.6, 1.0), ratio=(3/4, 4/3))
            return [TF.resized_crop(p, i, j, h, w, [self.image_size, self.image_size])
                    for p in pils]
        size = self.image_size + 32
        return [TF.center_crop(TF.resize(p, size), [self.image_size, self.image_size])
                for p in pils]

    def _jitter(self, pils: list) -> list:
        """ColorJitter avec les mêmes paramètres pour toutes les images."""
        fn_idx, b, c, s, hue = ColorJitter.get_params(
            self._color_jitter.brightness, self._color_jitter.contrast,
            self._color_jitter.saturation, self._color_jitter.hue)
        for fn_id in fn_idx:
            if fn_id == 0 and b   is not None: pils = [TF.adjust_brightness(p, b)   for p in pils]
            elif fn_id == 1 and c is not None: pils = [TF.adjust_contrast(p, c)     for p in pils]
            elif fn_id == 2 and s is not None: pils = [TF.adjust_saturation(p, s)   for p in pils]
            elif fn_id == 3 and hue is not None: pils = [TF.adjust_hue(p, hue)      for p in pils]
        return pils

    def _randaug(self, pils: list) -> list:
        """RandAugment avec le même tirage pour toutes les images."""
        py_state    = random.getstate()
        torch_state = torch.get_rng_state()
        out = []
        for p in pils:
            random.setstate(py_state)
            torch.set_rng_state(torch_state)
            out.append(self._randaugment(p))
        return out

    # ---- Conversion tenseur ----

    def _t_rgb(self, pil: Image.Image) -> torch.Tensor:
        t = TF.to_tensor(pil)
        return (t - self._mean_rgb) / self._std_rgb

    def _maybe_erase(self, clip: torch.Tensor) -> torch.Tensor:
        """
        Random Erasing (Zhong et al., 2017) cohérent sur le clip : même boîte
        (y, x, h, w) et même bruit gaussien sur les T frames. clip : (T, 3, H, W),
        déjà normalisé — le bruit dans l'espace normalisé n'introduit pas de
        couleur dominante.
        """
        if self.random_erase_prob <= 0 or random.random() >= self.random_erase_prob:
            return clip
        _, C, H, W = clip.shape
        for _ in range(10):  # quelques tentatives pour trouver une boîte valide
            target_area = random.uniform(0.02, 0.20) * H * W
            aspect = random.uniform(0.3, 3.3)
            eh = int(round(math.sqrt(target_area * aspect)))
            ew = int(round(math.sqrt(target_area / aspect)))
            if eh < H and ew < W:
                y = random.randint(0, H - eh)
                x = random.randint(0, W - ew)
                clip[:, :, y:y + eh, x:x + ew] = torch.randn(1, C, eh, ew) * 0.5
                return clip
        return clip

    def _t_flow_pair(self, px: Image.Image, py: Image.Image) -> torch.Tensor:
        # (2, H, W) normalisé en [-1, 1]
        return torch.cat([TF.to_tensor(px), TF.to_tensor(py)], dim=0) * 2.0 - 1.0

    # ---- __getitem__ ----

    def __getitem__(self, idx: int):
        video_arc, label = self.samples[idx]

        if self.mode == "rgb_first":
            pils = self._spatial([self._pil_rgb(f"{video_arc}/frame_000.jpg")])
            if self.is_train:
                pils = self._jitter(pils)
                pils = self._randaug(pils)
            frame = self._maybe_erase(self._t_rgb(pils[0]).unsqueeze(0))
            return (frame[0],), label

        if self.mode == "rgb_stack":
            pils = [self._pil_rgb(f"{video_arc}/frame_{i:03d}.jpg") for i in range(4)]
            pils = self._spatial(pils)
            if self.is_train:
                pils = self._jitter(pils)
                pils = self._randaug(pils)
            frames = self._maybe_erase(torch.stack([self._t_rgb(p) for p in pils]))  # (4, 3, H, W)
            return (frames.flatten(0, 1),), label                  # (12, H, W)

        if self.mode == "flow":
            pils = []
            for i in range(3):
                pils.append(self._pil_gray(f"{video_arc}/flow_x_{i:03d}.jpg"))
                pils.append(self._pil_gray(f"{video_arc}/flow_y_{i:03d}.jpg"))
            pils = self._spatial(pils)
            pairs = [self._t_flow_pair(pils[2*i], pils[2*i+1]) for i in range(3)]
            return (torch.stack(pairs).flatten(0, 1),), label      # (6, H, W)

        # two_stream : même crop spatial pour RGB et flow, jitter/randaug sur RGB uniquement
        rgb_pils  = [self._pil_rgb(f"{video_arc}/frame_{i:03d}.jpg") for i in range(4)]
        flow_pils = []
        for i in range(3):
            flow_pils.append(self._pil_gray(f"{video_arc}/flow_x_{i:03d}.jpg"))
            flow_pils.append(self._pil_gray(f"{video_arc}/flow_y_{i:03d}.jpg"))

        all_pils  = self._spatial(rgb_pils + flow_pils)
        rgb_pils  = all_pils[:4]
        flow_pils = all_pils[4:]

        if self.is_train:
            rgb_pils = self._jitter(rgb_pils)
            rgb_pils = self._randaug(rgb_pils)

        frames = self._maybe_erase(torch.stack([self._t_rgb(p) for p in rgb_pils]))  # (4, 3, H, W)
        flow   = torch.stack([self._t_flow_pair(flow_pils[2*i], flow_pils[2*i+1])
                               for i in range(3)])                                      # (3, 2, H, W)
        return (frames, flow), label
