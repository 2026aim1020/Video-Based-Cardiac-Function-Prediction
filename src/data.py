"""EchoNet-Dynamic dataset: video loading, clip sampling, augmentation."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ROOT_DEFAULT = Path(__file__).resolve().parent.parent / "archive" / "EchoNet-Dynamic"
MEAN, STD = 32.2, 50.1  # pixel statistics on 0-255 scale (EchoNet-Dynamic train set)


def load_video(path):
    """Return uint8 array (T, H, W) of grey-scale frames."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f[:, :, 0])
    cap.release()
    if not frames:
        raise IOError(f"could not read {path}")
    return np.stack(frames).astype(np.uint8)


def clip_starts(n_frames, span, k, train):
    last = max(n_frames - span, 0)
    if train:
        return [np.random.randint(0, last + 1)]
    if k == 1:
        return [last // 2]
    return list(np.round(np.linspace(0, last, k)).astype(int))


class EchoDataset(Dataset):
    """
    train=True : returns one random clip  -> x (F, H, W)
    train=False: returns n_clips evenly spaced clips -> x (K, F, H, W)
                 (video-level prediction = mean over the K clip predictions)
    frames=0 (or None) means "whole video" (single clip, period 1).
    """

    def __init__(self, root, split, frames=32, period=2, train=False, n_clips=1,
                 max_n=None, pad=8):
        self.root = Path(root)
        df = pd.read_csv(self.root / "FileList.csv")
        df = df[df["Split"] == split.upper()].reset_index(drop=True)
        if max_n:
            df = df.iloc[:max_n]
        self.df, self.frames, self.period = df, frames, period
        self.train, self.n_clips, self.pad = train, n_clips, pad

    def __len__(self):
        return len(self.df)

    @staticmethod
    def _clip(vid, start, F, P):
        idx = start + P * np.arange(F)
        ok = idx < len(vid)
        clip = np.zeros((F,) + vid.shape[1:], dtype=np.uint8)
        clip[ok] = vid[idx[ok]]  # zero padding for short videos (as in EchoNet)
        return clip

    def __getitem__(self, i):
        row = self.df.iloc[i]
        vid = load_video(self.root / "Videos" / f"{row.FileName}.avi")
        T = len(vid)
        F, P = self.frames, self.period
        if not F:
            F, P = T, 1
        span = (F - 1) * P + 1
        starts = clip_starts(T, span, self.n_clips, self.train)
        clips = np.stack([self._clip(vid, s, F, P) for s in starts]).astype(np.float32)
        if self.train and self.pad:
            p = self.pad
            clips = np.pad(clips, ((0, 0), (0, 0), (p, p), (p, p)))
            dy, dx = np.random.randint(0, 2 * p + 1, 2)
            clips = clips[:, :, dy:dy + 112, dx:dx + 112]
        clips = (clips - MEAN) / STD
        x = torch.from_numpy(np.ascontiguousarray(clips))
        if self.train:
            x = x[0]
        y = torch.tensor([row.EF, row.ESV, row.EDV], dtype=torch.float32)
        return x, y, row.FileName
