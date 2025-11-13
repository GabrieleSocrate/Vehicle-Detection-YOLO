from torch.utils.data import Dataset
import os
import random
import torchvision.transforms.functional as TF
import torchvision.transforms as T
import torch
from PIL import Image
import glob


class YoloTxtDataset(Dataset):
    def __init__(self, images_dir, labels_dir, image_size, S, B, C,
                 names=None, normalize=False, augment=False):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.image_size = image_size  # (W, H)
        self.S, self.B, self.C = S, B, C
        self.normalize = normalize
        self.augment = augment
        self.names = names if names is not None else list(range(C))

        # Ora Raccolgo la lista di immagini dalla cartella
        exts = "*.jpg" # forse basta jpg dato che sono tutti file di questo tipo
        files = []
        for e in exts:
            files.extend(glob.glob(os.path.join(self.images_dir, e)))
        self.images = sorted(files)

        def __len__(self):
            return len(self.images)
        

        def _load_labels(self, label_path):
        #Ritorna lista di (cls, x, y, w, h) normalizzati globalmente [0,1].
            if not os.path.exists(label_path):
                return []
            items = []
            with open(label_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue # in questo modo se c'è una linea di label mal formata (non con 5 valori) la ignoriamo
                    cid, x, y, w, h = parts
                    cid = int(cid); x = float(x); y = float(y); w = float(w); h = float(h)
                    # ora dobbiamo assicurarci che x, y, w, e h siano numeri positivi e minori di 1 quindi il seguente codice:
                    x = min(max(x, 0.0), 1.0)
                    y = min(max(y, 0.0), 1.0)
                    w = min(max(w, 0.0), 1.0)
                    h = min(max(h, 0.0), 1.0)
                    items.append((cid, x, y, w, h))
            return items


    def __getitem__(self, i):
        img_path = self.images[i]
        stem = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(self.labels_dir, f"{stem}.txt")

        # apri e ridimensiona (PIL usa (width, height))
        image = Image.open(img_path).convert("RGB")
        W, H = self.image_size  # nel tuo codice IMAGE_SIZE = (W,H)
        image = image.resize((W, H), resample=Image.BILINEAR)

        # --- leggi annotazioni YOLO (global-normalized) ---
        items = self._load_labels(label_path)  # [(cid,x,y,w,h), ...]

        # prepara bbox in pixel (xyxy) per poter applicare affine come fai tu
        boxes_px = []
        for (cid, x, y, w, h) in items:
            cx = x * W; cy = y * H
            ww = w * W; hh = h * H
            x1 = cx - ww / 2; y1 = cy - hh / 2
            x2 = cx + ww / 2; y2 = cy + hh / 2
            boxes_px.append((cid, x1, y1, x2, y2))

        # --- augmentation (stessa logica della tua) ---
        x_shift = int((0.2 * random.random() - 0.1) * W)
        y_shift = int((0.2 * random.random() - 0.1) * H)
        scale = 1 + 0.2 * random.random()

        if self.augment:
            # immagine (può essere PIL)
            image = TF.affine(image, angle=0.0, scale=scale,
                              translate=(x_shift, y_shift), shear=0.0)
            image = TF.adjust_hue(image, 0.2 * random.random() - 0.1)
            image = TF.adjust_saturation(image, 0.2 * random.random() + 0.9)

            # bbox: applica scale+translate attorno al centro immagine
            cx0, cy0 = W / 2.0, H / 2.0
            new_boxes = []
            for (cid, x1, y1, x2, y2) in boxes_px:
                x1 = (x1 - cx0) * scale + cx0 + x_shift
                y1 = (y1 - cy0) * scale + cy0 + y_shift
                x2 = (x2 - cx0) * scale + cx0 + x_shift
                y2 = (y2 - cy0) * scale + cy0 + y_shift
                # clamp
                x1 = max(0.0, min(W - 1.0, x1)); y1 = max(0.0, min(H - 1.0, y1))
                x2 = max(0.0, min(W - 1.0, x2)); y2 = max(0.0, min(H - 1.0, y2))
                if x2 > x1 and y2 > y1:
                    new_boxes.append((cid, x1, y1, x2, y2))
            boxes_px = new_boxes

        # --- torna a normalized global (x,y,w,h ∈ [0,1]) ---
        items_aug = []
        for (cid, x1, y1, x2, y2) in boxes_px:
            ww = max(0.0, x2 - x1); hh = max(0.0, y2 - y1)
            cx = x1 + ww / 2; cy = y1 + hh / 2
            x = cx / W; y = cy / H; w = ww / W; h = hh / H
            if w > 0 and h > 0:
                x = min(max(x, 0.0), 1.0)
                y = min(max(y, 0.0), 1.0)
                w = min(max(w, 0.0), 1.0)
                h = min(max(h, 0.0), 1.0)
                items_aug.append((cid, x, y, w, h))

        # --- tensor + normalize (come fai tu) ---
        data = T.ToTensor()(image)        # (C,H,W) in [0,1]
        original_data = data.clone()      # per il plotting
        if self.normalize:
            data = TF.normalize(data, mean=[0.485, 0.456, 0.406],
                                      std=[0.229, 0.224, 0.225])

        # --- costruisci GT SxSx(C+5B) (GLOBAL-normalized!) ---
        depth = self.C + 5 * self.B
        ground_truth = torch.zeros((self.S, self.S, depth), dtype=torch.float32)

        boxes_per_cell = {}
        for (cid, x, y, w, h) in items_aug:
            if cid < 0 or cid >= self.C:
                continue
            col = int(x * self.S)
            row = int(y * self.S)
            if not (0 <= row < self.S and 0 <= col < self.S):
                continue

            # one-hot class
            one_hot = torch.zeros(self.C, dtype=torch.float32)
            one_hot[cid] = 1.0
            ground_truth[row, col, :self.C] = one_hot

            # bbox slot (max B per cella)
            k = boxes_per_cell.get((row, col), 0)
            if k < self.B:
                off = self.C + 5 * k
                ground_truth[row, col, off:off+5] = torch.tensor([x, y, w, h, 1.0], dtype=torch.float32)
                boxes_per_cell[(row, col)] = k + 1

        return data, ground_truth, original_data