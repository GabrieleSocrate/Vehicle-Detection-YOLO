import Configurations 
import torch
import os
import json
from PIL import ImageDraw
import torchvision.transforms as T
from IPython.display import display 


class Utilities:
    
    def get_iou(p, a):  # p è la bounding box predetta invece a quella reale
        """Calculates the Intersection-over-Union between two boxes"""
        p_tl, p_br = Utilities.bbox_to_coords(p)   # (batch, S, S, B, 2)
        a_tl, a_br = Utilities.bbox_to_coords(a)
        # questi sono i vertici della bounding box

        # Largest top-left corner and smallest bottom-right corner give the intersection
        coords_join_size = (-1, -1, -1, Configurations.B, Configurations.B, 2)
        tl = torch.max(
            p_tl.unsqueeze(4).expand(coords_join_size),  # (batch, S, S, B, 1, 2) -> (batch, S, S, B, B, 2)
            # quindi aggiungo una dimensione dopo la quarta (1)
            # poi con expand espando 1 -> B per ottenere (-1, -1, -1, B, B, 2)
            # dove i -1 significano “lascia come è” per quelle dimensioni
            a_tl.unsqueeze(3).expand(coords_join_size)   # (batch, S, S, 1, B, 2) -> (batch, S, S, B, B, 2)
            # quindi aggiungo una dimensione dopo la terza (1)
            # poi con expand espando 1 -> B per ottenere (-1, -1, -1, B, B, 2)
            # dove i -1 significano che lascio quelle dimensioni come sono
        )
        br = torch.min(
            p_br.unsqueeze(4).expand(coords_join_size),
            a_br.unsqueeze(3).expand(coords_join_size)
        )

        """
        dobbiamo immaginarci 2 rettangoli parzialmente sovrapposti e sono situati su un piano cartesiano
        che ha l'origine in alto a sinistra. Per trovare l'intersezione individuiamo
        il rettangolo che ha come vertice alto a sinistra il massimo tra i vertici alti a sinistra delle
        due bounding box, ovvero quello più distante dall'origine (quindi quello più in basso a destra tra i due)
        mentre ha come vertice basso a destra il minimo tra i due vertici bassi a destra delle due bounding
        box, ovvero il più alto a sinistra tra i due (il più vicino all'origine)
        """
        intersection_sides = torch.clamp(br - tl, min=0.0)  # larghezza/altezza dell’intersezione, clamp per evitare negativi
        intersection = (
            intersection_sides[..., 0] * intersection_sides[..., 1]
        )  # (batch, S, S, B, B) — primo B=predette, secondo B=reali

        """
        intersection_sides[..., 0] → tensor delle larghezze, intersection_sides[..., 1] → tensor delle altezze
        Poi la moltiplicazione elemento per elemento (*) dà:
        intersection[b, i, j, k, l] = width[b, i, j, k, l] * height[b, i, j, k, l]
        """

        # per IoU = intersezione/unione devo calcolare l’unione → aree singole
        p_area = Utilities.bbox_attr(p, 2) * Utilities.bbox_attr(p, 3)                  # (batch, S, S, B) area predetta = w*h
        p_area = p_area.unsqueeze(4).expand_as(intersection)        # (batch, S, S, B, 1) -> (batch, S, S, B, B)

        a_area = Utilities.bbox_attr(a, 2) * Utilities.bbox_attr(a, 3)                  # (batch, S, S, B) area reale
        a_area = a_area.unsqueeze(3).expand_as(intersection)        # (batch, S, S, 1, B) -> (batch, S, S, B, B)

        union = p_area + a_area - intersection

        # Catch division-by-zero
        zero_unions = (union == 0.0)
        union[zero_unions] = Configurations.EPSILON      # evita divisione per zero
        intersection[zero_unions] = 0.0   # se l’unione è zero, l’intersezione è zero

        return intersection / union

    def bbox_to_coords(t):
        """Changes format of bounding boxes from [x, y, width, height] to ([x1, y1], [x2, y2])."""
        width = Utilities.bbox_attr(t, 2)
        x = Utilities.bbox_attr(t, 0)
        x1 = x - width / 2.0
        x2 = x + width / 2.0

        height = Utilities.bbox_attr(t, 3)
        y = Utilities.bbox_attr(t, 1)
        y1 = y - height / 2.0
        y2 = y + height / 2.0

        return torch.stack((x1, y1), dim=4), torch.stack((x2, y2), dim=4)

    """
    Il modello in output ha forma (batch, S, S, C + 5B).
    Con C classi e B box per cella, per ciascuna cella ci sono C probabilità + 5B attributi (x,y,w,h,conf)*B.
    """

    def scheduler_lambda(epoch):
        """A function that schedules the learning rate based on the epoch.
        Not strictly needed."""
        if epoch < Configurations.WARMUP_EPOCHS + 75:
            return 1
        elif epoch < Configurations.WARMUP_EPOCHS + 105:
            return 0.1
        else:
            return 0.01

    """
    INTUIZIONE LR scheduling: alto all’inizio (esplorazione), poi si riduce (convergenza fine).
    """

    def load_class_dict():
        if os.path.exists(Configurations.CLASSES_PATH):  # controlli se il file nel percorso CLASSES_PATH esiste
            with open(Configurations.CLASSES_PATH, 'r') as file:
                return json.load(file)
        # se non esiste lo crea e lo ritorna vuoto
        new_dict = {}
        Utilities.save_class_dict(new_dict)
        return new_dict

    def load_class_array():
        classes = Utilities.load_class_dict()  # {'car': 0, 'bus': 1, 'person': 2}
        result = [None for _ in range(len(classes))]
        for c, i in classes.items():
            result[i] = c
        """
        Inverte il mapping dict -> lista ordinata per indice.
        """
        return result

    def save_class_dict(obj):
        folder = os.path.dirname(Configurations.CLASSES_PATH)
        if not os.path.exists(folder):
            os.makedirs(folder)
        with open(Configurations.CLASSES_PATH, 'w') as file:
            json.dump(obj, file, indent=2)

    def get_dimensions(label):
        size = label['annotation']['size']
        return int(size['width']), int(size['height'])

    """
    Esempio tipico (Pascal VOC → JSON):
    label = {
      "annotation": {
        "size": {"width": "1280", "height": "720", "depth": "3"},
        "object":[{"name":"car","bndbox":{"xmin":"100","ymin":"200","xmax":"300","ymax":"400"}}]
      }
    }
    """

    def get_bounding_boxes(label):
        width, height = Utilities.get_dimensions(label)
        x_scale = Configurations.IMAGE_SIZE[0] / width
        y_scale = Configurations.IMAGE_SIZE[1] / height
        boxes = []
        objects = label['annotation']['object']
        for obj in objects:
            box = obj['bndbox']
            coords = (
                int(int(box['xmin']) * x_scale),  # xmin → x sinistra
                int(int(box['xmax']) * x_scale),  # xmax → x destra
                int(int(box['ymin']) * y_scale),  # ymin → y alto
                int(int(box['ymax']) * y_scale)   # ymax → y basso
            )
            name = obj['name']
            boxes.append((name, coords))
        return boxes
    
    def bbox_attr(data, i):
        """Returns the i-th attribute of each bounding box in data."""
        attr_start = Configurations.C + i
        return data[..., attr_start::5]

    """
    I primi C elementi sono le probabilità di classe.
    Poi, a blocchi di 5, ci sono gli attributi delle B bounding box: [x, y, w, h, conf].
    Con slicing ::5 si estraggono tutti gli i-esimi attributi delle box.
    """

    def scale_bbox_coord(coord, center, scale):
        return ((coord - center) * scale) + center

    """
    Se scale < 1 → contrai; se scale > 1 → espandi rispetto al centro.
    """

    def get_overlap(a, b):
        """Returns proportion overlap between two boxes in the form (tl, width, height, confidence, class).
        tl is the top-left corner (pair of coordinates)."""
        a_tl, a_width, a_height, _, _ = a
        b_tl, b_width, b_height, _, _ = b

        i_tl = (
            max(a_tl[0], b_tl[0]),
            max(a_tl[1], b_tl[1])
        )
        i_br = (
            min(a_tl[0] + a_width, b_tl[0] + b_width),
            min(a_tl[1] + a_height, b_tl[1] + b_height),
        )

        intersection = max(0, i_br[0] - i_tl[0]) * max(0, i_br[1] - i_tl[1])
        # evita negativi
        a_area = a_width * a_height
        b_area = b_width * b_height

        a_intersection = b_intersection = intersection
        if a_area == 0:
            a_intersection = 0
            a_area = Configurations.EPSILON
        if b_area == 0:
            b_intersection = 0
            b_area = Configurations.EPSILON

        return torch.max(
            a_intersection / a_area,
            b_intersection / b_area
        ).item()  # sovrapposizione relativa massima

    def plot_boxes(data, labels, classes, color='orange', min_confidence=0.2, max_overlap=0.5, file=None):
        """Plots bounding boxes on the given image (data) based on the labels.
        The image is displayed, or saved to file if file argument is set."""
        grid_size_x = data.size(dim=2) /Configurations.S   # larghezza cella
        grid_size_y = data.size(dim=1) / Configurations.S   # altezza cella
        m = labels.size(dim=0)
        n = labels.size(dim=1)               # m,n sono le dimensioni della griglia (S×S)

        bboxes = []
        for i in range(m):
            for j in range(n):
                for k in range((labels.size(dim=2) - Configurations.C) // 5):
                    """
                    labels.size(dim=2) = C + 5B → (labels.size(dim=2) - C) // 5 = B
                    """
                    bbox_start = 5 * k + Configurations.C
                    bbox_end = 5 * (k + 1) + Configurations.C
                    bbox = labels[i, j, bbox_start:bbox_end]  # [x,y,w,h,conf] della k-esima box

                    class_index = torch.argmax(labels[i, j, :Configurations.C]).item()
                    confidence = labels[i, j, class_index].item() * bbox[4].item()  # pr(c) * IoU

                    if confidence > min_confidence:
                        width = bbox[2] * Configurations.IMAGE_SIZE[0]
                        height = bbox[3] * Configurations.IMAGE_SIZE[1]
                        # da normalizzato a pixel
                        tl = (
                            bbox[0] * Configurations.IMAGE_SIZE[0] + j * grid_size_x - width / 2,
                            bbox[1] * Configurations.IMAGE_SIZE[1] + i * grid_size_y - height / 2
                        )
                        bboxes.append([tl, width, height, confidence, class_index])

        # Ordina per confidenza decrescente (utile per NMS)
        bboxes = sorted(bboxes, key=lambda x: x[3], reverse=True)

        # IoU tra ogni coppia di box
        num_boxes = len(bboxes)
        iou = [[0 for _ in range(num_boxes)] for _ in range(num_boxes)]
        for i in range(num_boxes):
            for j in range(num_boxes):
                iou[i][j] = Utilities.get_overlap(bboxes[i], bboxes[j])

        # Non-Max Suppression e render
        image = T.ToPILImage()(data)
        draw = ImageDraw.Draw(image)
        discarded = set()

        for i in range(num_boxes):
            if i not in discarded:
                tl, width, height, confidence, class_index = bboxes[i]

                # Scarta box della stessa classe troppo sovrapposte
                for j in range(num_boxes):
                    other_class = bboxes[j][4]
                    if j != i and other_class == class_index and iou[i][j] > max_overlap:
                        discarded.add(j)

                # Disegna
                draw.rectangle((tl, (tl[0] + width, tl[1] + height)), outline=color)
                text_pos = (max(0, tl[0]), max(0, tl[1] - 11))
                text = f'{classes[class_index]} {round(confidence * 100, 1)}%'
                text_bbox = draw.textbbox(text_pos, text)
                draw.rectangle(text_bbox, fill=color)
                draw.text(text_pos, text)

        if file is None:
            # Mostra direttamente (es. in Jupyter/VS Code); richiede `from IPython.display import display`
            display(image)
        else:
            output_dir = os.path.dirname(file)
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
            if not file.endswith('.png'):
                file += '.png'
            image.save(file)
