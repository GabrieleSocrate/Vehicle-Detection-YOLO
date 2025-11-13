from Utilities import Utilities
import torch
import Configurations
from torch import nn
from torch.nn import functional as F

class SumSquaredErrorLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.l_coord = 5
        self.l_noobj = 0.5
        """
        λ_coord = 5 enfatizza la parte geometrica (posizione e dimensioni).
        𝜆_noobj = 0.5 riduce la penalizzazione dei box “senza oggetto” sulla confidenza (per non sovrastare il resto della loss, dato che sono moltissi
        """

    def forward(self, p, a):
        # Calculate IoU of each predicted bbox against the ground truth b. box
        iou = Utilities.get_iou(p, a)                     # (batch, S, S, B, B)
        max_iou = torch.max(iou, dim=-1)[0]     # (batch, S, S, B)
# prende, per ciascun box predetto, l’IoU migliore contro i Ground Truth disponibili

        # Get masks
        bbox_mask = Utilities.bbox_attr(a, 4) > 0.0
        """
        True dove la confidence è positiva (cioè c’è un oggetto),
        False dove la confidence è 0 (cioè non c’è).
        """
        p_template = Utilities.bbox_attr(p, 4) > 0.0
        """
        Fa esattamente lo stesso ma sulle predizioni del modello.
        bbox_attr(p,4) → prende le confidence predette per ogni box predetto
        Shape (batch, S, S, B_pred).
        Confronto > 0.0 → crea una maschera booleana che dice:
        per ogni cella e per ogni box, se il modello pensa che ci sia un oggetto (confidence > 0).
        """
        obj_i = bbox_mask[..., 0:1]         # 1 if grid I has any object at all
        responsible = torch.zeros_like(p_template).scatter_(       # (batch, S, S, B)
            -1,
            torch.argmax(max_iou, dim=-1, keepdim=True),                # (batch, S, S, B)
            value=1                         # 1 if bounding box is "responsible" for predicting the object
        )
        """
        max_iou è (batch,S,S,B_pred). argmax(..., dim=-1) individua, per ogni cella, quale predicted box ha l’IoU migliore → è il box “responsabile”.
        scatter_ costruisce un tensore one-hot (batch,S,S,B_pred) con 1 nel box responsabile e 0 altrove.
        """
        obj_ij = obj_i * responsible        # 1 if object exists AND bbox is responsible
        noobj_ij = ~obj_ij                  # Otherwise, confidence should be 0

        # XY position losses
        x_losses = mse_loss(
            obj_ij * Utilities.bbox_attr(p, 0),
            obj_ij * Utilities.bbox_attr(a, 0)
        )
        y_losses = mse_loss(
            obj_ij * Utilities.bbox_attr(p, 1),
            obj_ij * Utilities.bbox_attr(a, 1)
        )
       # annulla tutti i box non responsabili (0·valore = 0). Solo i box giusti contribuiscono alla loss.
        pos_losses = x_losses + y_losses
        # print('pos_losses', pos_losses.item())

        # Bbox dimension losses
        p_width = Utilities.bbox_attr(p, 2)
        a_width = Utilities.bbox_attr(a, 2)
        width_losses = mse_loss(
            obj_ij * torch.sign(p_width) * torch.sqrt(torch.abs(p_width) + Configurations.EPSILON),
            obj_ij * torch.sqrt(a_width)
        )
        p_height = Utilities.bbox_attr(p, 3)
        a_height = Utilities.bbox_attr(a, 3)
        height_losses = mse_loss(
            obj_ij * torch.sign(p_height) * torch.sqrt(torch.abs(p_height) + Configurations.EPSILON),
            obj_ij * torch.sqrt(a_height)
        )
        dim_losses = width_losses + height_losses
        # print('dim_losses', dim_losses.item())
        # È la scelta “classica” di YOLOv1: usare la radice riduce la sensibilità dell’errore per 
        # oggetti grandi e aumenta quella per oggetti piccoli, stabilizzando il training.

        # Confidence losses (target confidence is IoU)
        obj_confidence_losses = mse_loss(
            obj_ij * Utilities.bbox_attr(p, 4),
            obj_ij * torch.ones_like(max_iou)
        )
        # print('obj_confidence_losses', obj_confidence_losses.item())
        noobj_confidence_losses = mse_loss(
            noobj_ij * Utilities.bbox_attr(p, 4),
            torch.zeros_like(max_iou)
        )
        # print('noobj_confidence_losses', noobj_confidence_losses.item()

        # Classification losses
        class_losses = mse_loss(
            obj_i * p[..., :Configurations.C],
            obj_i * a[..., :Configurations.C]
        )
        # print('class_losses', class_losses.item())

        total = self.l_coord * (pos_losses + dim_losses) \
                + obj_confidence_losses \
                + self.l_noobj * noobj_confidence_losses \
                + class_losses
        return total / Configurations.BATCH_SIZE


def mse_loss(a, b):
    flattened_a = torch.flatten(a, end_dim=-2)
    """
    appiattisce tutte le dimensioni tranne l’ultima:
    (2, 3, 4) → (6, 4)
    PyTorch fonde insieme la prima e la seconda (2*3 = 6)
    L’ultima (4) rimane invariata.
    Perchè così mantengo i due Bounding Box separati
    """
    flattened_b = torch.flatten(b, end_dim=-2).expand_as(flattened_a)
    return F.mse_loss(
        flattened_a,
        flattened_b,
        reduction='sum' # teniamo solo il numeratore del MSE ovvero non divido per N
    )