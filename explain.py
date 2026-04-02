import numpy as np
from lime import lime_image
from skimage.segmentation import mark_boundaries
import matplotlib.pyplot as plt
from PIL import Image
import torch

from model import model, transform

def explain_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)

    explainer = lime_image.LimeImageExplainer()

    def batch_predict(images):
        images = torch.stack([transform(Image.fromarray(img)) for img in images])
        preds = model(images)
        return preds.detach().numpy()

    explanation = explainer.explain_instance(
        image_np,
        batch_predict,
        num_samples=500
    )

    temp, mask = explanation.get_image_and_mask(
        explanation.top_labels[0],
        positive_only=True,
        num_features=5
    )

    output_path = "static/outputs/explain.png"
    plt.imsave(output_path, mark_boundaries(temp / 255.0, mask))

    return output_path