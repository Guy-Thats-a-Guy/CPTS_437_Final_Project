from pathlib import Path
from typing import TypeAlias

import numpy as np
from PIL import Image, ImageOps


ImageInput: TypeAlias = str | Path | Image.Image | np.ndarray


def preprocess_data(
    data: list[ImageInput],
    size: tuple[int, int] = (224, 224),
) -> np.ndarray:
    """
    Load and preprocess images for the model.

    Each input can be an image path, a PIL Image, or a NumPy image array.
    Images are converted to grayscale, resized to ``size``, normalized to
    [-1, 1], and returned as one array with shape
    (number_of_images, height, width, 1).

    The first value is the pixels of the image, so using preprocessing_data[0] will give you the first image in the array.
    getting an individual pixel can be done by getting the xy coordinates of the pixel plus the channel:
    image = preprocessing_data[0]
    pixel_value = image[y, x, 0]  # for grayscale images, the channel is always 0
    """
    if not data:
        raise ValueError("Input data list is empty.")

    processed_images = []
    for image in data:
        #conver that arbitrary type  toa  pil image.
        pil_image = _as_pil_image(image)
        pil_image = pil_image.convert("L")  # convert to grayscale
        pil_image = ImageOps.fit(pil_image, size, Image.Resampling.LANCZOS) # resample the image to the desired size, instead of just resizing it, to avoid distortion.
        image_array = np.asarray(pil_image, dtype=np.float32) # convert to numpy array
        processed_images.append((image_array / 127.5) - 1.0) #normalize to [-1, 1]

    return np.stack(processed_images, axis=0)[..., np.newaxis] # stack the images together (nto actualt stack), use axis=0 to flatten the data to a single array, and add the channel dimension at the end for grayscale images. ([..., np.newaxis] adds a new axis at the end of the array, making it (number_of_images, height, width, 1) for grayscale images.)

#super simple function to convert an image input into a PIL Image. I wasn't sure the type for different ways of getig images, so I put a coule options in there.
def _as_pil_image(image: ImageInput) -> Image.Image:
    """Convert one supported image input into a PIL Image."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened_image:
            return opened_image.copy()
        
    raise TypeError(
        "Each image must be a path"
        f"received {type(image).__name__}."
    )
