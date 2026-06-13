import numpy as np
import matplotlib.pyplot as plt
import skimage.io as io
from skimage import filters, morphology, util
from PIL import Image

# ==========================================================
# LOAD IMAGE
# ==========================================================

IMAGE_PATH = "cat.jpg"

def load_image(path):
    return io.imread(path)

# ==========================================================
# GRAYSCALE
# ==========================================================

def rgb_to_gray(img):
    if len(img.shape) < 3:
        return img
    return (0.3 * img[...,0] + 0.59 * img[...,1] + 0.11 * img[...,2]).astype(np.uint8)

# ==========================================================
# POINT OPERATIONS
# ==========================================================

def brighten(img, v=50):
    return np.clip(img.astype(np.int32) + v, 0, 255).astype(np.uint8)

def darken(img, v=50):
    return np.clip(img.astype(np.int32) - v, 0, 255).astype(np.uint8)

def complement(img):
    return 255 - img

def solarization(img, t=128):
    return np.where(img < t, 255 - img, img).astype(np.uint8)

# ==========================================================
# HISTOGRAM STRETCHING
# ==========================================================

def stretch(img):
    img = img.astype(np.float32)
    mn, mx = img.min(), img.max()
    if mx - mn == 0:
        return img.astype(np.uint8)
    return ((img - mn) / (mx - mn + 1e-8) * 255).astype(np.uint8)

# ==========================================================
# FILTERS
# ==========================================================

def min_filter(img):
    return filters.rank.minimum(img, np.ones((3,3)))

def max_filter(img):
    return filters.rank.maximum(img, np.ones((3,3)))

def mean_filter(img):
    return filters.rank.mean(img, np.ones((3,3)))

def median_filter(img):
    return filters.median(img, np.ones((3,3)))

def gaussian_filter(img):
    return (filters.gaussian(img, sigma=1, preserve_range=True)).astype(np.uint8)

# ==========================================================
# NOISE
# ==========================================================

def salt_pepper(img):
    noisy = util.random_noise(img, mode='s&p')
    return (noisy * 255).astype(np.uint8)

# ==========================================================
# MORPHOLOGY
# ==========================================================

def erosion(img):
    return morphology.erosion(img, np.ones((3,3)))

def dilation(img):
    return morphology.dilation(img, np.ones((3,3)))

def opening(img):
    return morphology.opening(img, np.ones((3,3)))

def closing(img):
    return morphology.closing(img, np.ones((3,3)))

# ==========================================================
# SEGMENTATION
# ==========================================================

def otsu(img):
    t = filters.threshold_otsu(img)
    return (img >= t).astype(np.uint8) * 255

# ==========================================================
# EDGE + SHARPENING (FIXED LAPLACIAN)
# ==========================================================

def sobel_filter(img):
    edges = filters.sobel(img)
    return (edges / edges.max() * 255).astype(np.uint8)

def laplacian_filter(img):
    lap = filters.laplace(img).astype(np.float32)

    lap = np.abs(lap)

    lap = lap - lap.min()
    lap = lap / (lap.max() + 1e-8)

    return (lap * 255).astype(np.uint8)

def unsharp_mask(img):
    blurred = filters.gaussian(img, sigma=2, preserve_range=True)
    sharp = img.astype(np.float32) + (img - blurred)
    return np.clip(sharp, 0, 255).astype(np.uint8)

# ==========================================================
# DITHERING
# ==========================================================

def floyd_steinberg(img):
    pil = Image.fromarray(img).convert("1", dither=Image.FLOYDSTEINBERG)
    return np.array(pil).astype(np.uint8) * 255

# ==========================================================
# MAIN
# ==========================================================

original = load_image(IMAGE_PATH)
gray = rgb_to_gray(original)

images = [
    (original, "Original"),
    (gray, "Gray"),
    (brighten(gray), "Brighten"),
    (darken(gray), "Darken"),
    (complement(gray), "Complement"),
    (solarization(gray), "Solarization"),
    (stretch(gray), "Stretch"),
    (min_filter(gray), "Min Filter"),
    (max_filter(gray), "Max Filter"),
    (mean_filter(gray), "Mean Filter"),
    (median_filter(gray), "Median Filter"),
    (gaussian_filter(gray), "Gaussian"),
    (salt_pepper(gray), "Salt & Pepper"),
    (erosion(gray), "Erosion"),
    (dilation(gray), "Dilation"),
    (opening(gray), "Opening"),
    (closing(gray), "Closing"),
    (otsu(gray), "Otsu"),
    (sobel_filter(gray), "Sobel"),
    (laplacian_filter(gray), "Laplacian"),
    (unsharp_mask(gray), "Unsharp"),
    (floyd_steinberg(gray), "Floyd Dithering")
]

# ==========================================================
# DISPLAY
# ==========================================================

fig, ax = plt.subplots(5, 5, figsize=(18, 18))

for i, (img, title) in enumerate(images):
    r, c = divmod(i, 5)
    ax[r, c].imshow(img, cmap='gray')
    ax[r, c].set_title(title)
    ax[r, c].axis("off")

plt.tight_layout()
plt.show()