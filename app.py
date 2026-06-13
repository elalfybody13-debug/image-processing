from flask import Flask, render_template, request
import numpy as np
import skimage.io as io
from skimage import filters, morphology, util
from PIL import Image
import os

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ORIGINAL = os.path.join(UPLOAD_FOLDER, "original.png")
OUTPUT = os.path.join(UPLOAD_FOLDER, "output.png")

# ======================================================
# BASIC OPERATIONS
# ======================================================

def gray(img):
    if len(img.shape) < 3:
        return img

    return (
        0.3 * img[..., 0] +
        0.59 * img[..., 1] +
        0.11 * img[..., 2]
    ).astype(np.uint8)

def brighten(img):
    return np.clip(img + 50, 0, 255).astype(np.uint8)

def darken(img):
    return np.clip(img - 50, 0, 255).astype(np.uint8)

def complement(img):
    return 255 - img

def solarization(img):
    return np.where(img < 128, 255 - img, img).astype(np.uint8)

def stretch(img):

    img = img.astype(np.float32)

    mn = img.min()
    mx = img.max()

    return (
        (img - mn) /
        (mx - mn + 1e-8) * 255
    ).astype(np.uint8)

# ======================================================
# FILTERS
# ======================================================

def min_f(img):
    return filters.rank.minimum(img, np.ones((3, 3)))

def max_f(img):
    return filters.rank.maximum(img, np.ones((3, 3)))

def mean_f(img):
    return filters.rank.mean(img, np.ones((3, 3)))

def median_f(img):
    return filters.median(img, np.ones((3, 3)))

def gaussian(img):

    return (
        filters.gaussian(
            img,
            sigma=1,
            preserve_range=True
        )
    ).astype(np.uint8)

# ======================================================
# NOISE
# ======================================================

def sp_noise(img):

    noisy = util.random_noise(
        img,
        mode='s&p'
    )

    return (noisy * 255).astype(np.uint8)

# ======================================================
# MORPHOLOGY
# ======================================================

def erosion(img):
    return morphology.erosion(img, np.ones((3,3)))

def dilation(img):
    return morphology.dilation(img, np.ones((3,3)))

def opening(img):
    return morphology.opening(img, np.ones((3,3)))

def closing(img):
    return morphology.closing(img, np.ones((3,3)))

# ======================================================
# SEGMENTATION
# ======================================================

def otsu(img):

    t = filters.threshold_otsu(img)

    return (img >= t).astype(np.uint8) * 255

# ======================================================
# EDGE DETECTION
# ======================================================

def sobel(img):

    e = filters.sobel(img)

    return (
        e / e.max() * 255
    ).astype(np.uint8)

def laplacian(img):

    l = filters.laplace(img).astype(np.float32)

    l = np.abs(l)

    l = (
        l - l.min()
    ) / (
        l.max() + 1e-8
    )

    return (l * 255).astype(np.uint8)

# ======================================================
# SHARPENING
# ======================================================

def unsharp(img):

    blur = filters.gaussian(
        img,
        sigma=2,
        preserve_range=True
    )

    sharp = img.astype(np.float32) + (img - blur)

    return np.clip(
        sharp,
        0,
        255
    ).astype(np.uint8)

# ======================================================
# DITHERING
# ======================================================

def floyd(img):

    pil = Image.fromarray(img).convert(
        "1",
        dither=Image.FLOYDSTEINBERG
    )

    return np.array(pil).astype(np.uint8) * 255

# ======================================================
# MAIN ROUTE
# ======================================================

@app.route("/", methods=["GET", "POST"])
def index():

    original_path = None
    output_path = None

    if request.method == "POST":

        # upload image مرة واحدة
        if (
            "image" in request.files and
            request.files["image"].filename != ""
        ):

            file = request.files["image"]

            file.save(ORIGINAL)

        # لازم الصورة تكون موجودة
        if os.path.exists(ORIGINAL):

            img = io.imread(ORIGINAL)

            g = gray(img)

            f = request.form.get("filter")

            # ==========================================
            # APPLY FILTERS
            # ==========================================

            if f == "gray":
                res = g

            elif f == "bright":
                res = brighten(g)

            elif f == "dark":
                res = darken(g)

            elif f == "comp":
                res = complement(g)

            elif f == "solar":
                res = solarization(g)

            elif f == "stretch":
                res = stretch(g)

            elif f == "min":
                res = min_f(g)

            elif f == "max":
                res = max_f(g)

            elif f == "mean":
                res = mean_f(g)

            elif f == "median":
                res = median_f(g)

            elif f == "gauss":
                res = gaussian(g)

            elif f == "sp":
                res = sp_noise(g)

            elif f == "erosion":
                res = erosion(g)

            elif f == "dilation":
                res = dilation(g)

            elif f == "opening":
                res = opening(g)

            elif f == "closing":
                res = closing(g)

            elif f == "otsu":
                res = otsu(g)

            elif f == "sobel":
                res = sobel(g)

            elif f == "lap":
                res = laplacian(g)

            elif f == "unsharp":
                res = unsharp(g)

            elif f == "floyd":
                res = floyd(g)

            else:
                res = g

            Image.fromarray(res).save(OUTPUT)

    # ==================================================
    # SEND PATHS TO HTML
    # ==================================================

    if os.path.exists(ORIGINAL):

        original_path = "/" + ORIGINAL.replace("\\", "/")

    if os.path.exists(OUTPUT):

        output_path = "/" + OUTPUT.replace("\\", "/")

    return render_template(
        "index.html",
        original=original_path,
        output=output_path
    )

# ======================================================

if __name__ == "__main__":
    app.run(debug=True)