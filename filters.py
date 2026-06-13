import numpy as np
import matplotlib.pyplot as plt
import skimage.io as io
from skimage import util
from PIL import Image



IMAGE_PATH = "cat.jpg"

def load_image(path):
    return io.imread(path)



def rgb_to_gray(img):

    if len(img.shape) < 3:
        return img

    gray = (
        0.3 * img[...,0] +
        0.59 * img[...,1] +
        0.11 * img[...,2]
    )

    return gray.astype(np.uint8)



def brighten(img, v=50):

    output = img.astype(np.int32) + v

    output = np.clip(output, 0, 255)

    return output.astype(np.uint8)

def darken(img, v=50):

    output = img.astype(np.int32) - v

    output = np.clip(output, 0, 255)

    return output.astype(np.uint8)

def complement(img):

    return 255 - img

def solarization(img, t=128):

    output = np.where(img < t, 255 - img, img)

    return output.astype(np.uint8)



def stretch(img):

    img = img.astype(np.float32)

    mn = img.min()
    mx = img.max()

    if mx - mn == 0:
        return img.astype(np.uint8)

    stretched = ((img - mn) / (mx - mn)) * 255

    return stretched.astype(np.uint8)



def pad_image(img, pad=1):

    h, w = img.shape

    padded = np.zeros((h + 2*pad, w + 2*pad), dtype=np.uint8)

    padded[pad:h+pad, pad:w+pad] = img

    return padded


def min_filter(img):

    padded = pad_image(img, 1)

    h, w = img.shape

    output = np.zeros_like(img)

    for i in range(h):
        for j in range(w):

            window = padded[i:i+3, j:j+3]

            output[i,j] = np.min(window)

    return output


def max_filter(img):

    padded = pad_image(img, 1)

    h, w = img.shape

    output = np.zeros_like(img)

    for i in range(h):
        for j in range(w):

            window = padded[i:i+3, j:j+3]

            output[i,j] = np.max(window)

    return output



def mean_filter(img):

    padded = pad_image(img, 1)

    h, w = img.shape

    output = np.zeros_like(img)

    for i in range(h):
        for j in range(w):

            window = padded[i:i+3, j:j+3]

            output[i,j] = np.mean(window)

    return output.astype(np.uint8)



def median_filter(img):

    padded = pad_image(img, 1)

    h, w = img.shape

    output = np.zeros_like(img)

    for i in range(h):
        for j in range(w):

            window = padded[i:i+3, j:j+3]

            output[i,j] = np.median(window)

    return output.astype(np.uint8)


def gaussian_filter(img):

    kernel = np.array([
        [1,2,1],
        [2,4,2],
        [1,2,1]
    ]) / 16

    padded = pad_image(img, 1)

    h, w = img.shape

    output = np.zeros((h,w), dtype=np.float32)

    for i in range(h):
        for j in range(w):

            window = padded[i:i+3, j:j+3]

            value = np.sum(window * kernel)

            output[i,j] = value

    return output.astype(np.uint8)



def salt_pepper(img):

    noisy = util.random_noise(img, mode='s&p')

    return (noisy * 255).astype(np.uint8)



def erosion(img):

    padded = pad_image(img, 1)

    h, w = img.shape

    output = np.zeros_like(img)

    for i in range(h):
        for j in range(w):

            window = padded[i:i+3, j:j+3]

            output[i,j] = np.min(window)

    return output

def dilation(img):

    padded = pad_image(img, 1)

    h, w = img.shape

    output = np.zeros_like(img)

    for i in range(h):
        for j in range(w):

            window = padded[i:i+3, j:j+3]

            output[i,j] = np.max(window)

    return output

def opening(img):

    eroded = erosion(img)

    opened = dilation(eroded)

    return opened

def closing(img):

    dilated = dilation(img)

    closed = erosion(dilated)

    return closed



def otsu(img):

    hist = np.zeros(256)

    for pixel in img.flatten():
        hist[pixel] += 1

    total = img.size

    sum_total = 0

    for i in range(256):
        sum_total += i * hist[i]

    sum_bg = 0
    weight_bg = 0
    max_var = 0
    threshold = 0

    for t in range(256):

        weight_bg += hist[t]

        if weight_bg == 0:
            continue

        weight_fg = total - weight_bg

        if weight_fg == 0:
            break

        sum_bg += t * hist[t]

        mean_bg = sum_bg / weight_bg

        mean_fg = (sum_total - sum_bg) / weight_fg

        variance = (
            weight_bg *
            weight_fg *
            (mean_bg - mean_fg) ** 2
        )

        if variance > max_var:
            max_var = variance
            threshold = t

    binary = np.where(img >= threshold, 255, 0)

    return binary.astype(np.uint8)



def sobel_filter(img):

    gx = np.array([
        [-1,0,1],
        [-2,0,2],
        [-1,0,1]
    ])

    gy = np.array([
        [-1,-2,-1],
        [0,0,0],
        [1,2,1]
    ])

    padded = pad_image(img, 1)

    h, w = img.shape

    output = np.zeros((h,w), dtype=np.float32)

    for i in range(h):
        for j in range(w):

            window = padded[i:i+3, j:j+3]

            sx = np.sum(window * gx)

            sy = np.sum(window * gy)

            magnitude = np.sqrt(sx**2 + sy**2)

            output[i,j] = magnitude

    output = output / output.max() * 255

    return output.astype(np.uint8)



def laplacian_filter(img):

    kernel = np.array([
        [0,-1,0],
        [-1,4,-1],
        [0,-1,0]
    ])

    padded = pad_image(img, 1)

    h, w = img.shape

    output = np.zeros((h,w), dtype=np.float32)

    for i in range(h):
        for j in range(w):

            window = padded[i:i+3, j:j+3]

            value = np.sum(window * kernel)

            output[i,j] = abs(value)

    output = output / output.max() * 255

    return output.astype(np.uint8)



def unsharp_mask(img):

    blurred = gaussian_filter(img)

    sharp = img.astype(np.float32) + (
        img.astype(np.float32) -
        blurred.astype(np.float32)
    )

    sharp = np.clip(sharp, 0, 255)

    return sharp.astype(np.uint8)


def floyd_steinberg(img):

    pil = Image.fromarray(img)

    dithered = pil.convert(
        "1",
        dither=Image.FLOYDSTEINBERG
    )

    return np.array(dithered).astype(np.uint8) * 255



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



fig, ax = plt.subplots(5, 5, figsize=(18,18))

for i, (img, title) in enumerate(images):

    r, c = divmod(i, 5)

    ax[r,c].imshow(img, cmap='gray')

    ax[r,c].set_title(title)

    ax[r,c].axis("off")

plt.tight_layout()

plt.show()