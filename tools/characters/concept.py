# Separate each concept image's character from its grey background, and fill the background with the nearest character
# colour so a sample that lands just off the edge still gets the right colour.
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
IMG = { 'punk': '/mnt/user-data/uploads/16ced574-image.png', 'runner': '/mnt/user-data/uploads/8db061de-image.png', 'kid': '/mnt/user-data/uploads/9c21a3aa-image.png' }
def load(name):
    im = np.asarray(Image.open(IMG[name]).convert('RGB')).astype(np.float32)
    h, w, _ = im.shape
    border = np.r_[im[0], im[-1], im[:, 0], im[:, -1]]
    bg = np.median(border, 0)
    diff = np.sqrt(((im - bg) ** 2).sum(2))
    # background: connected to the border and close to its grey (with a soft vignette allowed)
    cand = diff < 28
    lab, _ = ndi.label(cand); edge_labels = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}
    bgmask = np.isin(lab, list(edge_labels))
    fg = ndi.binary_opening(~bgmask, iterations=2)
    lab2, n = ndi.label(fg); sizes = ndi.sum(fg, lab2, range(1, n + 1)); fg = lab2 == (np.argmax(sizes) + 1); fg = ndi.binary_fill_holes(fg)
    ys, xs = np.where(fg)
    # tighter outline from strongly different pixels (white soles can sit close to the grey)
    strong = diff > 45; rows = np.where(strong.sum(1) > 6)[0]; cols = np.where(strong.sum(0) > 6)[0]
    bb = (min(xs.min(), cols.min()), max(xs.max(), cols.max()), min(ys.min(), rows.min()), max(ys.max(), rows.max()))
    # shrink the mask a little before filling, so the soft shadow under the feet and edge halos don't spread
    core = ndi.binary_erosion(fg, iterations=2)
    _, (iy, ix) = ndi.distance_transform_edt(~core, return_indices=True)
    filled = im[iy, ix]
    return filled / 255.0, bb, fg
if __name__ == '__main__':
    for k in IMG:
        f, bb, fg = load(k); print(k, 'bbox', bb, 'fg share', round(fg.mean(), 3))
        Image.fromarray((fg * 255).astype(np.uint8)).save(f'/tmp/rig/mask_{k}.png')
