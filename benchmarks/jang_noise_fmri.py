'''
This script tests the accuracy of ANNs on fourier and gaussian noise
'''

import os
import os.path as op
import glob
import gc
import numpy as np
import pandas as pd
from types import SimpleNamespace
from itertools import product as itp
from tqdm import tqdm
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
from PIL import Image
import pickle as pkl
from scipy import special
from scipy import io
from scipy.optimize import curve_fit
from scipy.optimize import OptimizeWarning
import warnings
import h5py
import torch
import torchvision.transforms.v2 as transforms
import torchvision
from torchvision.utils import save_image
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from torch import float32
from utils import now, insert_cycle, MODEL_BASE
from utils.accuracy import accuracy
from utils.AverageMeter import AverageMeter
from utils.math_functions import sigmoid
from utils.get_activations import get_activations
from utils.get_trained_model import get_trained_model
from utils.Noise import Noise
from utils.CustomDataset import CustomDataset
from utils.get_transform import get_transform
from utils.load_benchmark_scores import load_benchmark_scores
from utils.plot_utils import custom_defaults

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=OptimizeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

np.random.seed(42)

DATASET_BASE = op.expanduser('~/Datasets/Jang-Noise/fmri')
ROIS = ['V1', 'V2', 'V3', 'V4', 'LOC', 'FFA', 'PPA', 'EVC', 'HVC']
NOISE_TYPES = ['clear', 'fourier', 'gaussian']
IMAGE_ORDER = [
    'brown bear, bruin, Ursus arctos/ILSVRC2012_val_00020362.JPEG',
    'brown bear, bruin, Ursus arctos/ILSVRC2012_val_00031645.JPEG',
    'bison/ILSVRC2012_val_00035245.JPEG',
    'bison/ILSVRC2012_val_00048511.JPEG',
    'African elephant, Loxodonta africana/ILSVRC2012_val_00001177.JPEG',
    'African elephant, Loxodonta africana/ILSVRC2012_val_00030840.JPEG',
    'hare/ILSVRC2012_val_00004064.JPEG',
    'hare/ILSVRC2012_val_00025005.JPEG',
    'jeep, landrover/ILSVRC2012_val_00029922.JPEG',
    'jeep, landrover/ILSVRC2012_val_00036304.JPEG',
    'sports car, sport car/ILSVRC2012_val_00001247.JPEG',
    'sports car, sport car/ILSVRC2012_val_00006285.JPEG',
    'table lamp/ILSVRC2012_val_00001055.JPEG',
    'table lamp/ILSVRC2012_val_00017818.JPEG',
    'teapot/ILSVRC2012_val_00033663.JPEG',
    'teapot/ILSVRC2012_val_00035011.JPEG',
]
OBJ_CLASSES = list(set([i.split('/')[0] for i in IMAGE_ORDER]))
RES_DIR = 'benchmarking/noise_fmri'
NOISE_ORDER = ['clear', 'gaussian', 'fourier']  # order of images on disk
IMAGE_SETS = ['all'] + NOISE_ORDER  # subsets of images for RSM comparisons
N_IMG = len(IMAGE_ORDER) * len(NOISE_TYPES)


def get_RSM_mask(image_set='all'):

    """ Returns a flattened boolean mask selecting the RSM cells to compare.
    Diagonal cells are always excluded. Images are ordered as saved by
    make_dataset (NOISE_ORDER): 16 clear, 16 gaussian, then 16 fourier.
    """

    in_set = np.ones(N_IMG, dtype=bool) if image_set == 'all' else \
        np.repeat(np.array(NOISE_ORDER) == image_set, len(IMAGE_ORDER))
    mask = np.outer(in_set, in_set) & ~np.eye(N_IMG, dtype=bool)
    return mask.flatten()


def make_dataset(overwrite=False, num_procs=1):

    """ This dataset contains the fMRI human-alignment benchmark from the Jang and Tong 2021 PLOS Comp. Bio. paper.
    """

    """ noise ceiling for fMRI responses """
    nc_path = f'{DATASET_BASE}/noise_ceiling.csv'
    if not op.isfile(nc_path) or overwrite or \
            'image_set' not in pd.read_csv(nc_path).columns:

        rsms = np.load(f'{DATASET_BASE}/human_RSMs.npy')
        nc = pd.DataFrame()
        for image_set, (r, roi) in itp(IMAGE_SETS, enumerate(ROIS)):
            RSM_mask = get_RSM_mask(image_set)
            uppers, lowers = [], []
            for s in range(rsms.shape[0]):
                ind_rsm = rsms[s, r].flatten()[RSM_mask]

                # lower bound: individual vs remaining group
                rem_grp_rsm = np.delete(rsms[:, r], s, 0).mean(0).flatten()[RSM_mask]
                lowers.append(np.corrcoef(ind_rsm, rem_grp_rsm)[0, 1])

                # upper bound: individual vs entire group
                grp_rsm = rsms[:, r].mean(0).flatten()[RSM_mask]
                uppers.append(np.corrcoef(ind_rsm, grp_rsm)[0, 1])

            nc = pd.concat([nc, pd.DataFrame({
                'image_set': [image_set],
                'ROI': [roi],
                'lower': [np.mean(lowers)],
                'upper': [np.mean(uppers)]
            })])
        nc.to_csv(nc_path, index=False)


    """ plot RSM masks for visual inspection """
    masks_path = f'{DATASET_BASE}/RSM_masks.png'
    if not op.isfile(masks_path) or overwrite:
        n_per_set = len(IMAGE_ORDER)
        ticks = np.arange(len(NOISE_ORDER)) * n_per_set + n_per_set / 2 - .5
        fig, axes = plt.subplots(1, len(IMAGE_SETS), figsize=(12, 3.4))
        for ax, image_set in zip(axes, IMAGE_SETS):
            mask = get_RSM_mask(image_set).reshape((N_IMG, N_IMG))
            ax.imshow(mask, cmap='gray', vmin=0, vmax=1, interpolation='none')
            for b in np.arange(1, len(NOISE_ORDER)) * n_per_set - .5:
                ax.axhline(b, color='tab:red', linewidth=.5)
                ax.axvline(b, color='tab:red', linewidth=.5)
            ax.set_xticks(ticks, NOISE_ORDER)
            ax.set_yticks(ticks, NOISE_ORDER, rotation=90, va='center')
            ax.tick_params(length=0)
            ax.set_title(f'{image_set} ({mask.sum()} cells)')
        fig.suptitle('RSM masks (white = compared)')
        fig.tight_layout()
        fig.savefig(masks_path, dpi=150)
        plt.close(fig)


    """ make test images """

    # get clear images from imagenet, apply cropping / greyscale, save out
    out_dir = f'{DATASET_BASE}/stimuli/all_ordered'
    if len(glob.glob(f'{out_dir}/*.png')) < 48:

        transform = transforms.Compose([
            transforms.ToImage(),
            transforms.ToDtype(float32, scale=True),
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.Grayscale(num_output_channels=3),
        ])
        to_pil = transforms.ToPILImage()
        to_tensor = transforms.ToTensor()

        # clear images
        clear_images = []
        for i, image in enumerate(IMAGE_ORDER):
            object_path = f'{DATASET_BASE}/stimuli/orig/{image}'
            object_img = transform(Image.open(object_path))
            clear_images.append(object_img)
            save_image(object_img, f'{out_dir}/{i:02}__clear__{op.basename(object_path).split(".")[0]}.png')
        clear_image_paths = sorted(glob.glob(f'{out_dir}/*clear*.png'))

        # get Fourier amplitude spectrum of clear images
        dataset = CustomDataset(clear_image_paths, transform=transform)
        loader = DataLoader(dataset, batch_size=50, shuffle=False, num_workers=num_procs)
        magnitudes = []
        with tqdm(loader) as tepoch:
            for images in tepoch:
                magnitudes_batch = []
                for image in images:
                    magnitudes_batch.append(torch.fft.fft2(image.mean(0)))
                magnitude_batch = torch.stack(magnitudes_batch).abs().mean(0)
                magnitudes.append(magnitude_batch)
        magnitude = torch.stack(magnitudes).mean(0)

        ssnr = 0.4
        for i, path in enumerate(clear_image_paths):

            # Gaussian noise image
            signal = to_tensor(Image.open(path))
            noise = torch.normal(0, 1 / 6, signal.shape[1:])
            noise = torch.stack([noise] * 3, 0)
            image, noise = image.clone(), noise.clone()
            signal = (signal - 0.5) * ssnr + 0.5
            noise = noise * (1 - ssnr)
            image = torch.clamp(signal + noise, 0, 1)
            save_image(image, path.replace('clear', 'gaussian').replace(f'{i:02}__', f'{i+16:02}__'))

            # Fourier noise image
            signal = to_tensor(Image.open(path))
            image_fft = np.fft.fft2(signal[0])
            image_fft_phase = np.angle(image_fft)
            # np.random.shuffle(image_fft_phase) # wrong! only does 1st dim
            np.random.shuffle(image_fft_phase.flat)  # correct way to do it
            image_fft_shuffled = np.multiply(
                magnitude, np.exp(1j * image_fft_phase))
            noise = abs(np.fft.ifft2(image_fft_shuffled))
            noise = (noise - np.min(noise)) / (
                    np.max(noise) - np.min(noise))
            noise = torch.tensor(noise) - 0.5
            noise = torch.stack([noise] * 3, 0)
            image, noise = image.clone(), noise.clone()
            signal = (signal - 0.5) * ssnr + 0.5
            noise = noise * (1 - ssnr)
            image = torch.clamp(signal + noise, 0, 1)
            save_image(image, path.replace('clear', 'fourier').replace(f'{i:02}__', f'{i + 32:02}__'))


def list_images():
    return sorted(glob.glob(f'{DATASET_BASE}/stimuli/all_ordered/*.png'))


def get_human_rsms():
    return np.load(f'{DATASET_BASE}/human_RSMs.npy')


def calculate_RSM(responses):

    """ Calculates an RSM from a 2D (image x unit) response array, following
    RSA_dataset.calculate_RSM in occlusion_fMRI.py with norm='all-conds',
    norm_method='z-score' and similarity='pearson'.
    """

    # remove channels that are empty across all conditions
    responses = responses[:, ~np.all(responses == 0, axis=0)]

    # z-score each channel using summary statistics across all conditions,
    # removing channels with no variance
    std = responses.std(axis=0, keepdims=True)
    good_channels = std.squeeze(0) != 0
    responses = responses[:, good_channels]
    responses_norm = (responses - responses.mean(axis=0, keepdims=True)) / \
        std[:, good_channels]

    # pearson correlation between image response patterns
    return np.corrcoef(responses_norm)


def plot_RSM(RSM, outpath, title='', vmin=-1, vmax=1, cmap='rainbow',
             measure='pearson correlation'):

    """ Plots an RSM, following RSA.plot_RSM used by occlusion_fMRI.py, with
    the image types (noise conditions) labelled along each axis.
    """

    os.makedirs(op.dirname(outpath), exist_ok=True)
    n_img = RSM.shape[0]
    block_size = n_img // len(NOISE_ORDER)
    block_centres = np.arange(len(NOISE_ORDER)) * block_size + \
        block_size / 2 - .5

    with plt.rc_context(custom_defaults):
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        im = ax.imshow(RSM, vmin=vmin, vmax=vmax, cmap=cmap)
        for b in np.arange(1, len(NOISE_ORDER)) * block_size - .5:
            ax.axhline(b, color='white', linewidth=1)
            ax.axvline(b, color='white', linewidth=1)
        ax.tick_params(**{'length': 0})
        ax.set_xticks(block_centres, NOISE_ORDER)
        ax.set_yticks(block_centres, NOISE_ORDER, rotation=90, va='center')
        ax.spines['top'].set_visible(True)
        ax.spines['right'].set_visible(True)
        cbar = fig.colorbar(im, fraction=0.0453)
        cbar.set_label(measure)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(outpath)
        plt.close(fig)


@torch.no_grad()
def score_model(model_dir, architecture, batch_size, roi_layers=None, m=0,
                total_models=0, num_procs=1, overwrite=False,
                layers=('output',)):

    """ Extracts responses from model layers to the images in list_images(),
    calculates an RSM for each layer/cycle, and correlates it with each
    subject's (and the group mean) RSM in the ROIs specified for that layer.
    Comparisons are made across all images and within each noise type, always
    excluding the diagonal.

    roi_layers: dict mapping ROIs (keys) to model layer(s) (values, string or
        list). Each layer is only compared with the ROIs it is listed under.
        ROIs not in this benchmark (see ROIS) are ignored. If None or empty,
        every layer in 'layers' is compared with every ROI.
    """

    results_dir = op.join(MODEL_BASE, model_dir, RES_DIR)
    os.makedirs(results_dir, exist_ok=True)
    results_path = f'{results_dir}/RSA.csv'
    rsms_path = f'{results_dir}/RSMs.pkl'

    # determine which (ROI, layer) pairs to compare
    if not roi_layers:
        layers = [layers] if type(layers) is str else list(layers)
        roi_layers = {roi: layers for roi in ROIS}
    roi_layers = {roi: [ls] if type(ls) is str else list(ls)
                  for roi, ls in roi_layers.items() if roi in ROIS}
    pairs = [(roi, layer) for roi in ROIS for layer in roi_layers.get(roi, [])]
    if not len(pairs):
        print(f'{now()} | No layers specified for Jang-Noise fMRI ROIs, '
              f'skipping {model_dir}')
        return False

    # load previous results, determine which pairs still need running
    if not op.isfile(results_path):
        prev_results, model_rsms = pd.DataFrame(), {}
    else:
        prev_results = pd.read_csv(results_path)
        if 'image_set' not in prev_results.columns:  # old format, rerun all
            prev_results = pd.DataFrame(columns=['layer', 'ROI'])
        model_rsms = pkl.load(open(rsms_path, 'rb')) if \
            op.isfile(rsms_path) else {}
        prev_pairs = list(zip(prev_results.ROI, prev_results.layer))
        if overwrite:
            prev_results = prev_results[[p not in pairs for p in prev_pairs]]
            prev_pairs = list(zip(prev_results.ROI, prev_results.layer))
        pairs = [p for p in pairs if p not in set(prev_pairs)]
        if not len(pairs):
            return False
    layers = list(dict.fromkeys(layer for _, layer in pairs))
    layer_rois = {layer: [roi for roi, l in pairs if l == layer]
                  for layer in layers}

    print(f'{now()} | Measuring responses for Jang-Noise fMRI stimuli, '
          f'model: {m + 1}/{total_models} at {model_dir}, '
          f'layers: {layer_rois}')

    # get responses to test images
    images = list_images()
    assert len(images) == N_IMG, f'Expected {N_IMG} images, found {len(images)}'
    assert all(f'__{noise}__' in op.basename(images[i]) for i, noise in
               enumerate(np.repeat(NOISE_ORDER, len(IMAGE_ORDER))))
    model = get_trained_model(model_dir, architecture, True, layers)
    activations = get_activations(
        model, architecture, images, num_workers=num_procs,
        shuffle=False, batch_size=batch_size, layers=layers,
        transform=get_transform(architecture, model_dir))

    # flatten spatial dims of feedforward conv layers so insert_cycle works
    activations = {layer: activs.reshape((len(images), -1)) if (
        type(activs) is not dict and len(activs.shape) > 3) else activs
        for layer, activs in activations.items()}
    activations = insert_cycle(activations)

    # human data
    human_rsms = get_human_rsms()  # subject x ROI x image x image

    new_results = pd.DataFrame()
    for layer, cycles in activations.items():
        for cycle, activs in cycles.items():

            # calculate model RSM
            model_rsm = calculate_RSM(
                np.asarray(activs, dtype=np.float64).reshape((N_IMG, -1)))
            model_rsms[f'{layer}_{cycle}'] = model_rsm
            plot_RSM(model_rsm, f'{results_dir}/RSMs/{layer}_{cycle}.png',
                     title=f'layer: {layer}, cycle: {cycle}')

            # compare with human RSMs for each image set, excluding diagonal
            for image_set in IMAGE_SETS:
                RSM_mask = get_RSM_mask(image_set)
                pred_RSM_flat = model_rsm.flatten()[RSM_mask]
                for roi in layer_rois[layer]:
                    r = ROIS.index(roi)
                    for level in ['ind', 'group']:
                        roi_rsms = human_rsms[:, r] if level == 'ind' else \
                            np.mean(human_rsms[:, r], axis=0, keepdims=True)
                        for s in range(roi_rsms.shape[0]):
                            targ_RSM_flat = roi_rsms[s].flatten()[RSM_mask]
                            new_results = pd.concat([new_results, pd.DataFrame({
                                'layer': [layer],
                                'cycle': [int(cycle[3:])],
                                'image_set': [image_set],
                                'ROI': [roi],
                                'level': [level],
                                'subject': [s if level == 'ind' else 'group'],
                                'r': [np.corrcoef(
                                    targ_RSM_flat, pred_RSM_flat)[1, 0]],
                            })]).reset_index(drop=True)

                # print out mean individual-subject score for each ROI
                scores = new_results[
                    (new_results.layer == layer) &
                    (new_results.cycle == int(cycle[3:])) &
                    (new_results.image_set == image_set) &
                    (new_results.level == 'ind')].groupby(
                    'ROI', sort=False).r.mean()
                print(f'{now()} | {layer} {cycle} {image_set} RSA: ' + ', '.join(
                    [f'{roi}: {score:.3f}' for roi, score in scores.items()]))

    # save results and model RSMs
    results = pd.concat([prev_results, new_results]).reset_index(drop=True)
    results.to_csv(results_path, index=False)
    pkl.dump(model_rsms, open(rsms_path, 'wb'))

    del model, activations
    gc.collect()

    return True
