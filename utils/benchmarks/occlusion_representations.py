'''
This benchmark measures the similarity in layer-wise responses between objects, occluders, and occluded objects.
'''

import os
import os.path as op
import glob
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from types import SimpleNamespace
from itertools import product as itp

from torchvision.transforms.functional import pil_to_tensor
from tqdm import tqdm
from joblib import Parallel, delayed
from PIL import Image
import torch
import torchvision.transforms.v2 as transforms
from torchvision.utils import save_image
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from torch import float32
from utils import now, insert_cycle, MODEL_BASE
from utils.accuracy import accuracy
from utils.AverageMeter import AverageMeter
from utils.get_trained_model import get_trained_model
from utils.plot_utils import custom_defaults
from utils.Occlude import Occlude
from utils.CustomDataset import CustomDataset
from utils.get_activations import get_activations
from utils.get_transform import get_transform
from utils.load_benchmark_scores import load_benchmark_scores
plt.rcParams.update(custom_defaults)

np.random.seed(42)

BENCHMARK = 'occlusion_representations'
DATASET_BASE = op.expanduser('~/Datasets/occlusion_representations')
DATASETS = [i[len(DATASET_BASE) + 1:] for i in sorted(glob.glob(
            f'{DATASET_BASE}/*/*'))]
OBJECT_CLASSES = ['bear', 'bison', 'elephant', 'hare',
                      'jeep', 'lamp', 'sportsCar', 'teapot']
SYNSETS = ['n02132136', 'n02410509', 'n02504458', 'n02326432',
               'n03594945', 'n04380533', 'n04285008', 'n04398044']

def make_dataset(overwrite=False, num_procs=1):

    vod_dir = op.expanduser('~/Datasets/VisualOccludersDataset/VisualOccludersDataset')
    imagenet_dir = op.expanduser('~/Datasets/ILSVRC2012/val')

    # objects

    object_idx = [0, 1, 0, 0, 1, 1, 0, 0] # for selecting which object image to use

    # occluders
    natural_examples = [
            'Leaves_023_clustered_med_05_01',
            'pink_flowers_01',
            'wheat_field_2_06',
            'grass_1_01',
            'Flowers_001_red_linear_05_01',
            'horiz_shutters_01_004_01',
            'manhole_cover_04',
            'fence_3_05']
    occluder_classes = {
        'natural': natural_examples,
        'natural_silhouette': natural_examples,
        'artificial_1': [
            'horizontal_bars_04',
            'vertical_bars_04',
            'oblique_bars_04',
            'cardinal_crossed_bars',
            'oblique_crossed_bars',
            'polkadot',
            'polkasquare',
            'mud_splash'],
        'artificial_2': [
            'curved_lines',
            'straight_lines',
            'empty_ellipses',
            'filled_ellipses',
            'empty_triangles',
            'filled_triangles',
            'empty_rectangles',
            'filled_rectangles'],
    }

    vis = 0.5
    vis_perc = int(vis * 100)

    transforms_base = [
        transforms.ToImage(),
        transforms.ToDtype(float32, scale=True),
        transforms.Resize(224),
        transforms.CenterCrop(224),
    ]
    transform_base = transforms.Compose(transforms_base)


    # get one image of each object class, transform and save to disk
    objects_dir = op.join(DATASET_BASE, 'objects')
    os.makedirs(objects_dir, exist_ok=True)
    RGB_means = []
    for (object_class, synset, idx) in zip(OBJECT_CLASSES, SYNSETS, object_idx):
        print(f'Processing object class: {object_class}, synset: {synset}')
        image_path = sorted(glob.glob(f'{imagenet_dir}/{synset}/*'))[idx]
        image = Image.open(image_path).convert('RGB')
        image = transform_base(image)
        RGB_means.append(image.mean(dim=(1, 2)).numpy())
        save_image(image, op.join(f'{objects_dir}/{object_class}.png'))

    # save one instance of each occluder type with mean object RGB background and with object
    occluder_dir = op.join(DATASET_BASE, 'occluders')
    os.makedirs(occluder_dir, exist_ok=True)
    occluded_dir = op.join(DATASET_BASE, 'occluded_objects')
    os.makedirs(occluded_dir, exist_ok=True)
    RGB_mean = np.array(RGB_means).mean(0)
    if RGB_mean.max() < 1:
        RGB_mean = RGB_mean * 255
    RGB_mean = RGB_mean.astype(np.uint8)
    for occ_class, paths in occluder_classes.items():

        for path in paths:

            # get full path, different for natural vs artificial occluders
            if occ_class.startswith('natural'):
                occluder_path = f'{vod_dir}/{occ_class}/50/{path}.png'
            else:
                occluder_path = f'{vod_dir}/{path}/{vis_perc}/000.png'

            occluder = transform_base(Image.open(occluder_path))

            # silhouette occluders need special handling
            if occ_class != 'natural':
                occ_rgb = torch.tensor(np.random.rand(3))
                rgb = torch.tile(occ_rgb[:, None, None], occluder.shape)
                occluder = torch.cat([rgb, occluder], 0)

            # preprocess occluder
            occluded_pixels = torch.tile(occluder[3, :, :], dims=(3, 1, 1))
            visible_pixels = 1 - occluded_pixels
            occluder[:3] *= occluded_pixels  # need for untextured

            # occluder only image with mean object RGB background
            image = transform_base(Image.new('RGB', (224, 224), color=tuple(RGB_mean)))
            image *= visible_pixels
            image += occluder[:3] # replace occluded pixels with occluder (dropping alpha channel)
            save_image(image, f'{occluder_dir}/{occ_class}__{path}.png')

            # occluded objects
            for object_class in OBJECT_CLASSES:
                image = transform_base(Image.open(op.join(f'{objects_dir}/{object_class}.png')))
                image *= visible_pixels # zero occluded pixels in object and visible pixels in occluder
                image += occluder[:3] # replace occluded pixels with occluder (dropping alpha channel)
                save_image(image, op.join(f'{occluded_dir}/{object_class}__{occ_class}__{path}.png'))



@torch.no_grad()
def score_model(model_dir, architecture, batch_size, m=0, total_models=0, num_procs=1,
                overwrite=False, layers=['output']):

    results_dir = op.join(MODEL_BASE, model_dir, 'benchmarking')
    os.makedirs(results_dir, exist_ok=True)
    results_path = op.join(results_dir, 'occlusion_representations.csv')
    if op.isfile(results_path) and not overwrite:
        results = pd.read_csv(results_path)
    else:
        results = pd.DataFrame()

    if results.empty:
        layers_to_run = layers
    else:
        layers_to_run = [i for i in layers if i not in results.layer.unique()]

    if not len(layers_to_run):
        return False

    print(f'{now()} | Measuring performance for occlusion representations, '
          f'model: {m + 1}/{total_models} at {model_dir}')

    model = get_trained_model(model_dir, architecture, True, layers_to_run)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    transform = get_transform(architecture, model_dir)
    occ_obj_paths = sorted(glob.glob(f'{DATASET_BASE}/occluded_objects/*.png'))
    occ_paths = sorted(glob.glob(f'{DATASET_BASE}/occluders/*.png'))
    obj_paths = sorted(glob.glob(f'{DATASET_BASE}/objects/*.png'))
    inputs = occ_obj_paths + occ_paths + obj_paths
    activations = get_activations(
        model, architecture, inputs, num_workers=num_procs,
        shuffle=False, batch_size=batch_size, layers=layers,
        transform=transform, array_type='torch')
    activations = insert_cycle(activations)

    # get indices for the different image types
    occ_obj_idcs = np.arange(len(occ_obj_paths))
    occ_idcs = np.arange(len(occ_paths)) + len(occ_obj_paths)
    obj_idcs = np.arange(len(obj_paths)) + len(occ_obj_paths) + len(occ_paths)

    # analyse activations
    for layer, cycles in activations.items():
        for cycle, acts in cycles.items():

            # object response magnitudes
            for o, obj in zip(obj_idcs, OBJECT_CLASSES):
                results = pd.concat([results, pd.DataFrame({
                    'layer': [layer],
                    'cycle': [int(cycle[3:])],
                    'image_path': [inputs[o].split('representations/')[-1]],
                    'image_type': ['object'],
                    'object': [obj],
                    'occluder': [None],
                    'magnitude': [acts[o].mean().item()],
                    'object_correlation': [None],
                    'occluder_correlation': [None],
                })]).reset_index(drop=True)

            # occluder response magnitudes
            for o, occ in zip(occ_idcs, occ_paths):
                results = pd.concat([results, pd.DataFrame({
                    'layer': [layer],
                    'cycle': [int(cycle[3:])],
                    'image_path': [inputs[o].split('representations/')[-1]],
                    'image_type': ['occluder'],
                    'object': [None],
                    'occluder': [op.basename(occ)[:-4]],
                    'magnitude': [acts[o].mean().item()],
                    'object_correlation': [None],
                    'occluder_correlation': [None],
                })]).reset_index(drop=True)

            # occluded objects, response magnitudes and correlations with object and occluder
            for o, occ_obj in zip(occ_obj_idcs, occ_obj_paths):
                object_name = op.basename(occ_obj).split('_')[0]
                object_idx = OBJECT_CLASSES.index(object_name)
                object_corr = torch.stack([acts[o].flatten(), acts[obj_idcs[object_idx]].flatten()]).corrcoef()[0,1].item()
                occluder_name = op.basename(occ_obj)[len(object_name)+2:-4]
                occluder_idx = next((idx for idx, path in zip(occ_idcs, occ_paths) if op.basename(path).startswith(occluder_name)), None)
                occluder_corr = torch.stack([acts[o].flatten(), acts[occluder_idx].flatten()]).corrcoef()[0,1].item()
                results = pd.concat([results, pd.DataFrame({
                    'layer': [layer],
                    'cycle': [int(cycle[3:])],
                    'image_path': [inputs[o].split('representations/')[-1]],
                    'image_type': ['occluded_object'],
                    'object': [object_name],
                    'occluder': [occluder_name],
                    'magnitude': [acts[o].mean().item()],
                    'object_correlation': [object_corr],
                    'occluder_correlation': [occluder_corr],
                })]).reset_index(drop=True)


    results.to_csv(results_path, index=False)

    return True
