"""
Created by David Coggan on 2023 02 14
contrasts for pretrained cornet models
"""
from . import MODEL_BASE
import os.path as op

models = {
    'cornet_s_plus/occ-nat_rare': {},
    'alexnet/blur-none_task-sup-ctr': {},
    'alexnet/blur-weak_task-sup-ctr': {},
    'alexnet/blur-strong_task-sup-ctr': {},
    'alexnet/blur-none_task-sup': {},
    'alexnet/blur-weak_task-sup': {},
    'alexnet/blur-strong_task-sup': {},
    'cornet_s/blur-none_task-sup': {},
    'cornet_s/blur-weak_task-sup': {},
    'cornet_s/blur-strong_task-sup': {},
    'googlenet/blur-none_task-sup': {},
    'googlenet/blur-weak_task-sup': {},
    'googlenet/blur-strong_task-sup': {},
    'resnet18/blur-none_task-sup': {},
    'resnet18/blur-weak_task-sup': {},
    'resnet18/blur-strong_task-sup': {},
    'resnet50/blur-none_task-sup': {},
    'resnet50/blur-weak_task-sup': {},
    'resnet50/blur-strong_task-sup': {},
    'resnet101/blur-none_task-sup': {},
    'resnet101/blur-weak_task-sup': {},
    'resnet101/blur-strong_task-sup': {},
    'vgg16/blur-none_task-sup': {},
    'vgg16/blur-weak_task-sup': {},
    'vgg16/blur-strong_task-sup': {},
    'vgg19/blur-none_task-sup': {},
    'vgg19/blur-weak_task-sup': {},
    'vgg19/blur-strong_task-sup': {},
    'alexnet/cnn': {},
    'alexnet/mrcnn': {},
    'alexnet/mrcnn2': {},
    'alexnet/mrcnn3': {},
}

for model_dir in models:
    if not op.isfile(f'{MODEL_BASE}/{model_dir}/done'):
        with open(f'{MODEL_BASE}/{model_dir}/done', 'w') as _:
            pass