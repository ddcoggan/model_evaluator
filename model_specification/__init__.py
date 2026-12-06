# /usr/bin/python
# Created by David Coggan on 2024 01 04
import os.path as op
import pandas as pd
from utils import MODEL_BASE

# control which model sets are processed
model_sets = [
    #'public_models',
    #'brainscore_models',
    #'occlusion_rare',
    #'grant_application'
    #'occlusion_simclr_class',
    'jang_noise_fmri_test'
]

# create dict with each unique model instance
all_models = {}
model_properties = pd.read_csv('model_specification/model_properties_24GB.csv')
for model_set in model_sets:

    # import the list of models for this set
    models = __import__(f'model_specification.{model_set}', fromlist=['models']).models

    # loop through each model and add to the dict of all models
    for path, info in models.items():

        # set default properties
        if 'readout_layer' not in info:
            info['readout_layer'] = 'output'
        if 'image_size' not in info:
            info['image_size'] = 224
        if 'architecture' not in info:
            info['architecture'] = path.split('/')[0]
        roi_layers = {roi: [layers] if type(layers) is str else list(layers)
                      for roi, layers in info.get('roi_layers', {}).items()}

        # assert that the model directory exists
        assert op.isdir(f'{MODEL_BASE}/{path}'), f'{path} not found'

        # skip models that have not finished optimizing
        if not op.isfile(f'{MODEL_BASE}/{path}/done'):
            print(f'{path} not finished optimizing, skipping evaluation.')
            continue

        # if item already exists, add any new readout layers and move on
        if path in all_models:
            all_models[path]['readout_layers'].add(info['readout_layer'])
            for roi, layers in roi_layers.items():
                prev = all_models[path]['roi_layers'].setdefault(roi, [])
                prev.extend([l for l in layers if l not in prev])
            continue

        # add new item
        # get batch size from model properties file if available
        if info['architecture'] in model_properties.architecture.values:
            batch_size = model_properties.batch_size[
                model_properties.architecture == info['architecture']
            ].item()
        else:
            batch_size = 1024

        all_models[path] = {
            'architecture': info['architecture'],
            'readout_layers': {info['readout_layer']},
            'batch_size': batch_size,
            'image_size': info['image_size'],
            'roi_layers': roi_layers,
        }





