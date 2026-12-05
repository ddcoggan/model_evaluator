"""
Created by David Coggan on 2023 02 14
contrasts for pretrained cornet models
"""

models = {
    'cornet_s_plus/xform-cont-weak-resize': {},
    'cornet_s_plus/occ-art_xform-cont-weak-resize': {},
    'cornet_s_plus/occ-art3_xform-cont-weak-resize': {},
    'cornet_s_plus/occ-nat_xform-cont-weak-resize': {},
    'cornet_s_plus/occ-nat-untex_xform-cont-weak-resize': {},
}

for path, info in models.items():
    info['readout_layer'] = ['V1', 'V2.output', 'V4.output', 'IT.output']