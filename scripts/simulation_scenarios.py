"""Generate repeatable rigid-terrain stress worlds without modifying source assets.

Payload is a fixed box in the hopper for an entire run. Friction scaling is a
sensitivity test, not a calibrated granular-soil model or excavation simulation.
"""
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


def prepare_world(source, destination, payload_kg=0.0, friction_scale=1.0):
    if not math.isfinite(payload_kg) or not 0 <= payload_kg <= 40:
        raise ValueError('payload_kg must be between 0 and 40')
    if not math.isfinite(friction_scale) or not .2 <= friction_scale <= 1.5:
        raise ValueError('friction_scale must be between 0.2 and 1.5')
    source = Path(source).resolve()
    tree = ET.parse(source)
    root = tree.getroot()
    # The temporary world's resource references must retain their original base.
    for uri in root.findall('.//uri') + root.findall('.//albedo_map') + root.findall('.//normal_map') + root.findall('.//roughness_map'):
        if uri.text and not uri.text.startswith('/') and '://' not in uri.text:
            uri.text = str((source.parent / uri.text).resolve())
    for mu in root.findall('.//surface/friction/ode/mu') + root.findall('.//surface/friction/ode/mu2'):
        mu.text = str(float(mu.text) * friction_scale)
    inertial = root.find(".//model[@name='caterpillar_rover']/link[@name='base_link']/inertial")
    if inertial is None:
        raise ValueError('Rover base inertia not found')
    if payload_kg:
        m0 = float(inertial.find('mass').text)
        pose = np.array([float(x) for x in inertial.find('pose').text.split()])
        if np.linalg.norm(pose[3:]) > 1e-8:
            raise ValueError('Rotated base inertial frame is unsupported')
        c0, cp = pose[:3], np.array([-.38, 0., .21])
        mass = m0 + payload_kg
        center = (m0 * c0 + payload_kg * cp) / mass
        I = np.zeros((3, 3))
        tags = {(0,0):'ixx',(1,1):'iyy',(2,2):'izz',(0,1):'ixy',(0,2):'ixz',(1,2):'iyz'}
        for (i,j),tag in tags.items():
            I[i,j] = I[j,i] = float(inertial.find('inertia/'+tag).text)
        dimensions = np.array([.210, .332, .140])
        I += np.diag(payload_kg / 12 * (np.sum(dimensions**2) - dimensions**2))
        for m, r in ((m0,c0-center),(payload_kg,cp-center)):
            I += m * (np.dot(r,r) * np.eye(3) - np.outer(r,r))
        inertial.find('mass').text = str(mass)
        inertial.find('pose').text = ' '.join(map(str, [*center,0,0,0]))
        for (i,j),tag in tags.items():
            inertial.find('inertia/'+tag).text = str(I[i,j])
    tree.write(destination, encoding='unicode', xml_declaration=True)
    return str(destination)
