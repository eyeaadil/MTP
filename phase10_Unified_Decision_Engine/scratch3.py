import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'phase1_Physical UAV-MEC Simulator')))
from models.uav import UAV
print(dir(UAV))
