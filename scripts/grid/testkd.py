import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
import numpy as np

from scipy.spatial import cKDTree

center_cords = np.loadtxt(os.path.join(ROOT, "data", "centres", "MUSIC_PLANCK_centers.txt"), comments="#", usecols=(1,2,3))
print(center_cords.shape, center_cords[0])
# oldccords = np.array([486.336, 230.470, 902.34])
newccords = np.array([486.33, 230.47, 902.34])
tree = cKDTree(center_cords)
def checkdistance(tree, coords):
        dist, ind = tree.query(coords, k=1)
        print(f"Nearest center to {coords} is {center_cords[ind]} at distance {dist:.2f}")
        print(np.sqrt(np.sum((center_cords[ind] - coords)**2)))

checkdistance(tree, newccords)
checkdistance(tree, np.array([837.89, 580.08, 343.75 ])) 
checkdistance(tree, np.array([701.17,  44.92, 890.62 ]))        
