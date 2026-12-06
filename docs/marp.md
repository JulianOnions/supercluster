---
marp: true
theme: gaia
paginate: true
---
# Flood fill experiments
- Pick a density maximum
- mark all adjacent cells that are above a density threshold
- repeat on each until nothing adjacent above cutoff

---

# Flood fill cutoff 1
![](flood_fill_3d-c1-128.gif)

---

# Flood fill cutoff 2
![](flood_fill_3d-c2-128.gif)

---

# Flood fill cutoff 1.5
![](flood_fill_3d-c1.5-128.gif)

---

# Flood fill cutoff 1.8
![](flood_fill_3d-c1.8-128.gif)

---

# Issues
- Several "free" parameters
-- What cutoff density to use 
-- How many density points to use
-- include diagonals?


---

# 128 Density
30 peaks selected
![w:1000px](floodclusters128.png)

---

# 256 Density
30 peaks selected
![w:1000px](floodclusters256.png)

---

# 128 Density, 300 peaks
![w:1200px](floodclusters128-1-10-300.jpg)

---

# 128 density, 1 peak
![w:1000](floodclusters128-1.jpg)

---

# 128 density, 2 peaks
![w:1200](floodclusters128-2.jpg)


---

# 128 density, 300 peaks
![w:800](floodclusters128-1-0.1.jpg)

---

# 128 density cutoff 1.6 peaks 30
![w:1280](centres_per_cluster-1.6.png)


---

# 128 density cutoff 1.8 peaks 30
![w:1080](centres_per_cluster-1.8.png)


---

# 128 density cuttoff 2.0 peaks 30
![w:1080](centres_per_cluster-2.0.png)

