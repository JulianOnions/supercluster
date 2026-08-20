#! /bin/bash

for i in {1..50}; do echo $i; python plot_supercluster_xy.py $i;  done
