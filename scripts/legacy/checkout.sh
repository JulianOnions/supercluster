#! /bin/bash

# check all files 

for i in out/*; do
#    echo "Checking $i"
    cmp $i orig/$(basename $i) || echo "File $i has changed!"
    
done