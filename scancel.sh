#!/bin/bash

for j in `seq 1697133 1697148` ; do
    scancel $j
    echo $j
done