#!/bin/bash

for j in `seq 1810892 1810973` ; do
    scancel $j
    echo $j
done