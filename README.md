# Sea Surface Plot C++

This repository contains a C++/OpenCV sea-surface simulation and plotting program, plus MATLAB and Jupyter reference files.

## Requirements

- CMake 3.16 or newer
- A C++17 compiler
- OpenCV discoverable by CMake

## Build Locally

```sh
cmake -S . -B build
cmake --build build
```

## Run

```sh
./build/main_SurfacePlot_cpp
```

The program writes generated plot images to the working directory.
