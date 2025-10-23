#!/usr/bin/env python3
"""Visualize original image and gradient components produced by conv_spatial.

Reads:
 - infos.txt
 - images.txt
 - gradX.txt
 - gradY.txt

Saves PNGs: image.png, gradX.png, gradY.png, quiver.png
"""
import numpy as np
import matplotlib.pyplot as plt
import os

ROOT = '.'

def read_infos(path):
    with open(path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
    Nx = int(float(lines[0]))
    Ny = int(float(lines[1]))
    Nz = int(float(lines[2]))
    Neval = int(float(lines[3]))
    Ntime = int(float(lines[4]))
    model = int(float(lines[5]))
    return Nx, Ny, Nz, Neval, Ntime, model


def read_images(path, Nx, Ny, Neval):
    vals = np.loadtxt(path)
    # file format in images.txt: for each voxel/pixel there are Neval columns stored
    # main.cpp reads data with: data[i * volumeSize + nb]
    # where nb loops over volume items first. So images.txt contains volumeSize*Neval numbers
    expected = Nx*Ny*Neval
    if vals.size != expected:
        raise ValueError(f"images.txt contains {vals.size} values, expected {expected}")
    # Build image array for the first evaluation
    image = vals.reshape((Neval, Nx*Ny))[0].reshape((Ny, Nx))
    return image


def read_grad(path, Nx, Ny, Neval, offset=0):
    vals = np.loadtxt(path)
    expected = Nx*Ny*Neval
    if vals.size != expected:
        raise ValueError(f"{path} contains {vals.size} values, expected {expected}")
    arr = vals.reshape((Neval, Nx*Ny))[0].reshape((Ny, Nx))
    return arr


def plot_and_save(img, title, fname, cmap='viridis'):
    plt.figure(figsize=(4,4))
    plt.imshow(img, origin='lower', cmap=cmap)
    plt.colorbar()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()


def main():
    Nx, Ny, Nz, Neval, Ntime, model = read_infos(os.path.join(ROOT,'infos.txt'))
    print(f"Nx={Nx} Ny={Ny} Nz={Nz} Neval={Neval} Ntime={Ntime} model={model}")
    image = read_images(os.path.join(ROOT,'images.txt'), Nx, Ny, Neval)
    gradX = read_grad(os.path.join(ROOT,'gradX.txt'), Nx, Ny, Neval)
    gradY = read_grad(os.path.join(ROOT,'gradY.txt'), Nx, Ny, Neval)

    plot_and_save(image, 'Image', os.path.join(ROOT,'image.png'), cmap='gray')
    plot_and_save(gradX, 'gradX', os.path.join(ROOT,'gradX.png'), cmap='RdBu')
    plot_and_save(gradY, 'gradY', os.path.join(ROOT,'gradY.png'), cmap='RdBu')

    # Quiver plot
    Y, X = np.mgrid[0:Ny, 0:Nx]
    plt.figure(figsize=(4,4))
    plt.imshow(image, origin='lower', cmap='gray', alpha=0.6)
    skip = max(1, min(Nx, Ny)//8)
    plt.quiver(X[::skip,::skip], Y[::skip,::skip], gradX[::skip,::skip], gradY[::skip,::skip], color='r')
    plt.title('Gradient quiver')
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT,'quiver.png'), dpi=150)
    plt.close()

    print('Saved image.png, gradX.png, gradY.png, quiver.png')

if __name__ == '__main__':
    main()
