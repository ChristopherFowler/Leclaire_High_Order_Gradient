#!/usr/bin/env python3
"""Generate a large 2D example for conv_spatial.

Creates infos.txt, kernels.txt and images.txt in the current directory.

By default generates a 256x256 image with Npad=5 (11x11 kernel).
"""
import math
import argparse
from pathlib import Path


def gaussian_kernel(side, sigma=1.0):
    # center at (0,0) with coords from -r..r
    r = side // 2
    G = [[0.0]*side for _ in range(side)]
    sumv = 0.0
    for j in range(side):
        y = j - r
        for i in range(side):
            x = i - r
            v = math.exp(-(x*x + y*y)/(2*sigma*sigma))
            G[j][i] = v
            sumv += v
    # normalize
    for j in range(side):
        for i in range(side):
            G[j][i] /= sumv
    return G


def gaussian_derivative_kernels(side, sigma=1.5):
    # return stencilX (dG/dx) and stencilY (dG/dy) flattened row-major
    r = side // 2
    Gx = []
    Gy = []
    sumabsx = 0.0
    sumabsy = 0.0
    for j in range(side):
        y = j - r
        for i in range(side):
            x = i - r
            g = math.exp(-(x*x + y*y)/(2*sigma*sigma))
            gx = -x / (sigma*sigma) * g
            gy = -y / (sigma*sigma) * g
            Gx.append(gx)
            Gy.append(gy)
            sumabsx += abs(gx)
            sumabsy += abs(gy)
    # normalize so values are comparable
    if sumabsx > 0:
        Gx = [v / sumabsx for v in Gx]
    if sumabsy > 0:
        Gy = [v / sumabsy for v in Gy]
    return Gx, Gy


def write_infos(path, Nx, Ny, Nz, Neval, Ntime, model):
    with open(path, 'w') as f:
        f.write(f"{Nx}\n{Ny}\n{Nz}\n{Neval}\n{Ntime}\n{model}\n")


def write_kernels(path, Npad, stencilX, stencilY, stencilZ=None):
    with open(path, 'w') as f:
        f.write(f"{Npad}\n")
        for v in stencilX:
            f.write(f"{v:.16e}\n")
        for v in stencilY:
            f.write(f"{v:.16e}\n")
        if stencilZ is not None:
            for v in stencilZ:
                f.write(f"{v:.16e}\n")


def write_images(path, Nx, Ny, Neval):
    # create a smooth 2D pattern (sum of two sinusoids)
    with open(path, 'w') as f:
        for idx in range(Nx*Ny):
            x = idx % Nx
            y = idx // Nx
            val = 0.5 * (math.sin(2*math.pi * x / Nx) + 1.0) + 0.5 * (math.cos(2*math.pi * y / Ny) + 1.0)
            # if Neval>1 you could append multiple columns; here we write first eval only
            f.write(f"{val:.16e}\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--nx', type=int, default=256)
    p.add_argument('--ny', type=int, default=256)
    p.add_argument('--npad', type=int, default=5)
    p.add_argument('--neval', type=int, default=1)
    p.add_argument('--ntime', type=int, default=1)
    p.add_argument('--model', type=int, default=2)
    p.add_argument('--out', type=str, default='.')
    args = p.parse_args()

    Nx = args.nx
    Ny = args.ny
    Nz = 1
    Neval = args.neval
    Ntime = args.ntime
    model = args.model
    Npad = args.npad
    side = 2*Npad + 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Generating infos.txt, kernels.txt, images.txt in {out} with {Nx}x{Ny}, Npad={Npad} (side={side})")

    write_infos(out / 'infos.txt', Nx, Ny, Nz, Neval, Ntime, model)

    # create Gaussian derivative stencils for X and Y
    stencilX, stencilY = gaussian_derivative_kernels(side, sigma=max(1.0, side/3.0))
    write_kernels(out / 'kernels.txt', Npad, stencilX, stencilY)

    write_images(out / 'images.txt', Nx, Ny, Neval)

    print('Done.')


if __name__ == '__main__':
    main()
