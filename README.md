Build and run
--------------

This small project contains a C++ host (`main.cpp`) and CUDA sources (`spatial.cu`, `spatial_h.cu`).

To build (requires nvcc and a CUDA toolkit installed):

1. From the `conv_spatial_source` directory run:

   make

2. The resulting executable will be `./conv_spatial`.

Notes / Tips
-----------

- If your GPU compute capability differs, set `CUDA_ARCH` when running make. For example for sm_75:

  make CUDA_ARCH="-arch=sm_75"

- If nvcc can't find libraries, ensure the CUDA toolkit is installed and your PATH and LD_LIBRARY_PATH include the CUDA bin/lib64 directories. Example (bash):

  export PATH=/usr/local/cuda/bin:$PATH
  export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

- The Makefile links `-lcufft -lcuda -lcudart`. If libcufft is not available or you want to use a different FFT library, edit the `LDFLAGS` in the Makefile.

- If you prefer a single-step nvcc link instead of separate host/link with g++, use nvcc to link (change the target rule to use nvcc and include `-lcufft -lcuda`).
- Visualization: a small Python script `visualize_gradients.py` was added to plot `images.txt`, `gradX.txt`, and `gradY.txt` and save PNGs.

  To run the visualizer you need `numpy` and `matplotlib`. It's recommended to use a virtual environment:

  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install numpy matplotlib
  python visualize_gradients.py
  ```

  If your system prevents pip installs system-wide, use the virtual environment approach above.
