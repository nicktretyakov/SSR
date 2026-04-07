# ML Recommendation Backend (Rust)

A high-performance machine learning recommendation system backend built with Rust, Actix-web, and PyTorch (tch-rs).

## Features

- **Fast ML Inference**: PyTorch neural network with convolutional layers
- **Caching Layer**: Moka cache with TTL for improved performance
- **Training API**: Train models with custom datasets via REST API
- **Metrics Tracking**: Real-time performance metrics and monitoring
- **CORS Enabled**: Ready to connect with Next.js frontend

## Prerequisites

- Rust 1.70+ (install from https://rustup.rs/)
- PyTorch/LibTorch 2.4.0+ (for tch-rs compatibility)
- PostgreSQL (optional, for production use)

## Installation
conda create -n recsys python=3.11 -y
conda activate recsys
conda install -c pytorch faiss-cpu -y     # или faiss-gpu если у вас есть CUDA
~/.bashrc):
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export PKG_CONFIG_PATH=$CONDA_PREFIX/lib/pkgconfig:$PKG_CONFIG_PATH



