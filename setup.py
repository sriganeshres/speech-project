#!/usr/bin/env python3
"""
Setup script for Accent-Robust ASR Project
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="accent-robust-asr",
    version="1.0.0",
    author="Thota Sri Ganesh, Ambati Rahul Reddy",
    author_email="sri.ganesh@student.iitm.ac.in",
    description="Accent-Robust Automatic Speech Recognition for Indian English",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/sriganesh-thota/accent-robust-asr",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Multimedia :: Sound/Audio :: Speech",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "transformers>=4.30.0",
        "librosa>=0.10.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "pydub>=0.25.1",
        "matplotlib>=3.7.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "wandb>=0.15.0",
        "tqdm>=4.65.0",
        "peft>=0.4.0",
        "pyyaml>=6.0",
    ],
)
