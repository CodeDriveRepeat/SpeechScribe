"""
Setup script for SpeechScribe.
"""

import os

from setuptools import find_packages, setup

# Read the README file


def read_readme():
    with open("README.md", "r", encoding="utf-8") as fh:
        return fh.read()


# Read requirements


def read_requirements():
    with open("requirements.txt", "r", encoding="utf-8") as fh:
        return [
            line.strip() for line in fh if line.strip() and not line.startswith("#")
        ]


setup(
    name="speechscribe",
    version="2.0.0",
    author="SpeechScribe",
    author_email="",
    description="Modular Speech Intelligence Platform with Multi-Engine Support",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: End Users/Desktop",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Multimedia :: Sound/Audio :: Speech",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.10",
    install_requires=read_requirements(),
    extras_require={
        "local": [
            "datasets>=2.14.0",
            "torch>=2.2",
            "torchaudio>=2.2",
            "transformers>=5.3,<6",
            "accelerate>=1.0",
            "sentencepiece>=0.2",
            "sacremoses>=0.1",
            "librosa>=0.10",
            "soundfile>=0.12",
        ],
        "voice": [
            "coqui-tts[codec]>=0.27,<0.30",
            "torch>=2.2",
            "torchaudio>=2.2",
            "librosa>=0.10",
            "soundfile>=0.12",
        ],
        "azure": ["azure-cognitiveservices-speech>=1.31.0"],
        "live": ["websockets>=14,<17"],
        "elevenlabs": ["elevenlabs>=0.2.26"],
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "httpx>=0.27",
            "black>=22.0.0",
            "flake8>=5.0.0",
            "flake8-pyproject>=1.2.3",
            "mypy>=1.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "speechscribe=speechscribe.cli:cli",
            "speechscribe-platform=speechscribe.platform_cli:platform_cli",
        ],
    },
    keywords="whisper, transcription, audio, speech, ai, offline, tts, voice-cloning, voice-training, azure, realtime",
    project_urls={
        "Bug Reports": "",
        "Source": "",
        "Documentation": "",
    },
)
