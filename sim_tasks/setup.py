from setuptools import setup, find_packages

setup(
    name="simulation",
    version="0.1",
    packages=find_packages(
        include=['simulation']
    ),
    install_requires=[
        'fpsample',
        'open3d',
        'pyrealsense2',
    ]
)
