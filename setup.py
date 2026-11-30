#! /usr/bin/env python
import os
from setuptools import setup, find_packages

# Make sources available using relative paths from this file's directory.
os.chdir(os.path.dirname(os.path.abspath(__file__)))

DISTNAME = 'fos'
DESCRIPTION = 'Code for fitting SemiNMF models to Fos data.'
with open('README.md') as fp:
    LONG_DESCRIPTION = fp.read()
MAINTAINER = 'Scott Linderman'
MAINTAINER_EMAIL = 'scott.linderman@stanford.edu'
URL = 'https://github.com/lindermanlab/fos'
LICENSE = 'MIT'
DOWNLOAD_URL = 'https://github.com/lindermanlab/fos'
VERSION = '0.0.1'


if __name__ == "__main__":
    setup(name=DISTNAME,
          maintainer=MAINTAINER,
          maintainer_email=MAINTAINER_EMAIL,
          description=DESCRIPTION,
          license=LICENSE,
          url=URL,
          version=VERSION,
          download_url=DOWNLOAD_URL,
          long_description=LONG_DESCRIPTION,
          zip_safe=False,  # the package can run out of an .egg file
          classifiers=[
              'Intended Audience :: Science/Research',
              'Intended Audience :: Developers',
              'License :: OSI Approved',
              'Programming Language :: C',
              'Programming Language :: Python',
              'Topic :: Software Development',
              'Topic :: Scientific/Engineering',
              'Operating System :: Microsoft :: Windows',
              'Operating System :: POSIX',
              'Operating System :: Unix',
              'Operating System :: MacOS',
              'Programming Language :: Python :: 3.9',
          ],
          packages=find_packages(),
          python_requires='>=3.9',
          install_requires=[
              'jax',
              'jaxtyping',
              'tensorflow-probability',
              'fastprogress',
              'tqdm',
              'numpy',
              'scipy',
          ],
          )