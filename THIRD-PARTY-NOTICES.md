# Third-party software in GeoLabeller

GeoLabeller itself is free software under the GNU General Public License,
version 3 or (at your option) any later version: see `LICENSE`. Its source
code, with the scripts that build the installer, is at

    https://github.com/rct-scientific-proc/GeoLabeller

where every release is a tag: the source of version 2.11.2, say, is the tag
`v2.11.2`.

The installed GeoLabeller also carries the software below, each under its
own licence. The text of each is in the `licenses` folder beside
`GeoLabeller.exe`. Because it includes PyQt5, which is licensed under
version 3 of the GNU General Public License, the installed program as a
whole is distributed under version 3 of that license.

| Software | Licence | Source |
| --- | --- | --- |
| PyQt5 | GPL-3.0 | https://pypi.org/project/PyQt5/ (file `PyQt5-5.15.11.tar.gz`) |
| PyQt5-Qt5 (Qt 5.15.2) | LGPL-3.0 | https://download.qt.io/archive/qt/5.15/5.15.2/ |
| PyQt5_sip | BSD-2-Clause | https://pypi.org/project/PyQt5-sip/ |
| Python | PSF-2.0 | https://www.python.org/downloads/source/ |
| numpy | BSD-3-Clause, with parts under other permissive licences | https://github.com/numpy/numpy |
| pillow | MIT-CMU | https://github.com/python-pillow/Pillow |
| rasterio, with GDAL and PROJ | BSD-3-Clause; GDAL and PROJ MIT | https://github.com/rasterio/rasterio |
| pyproj, with PROJ | MIT | https://github.com/pyproj4/pyproj |
| h5py, with HDF5 | BSD-3-Clause | https://github.com/h5py/h5py |
| affine | BSD-3-Clause | https://github.com/rasterio/affine |
| attrs | MIT | https://github.com/python-attrs/attrs |
| certifi | MPL-2.0 | https://github.com/certifi/python-certifi |
| click | BSD-3-Clause | https://github.com/pallets/click |
| cligj | BSD-3-Clause | https://github.com/mapbox/cligj |
| pyparsing | MIT | https://github.com/pyparsing/pyparsing |
| cx_Freeze (the program's start-up code) | PSF-2.0 | https://github.com/marcelotduarte/cx_Freeze |

The Qt libraries are separate files in the install folder and may be
replaced with another build of the same version. Help > About lists the
exact version of every package in the copy you are running.

GeoLabeller uses the Microsoft Visual C++ runtime, which is Microsoft's and
is redistributed under Microsoft's terms. PyTorch is not part of the
installed GeoLabeller; a run from source may use one you installed.
