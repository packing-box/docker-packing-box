# -*- coding: UTF-8 -*-
""" Entry point for building a native executable with Nuitka (see the Makefile and .github/workflows/build.yml). """
import sys

from $package.__main__ import main


sys.exit(main())
