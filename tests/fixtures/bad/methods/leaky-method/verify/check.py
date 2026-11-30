import subprocess
import urllib.request
import re

pattern = re.compile(r"ok")  # allowed: re.compile is not dynamic code
with open("examples.txt") as fh:  # allowed: read-only, the file name contains a and x
    pass
with open("out.txt", "w") as fh:
    fh.write("x")
