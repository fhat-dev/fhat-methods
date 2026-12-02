# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Print the implicit trapezoid fixtures."""

import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"reference"))
from check_port import advance
from implicit_trapezoidal import step


def build():
    inputs = [
        ("nonautonomous",0.4,(0.1,),0.27,4),
        ("affine",0,(0.3,-0.2),0.45,2),
        ("rotation",0,(1,0.2),0.5,1),
        ("rotation",0,(0.8,-0.1),-0.32,2),
        ("fast",0,(1,),1,3),
    ]
    return {
        "format":1,"method":"implicit-trapezoidal","version":"0.1.0",
        "interface":"step(f,J,t,y,h) advances one signed step; repeat for the specified number of steps.",
        "problems":{
            "nonautonomous":"f(t,y)=[cos(t)+sin(t)-y[0]], J=[[-1]].",
            "affine":"f=[-4*x+2*y+1,-x-3*y-2], J=[[-4,2],[-1,-3]].",
            "rotation":"f=[-(1+x/2)*y,(1+x/2)*x], J=[[-y/2,-1-x/2],[1+x,0]].",
            "fast":"f=[-1000*y[0]], J=[[-1000]].",
        },
        "cases":[{"problem":p,"t":t,"y":y,"h":h,"steps":n,
                  "expected":advance(step,p,t,y,h,n),"tol":3e-12} for p,t,y,h,n in inputs],
    }


if __name__ == "__main__":
    print(json.dumps(build(),indent=2))
