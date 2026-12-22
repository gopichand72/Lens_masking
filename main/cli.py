"""Command-line helpers: parameter arguments and Params construction."""
from dataclasses import fields
import argparse
import json
import sys
from common.params import Params


def _to_bool(v):
    if isinstance(v, bool):
        return v
    t = str(v).strip().lower()
    if t in ("1", "true", "t", "yes", "y", "on"):
        return True
    if t in ("0", "false", "f", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got '{v}'")


def add_param_args(ap):
    for f in fields(Params):
        ap.add_argument("--" + f.name.replace("_", "-"), dest=f.name,
                        type=_to_bool if isinstance(f.default, bool) else type(f.default), default=None,
                        help=f"{f.metadata['help']} (default {f.default})")


def build_params(args):
    vals = {f.name: f.default for f in fields(Params)}
    if args.config:
        with open(args.config, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        unknown = set(cfg) - set(vals)
        if unknown:
            sys.exit(f"Unknown parameter(s) in {args.config}: {', '.join(sorted(unknown))}")
        vals.update(cfg)
    for name in vals:
        v = getattr(args, name, None)
        if v is not None:
            vals[name] = v
    for f in fields(Params):
        vals[f.name] = _to_bool(vals[f.name]) if isinstance(f.default, bool) else type(f.default)(vals[f.name])
    return Params(**vals)
