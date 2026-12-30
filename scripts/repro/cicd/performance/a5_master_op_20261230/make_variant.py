"""Materialize the measured Python overlay from a clean 2.13 wheel installation."""
import argparse
from pathlib import Path
import shutil
import subprocess

MASTER = "37d3207454de6cdbee0c04315e499725f7163b0d"
FEATURE = "1667acd95199ddad740a02d39001964119df1363"
DEGREE = "76c240df9c30eea891799eb39515086eb72faedd"
REUSE = ["ed8bbbf051ccd37770f274a371b20241f6370c64", "84cd55b8ba4364f2e3164f5ed8dd0614937990f7"]
BACKWARD = "3a3e885d72d07e4050948e8bc38239c0002796b8"
FORWARD = "a0d04bcf9e8693c4e72e11ac3127d375bc736632"
NATIVE = "316fbe71457523c90dc8e3bf8d69f57756ecc451"
ONLINE = "174356388554063a9846617a38ab3c5186bae5d6"
WIDTH = "d766ffb8bb9950555ba2b025ecfb3229bd84ef80"
CHANGES = {
    "base": [],
    "gf": [FEATURE],
    "gd": [FEATURE, DEGREE],
    "gr": REUSE,
    "gfd": [FEATURE, DEGREE],
    "gall": [FEATURE, DEGREE, *REUSE],
    "eb": [BACKWARD],
    "ef": [BACKWARD, FORWARD, NATIVE],
    "ebf": [BACKWARD, FORWARD, NATIVE],
    "co": [ONLINE],
    "cw": [ONLINE, WIDTH],
}


def exclude(path, start, stop, replacement=""):
    source = path.read_text()
    assert source.count(start) == 1
    i = source.index(start)
    after = source[:i] + replacement + source[source.index(stop, i):]
    compile(after, str(path), "exec")
    path.write_text(after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="pytorch_new repository with the experiment commits")
    parser.add_argument("runtime", type=Path, help="pip --target directory containing a clean torch_npu")
    parser.add_argument("dest", type=Path, help="new directory outside a Git checkout")
    parser.add_argument("case", choices=CHANGES)
    args = parser.parse_args()
    package = args.runtime.resolve() / "torch_npu"
    if MASTER not in (package / "version.py").read_text():
        parser.error("expected 2.13 torch_npu built from " + MASTER)
    args.dest.mkdir()
    shutil.copytree(package, args.dest / "torch_npu", symlinks=True)
    libs = package.parent / "torch_npu.libs"
    if libs.is_dir():
        (args.dest / libs.name).symlink_to(libs, target_is_directory=True)
    for commit in CHANGES[args.case]:
        command = ["git", "diff", commit + "^", commit, "--", "torch_npu/_inductor"]
        patch = subprocess.check_output(command, cwd=args.source)
        subprocess.run(["git", "apply", "--no-index"], cwd=args.dest, input=patch, check=True)
    # Two cumulative commits depend on earlier selectors. For one-factor
    # runs keep the required helper and exclude the other selector.
    folder = args.dest / "torch_npu" / "_inductor"
    if args.case == "gd":
        exclude(folder / "lowering.py", "    return (\n        len(shape) == 2\n        and producer.target",
                "\n\n\ndef _register_npu_inductor_fallbacks", "    return False")
    if args.case == "ef":
        exclude(folder / "decomposition.py", "            # Let the upstream NLL gradient",
                "            @_npu_decomposition([aten.nll_loss_forward.default])")
    print(args.case, MASTER, *CHANGES[args.case], sep="\n")


if __name__ == "__main__":
    main()
