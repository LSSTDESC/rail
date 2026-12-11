"""Render notebooks to reStructuredText format using nbconvert."""

import glob
import random
import os
import subprocess
import shutil
import sys
from pathlib import Path


def _parse_args():
    """Parse command line arguments for rendering notebooks.

    Returns
    -------
    tuple
        A tuple containing the notebook group (str), a verbose flag (bool), and
        a debug flag (bool).
    """
    # Check for verbose flags.
    verbose = False
    if "--verbose" in sys.argv or "-v" in sys.argv:
        verbose = True
        if "--verbose" in sys.argv:
            sys.argv.remove("--verbose")
        if "-v" in sys.argv:
            sys.argv.remove("-v")

    # Check for debug flags.
    debug = False
    if "--debug" in sys.argv or "-d" in sys.argv:
        debug = True
        if "--debug" in sys.argv:
            sys.argv.remove("--debug")
        if "-d" in sys.argv:
            sys.argv.remove("-d")

    # Get the notebook group.
    if len(sys.argv) < 3:
        raise ValueError(
            "Not enough arguments given. Usage: python render_notebooks.py "
            "<notebook_group> <super_group> [--verbose | -v] [--debug | -d]"
        )
    group_name = sys.argv[1]
    if group_name not in [
        "core",
        "creation",
        "estimation",
        "evaluation",
        "goldenspike",
    ]:
        raise ValueError(
            "Invalid notebook group given. "
            "Try 'core', 'creation', 'estimation', 'evaluation', or 'goldenspike'."
        )

    # get the super group
    super_group = sys.argv[2]
    if super_group not in ["interactive", "pipeline"]:
        raise ValueError(
            "Invalid notebook supergroup given. Try 'interactive' or 'pipelines'."
        )

    return group_name, super_group, verbose, debug


def _resolve_repo_paths(super_group):
    """Resolve important repository paths relative to the repository root.

    Parameters
    ----------
    super_group : str
        The folder that this group of notebooks is found in. Should be one of
        'interactive' or 'pipeline'.

    Returns
    -------
    tuple[Path, Path]
        Tuple containing the repository root and the rail repository root.

    Raises
    ------
    FileNotFoundError
        If the rail repository cannot be located.
    """
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent.parent

    # GitHub runners clone rail inside this repository; local development keeps it adjacent.
    candidates = [
        repo_root
    ]

    for candidate in candidates:
        if (candidate / f"{super_group}_examples").exists():
            return repo_root, candidate

    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "Could not locate the rail repository. Checked: " + searched
    )


def _clear_rendered_output(rendered_dir, verbose=False):
    """Clear previously rendered outputs if the directory exists."""
    if rendered_dir.exists():
        shutil.rmtree(rendered_dir, ignore_errors=False)
        if verbose:
            print(f"Cleared rendered output directory: {rendered_dir}")


def _render_notebook_group(
    raw_notebook_dir, rendered_group_dir, log_dir, verbose=False, debug=False
):
    """Iterate through notebooks in a specified group directory and render them
    to reStructuredText format using nbconvert.

    Parameters
    ----------
    raw_notebook_dir : Path
        Path to the directory containing raw notebooks.
    rendered_group_dir : Path
        Path to the directory where rendered notebooks will be saved.
    log_dir : Path
        Path to the directory with the log files
    verbose : bool, optional
        If True, enables verbose output.
    debug : bool, optional
        If True, enables debug mode (skips actual rendering).

    Returns
    -------
    dict
        A dictionary mapping notebook names to their rendering status codes."""
    status = {}

    if not rendered_group_dir.exists():
        rendered_group_dir.mkdir(parents=True, exist_ok=True)

    if not log_dir.exists():
        log_dir.mkdir(parents=True, exist_ok=True)
        
    # Iterate through notebooks in the specified group directory of raw notebooks.
    for notebook in glob.glob(f"{raw_notebook_dir}/*.ipynb"):
        notebook_name = os.path.splitext(os.path.basename(notebook))[0]
        out_name = f"{notebook_name}.rst"
        log_file = log_dir / f"{notebook_name}.log"
        
        if verbose:
            print(f"RENDERING: {notebook_name}")

        # Render the notebook using nbconvert.
        if debug:
            # Mock result and make empty output file for debugging purposes.
            class Result:
                def __init__(self):
                    self.returncode = random.random() > 0.8 and 1 or 0
                    self.stderr = (
                        "Mock render error message." if self.returncode else ""
                    )

            result = Result()
            if result.returncode == 0:
                with open(
                    rendered_group_dir / out_name, "w", encoding="utf-8"
                ) as handle:
                    handle.write("")
        else:
            with open(log_file, 'w', encoding="utf-8") as log:
                result = subprocess.run(
                    [
                        "jupyter",
                        "nbconvert",
                        "--to",
                        "rst",
                        "--output",
                        str(out_name),
                        "--output-dir",
                        str(rendered_group_dir),
                        "--execute",
                        str(notebook),
                        "--log-level",
                        "ERROR",
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,                    
                    text=True,
                    check=False,
                )

        status[notebook] = result.returncode

    return status


def _report_render_status(log_dir, status, verbose=False):
    """Report the rendering status of notebooks and raise an error if any failed.

    Parameters
    ----------
    log_dir : Path
        Path to the directory with the log files
    status : dict
        A dictionary mapping notebook names to their rendering status codes.
    verbose : bool, optional
        If True, enables verbose output.

    Raises
    ------
    ValueError
        If any notebook failed to render.
    """
    failed_notebooks = []
    
    status_filepath = f"{str(log_dir)}_logs.out"
    
    with open(status_filepath, 'w', encoding="utf-8") as status_file:
        status_file.write("\nNOTEBOOK RENDERING STATUS:\n")
        status_file.write(f"{'R. Code':>7}  Notebook\n")
        status_file.write("-" * 7 + "  " + "-" * 60 + "\n")        

        for nb_name, nb_status in status.items():
            status_file.write(f"{nb_status:>7}  {nb_name}\n")

            if nb_status != 0:
                failed_notebooks.append(nb_name)

        if failed_notebooks:  # Print regardless of verbosity
            status_file.write(f"\n{len(failed_notebooks)} FAILED NOTEBOOK(S):\n")
            for index, nb in enumerate(failed_notebooks, start=1):
                status_file.write(f"{index}. {nb}\n")
            status_file.write("\n")

            raise ValueError(
                f"{len(failed_notebooks)} out of {len(status)} notebooks failed to render."
            )


NOTEBOOK_GROUPS = ["core", "creation", "estimation", "evaluation", "goldenspike"]
NOTEBOOK_SUPER_GROUPS = ["interactive", "pipeline"]


def render_all_groups(repo_root=None, verbose=False, debug=False):
    """Render all notebook groups for both interactive and pipeline supergroups.

    Parameters
    ----------
    repo_root : Path or str, optional
        Root of the repository. Defaults to three directories above this file's parent.
    verbose : bool, optional
        If True, enables verbose output.
    debug : bool, optional
        If True, enables debug mode (skips actual rendering).
    """
    if repo_root is None:
        script_dir = Path(__file__).resolve().parent
        repo_root = script_dir.parent.parent.parent  # src/rail/hub -> src/rail -> src -> repo root
    else:
        repo_root = Path(repo_root)

    all_failed = []
    for super_group in NOTEBOOK_SUPER_GROUPS:
        for group_name in NOTEBOOK_GROUPS:
            raw_notebook_dir = repo_root / f"{super_group}_examples" / f"{group_name}_examples"
            notebooks = list(raw_notebook_dir.glob("*.ipynb")) if raw_notebook_dir.exists() else []
            if not notebooks:
                if verbose:
                    print(f"SKIPPING {super_group}/{group_name}: no notebooks found")
                continue

            rendered_group_dir = (
                repo_root
                / "docs"
                / f"{super_group}_examples"
                / "rendered"
                / f"{group_name}_examples"
            )
            log_dir = repo_root / "logs" / f"{super_group}_examples" / f"{group_name}_examples"

            if verbose:
                print(f"Rendering {super_group}/{group_name}...")

            _clear_rendered_output(rendered_group_dir, verbose)
            _clear_rendered_output(log_dir, verbose)

            status = _render_notebook_group(
                raw_notebook_dir, rendered_group_dir, log_dir, verbose, debug
            )

            failed = [nb for nb, code in status.items() if code != 0]
            all_failed.extend(failed)
            # Always write status file even on failure; don't stop other groups
            try:
                _report_render_status(log_dir, status, verbose)
            except ValueError:
                pass

    if all_failed:
        print(
            f"WARNING: {len(all_failed)} notebook(s) failed to render:\n"
            + "\n".join(f"  {nb}" for nb in all_failed)
        )


def run_render_notebook_group():
    """Render all notebooks in a specified group (core, creation, estimation,
    evaluation, goldenspike) to reStructuredText format using nbconvert.

    Usage
    -----
    python render_notebooks.py <notebook_group> [--verbose | -v]

    Parameters
    ----------
    notebook_group : str
        The group of notebooks to render. Must be one of 'core', 'creation',
        'estimation', 'evaluation', or 'goldenspike'.
    super_group: str
        The folder that this group of notebooks is found in. Should be one of
        'interactive' or 'pipeline'.
    --verbose, -v : bool, optional
        If specified, enables verbose output.

    Raises
    ------
    ValueError
        If an invalid notebook group or supergroup is provided or if any notebook failed to render.
    """
    group_name, super_group, verbose, debug = _parse_args()
    if verbose:
        print(f"Rendering notebooks in group: {group_name}...")

    repo_root, rail_root = _resolve_repo_paths(super_group)
    raw_notebook_dir = rail_root / f"{super_group}_examples" / f"{group_name}_examples"
    rendered_group_dir = (
        repo_root
        / "docs"
        / f"{super_group}_examples"
        / "rendered"
        / f"{group_name}_examples"
    )

    log_dir = rail_root / "logs" / f"{super_group}_examples" / f"{group_name}_examples"
    
    _clear_rendered_output(rendered_group_dir, verbose)
    _clear_rendered_output(log_dir, verbose)

    status = _render_notebook_group(
        raw_notebook_dir,
        rendered_group_dir,
        log_dir,
        verbose,
        debug,
    )

    _report_render_status(log_dir, status, verbose)


def run_render_all_groups():
    """Entry point: render every notebook group for both interactive and pipeline modes.

    Usage
    -----
    python -m rail.hub.render_notebooks all [--verbose | -v] [--debug | -d]
    # or via the installed console script:
    rail-render-notebooks [--verbose | -v] [--debug | -d]
    """
    verbose = "--verbose" in sys.argv or "-v" in sys.argv
    debug = "--debug" in sys.argv or "-d" in sys.argv
    render_all_groups(verbose=verbose, debug=debug)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "all":
        sys.argv.pop(1)
        run_render_all_groups()
    else:
        run_render_notebook_group()
