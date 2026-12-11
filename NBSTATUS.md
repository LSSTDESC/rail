# RAIL Notebooks
<!--Note that this readme is automatically updated weekly. To make changes to the text here, modify the template in update-readme.py--otherwise, whatever you write here will just be overwritten!-->

![Static Badge](https://img.shields.io/badge/Read_the_Docs-RAIL_Notebooks-blue)

This repository hosts **rendered RAIL notebooks** used in the RAIL documentation. 

It is built as a standalone **Read the Docs subproject** and is linked from the main RAIL docs.

The rendered notebooks provide a stable, browsable reference without requiring users to execute notebooks locally.

## Automation and workflow

Notebook rendering is fully automated and runs weekly via GitHub Actions.

The workflow:

- Converts notebooks in the main RAIL repository to `.rst` using `nbconvert`
- Writes rendered outputs to `docs/` and saves logs to `logs/`
- Updates the status tables below

Rendering logic lives in `render_notebooks.py` and is invoked by the `render-notebooks.yml` workflow.

## Adding notebooks

No changes to this repository are required.

Any notebook added to one of the following RAIL repositories is included automatically:

- core
- creation
- estimation
- evaluation
- goldenspike

### Formatting requirements

- Use **one** top-level markdown heading (`# Title`) per notebook.
- Additional top-level headings may be interpreted as separate documents in Read the Docs.

## Notebook Status

Tables are updated automatically by a weekly workflow.

See more info in each group's log file in `logs/`.

<!--auto update below-->

**Tables last updated:** December 09, 2026


### Pipeline Notebooks
#### Core Notebooks

|   | Notebook |
|---|----------|
| :white_check_mark: | 00_Useful_Utilities.ipynb |
| :x: | 02_FluxtoMag_and_Deredden.ipynb |
| :white_check_mark: | 03_Hyperbolic_Magnitude.ipynb |
| :white_check_mark: | 04_Iterate_Tabular_Data.ipynb |
| :white_check_mark: | 05_Build_Save_Load_Run_Pipeline.ipynb |

#### Creation Notebooks

*Error when parsing output files for this section*

#### Estimation Notebooks

*Error when parsing output files for this section*

#### Evaluation Notebooks

*Error when parsing output files for this section*

#### Goldenspike Notebooks

*Error when parsing output files for this section*


### Interactive Notebooks
#### Core Notebooks

|   | Notebook |
|---|----------|
| :x: | FluxtoMag_and_Deredden.ipynb |
| :white_check_mark: | Hyperbolic_Magnitude.ipynb |

#### Creation Notebooks

*Error when parsing output files for this section*

#### Estimation Notebooks

*Error when parsing output files for this section*

#### Evaluation Notebooks

*Error when parsing output files for this section*

#### Goldenspike Notebooks

*Error when parsing output files for this section*


