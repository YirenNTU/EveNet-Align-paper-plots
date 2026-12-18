# Figure 2 at REVTeX print size

[Full figure](Figure2_with_legend.pdf) · [Dark swatch outlines](Figure2_outlined.pdf) · [Without the key](Figure2.pdf)

The two complete figures use the same three vector PDFs. Only the swatch edges differ.
Use the files in this directory together. The standalone plots one directory above retain their original individual aspect ratios.

| Component | Width | Height |
|---|---:|---:|
| [Distribution (a)](Figure2_a.pdf) | 86.46 mm | 61.50 mm |
| [Precision (b)](Figure2_b.pdf) | 86.46 mm | 61.50 mm |
| [Pulls (c)](Figure2_c.pdf) | 179.24 mm | 45.00 mm |

For manual placement, use 100% scale. Align (a) and (b) along their top edges with a 6.33 mm gap. Place (c) 3 mm below their page boxes. Center the [plain](Figure2_legend.pdf) or [outlined](Figure2_legend_outlined.pdf) key 2.5 mm above the top row.

## LaTeX

- Include the complete PDF with `\includegraphics[width=\linewidth]{Figure2_with_legend.pdf}` in a figure* environment.
- To reposition the individual files, edit Figure2_layout.tex and run `pdflatex Figure2_with_legend.tex` from this directory. To select the darker outlines, define `\newcommand{\FigTwoLegend}{legend_outlined}` before loading the layout.
- Run `pdflatex Figure2_revtex.tex` for an example with the paper caption. The example reads the three panels and one key separately. It looks for the caption here or one directory above.

## Regeneration

From paper_plots, run `python3 Figure2.py --output output/figure2 --assemble`. The composite PDFs and PNG previews appear under output/figure2/print. This option uses pdfLaTeX with graphicx and standalone, plus Poppler's pdftoppm. Omit --assemble to redraw the component PDFs with Matplotlib alone. The print geometry and swatch edges are configured in figure2_config.py.
