# Pro references

Swing Lab's coach compares each swing with a reference file here, built by `ml/build_reference.py`.
Pick the golfer to swing like from the dropdown in the Coach panel. On GitHub Pages it lists every file named in
`index.json` that exists in this folder. To add a golfer: run `ml/build_reference.py`, copy the .json here, and
add a line to `index.json` if it isn't listed. When you open `index.html` straight from disk, use **Load reference**
instead; every reference you load is remembered in that browser and stays in the dropdown.

Each file holds only averaged body angles and timings, no video. They are derived from the
[GolfDB](https://github.com/wmcnally/golfdb) dataset (McNally et al., 2019), licensed CC BY-NC 4.0:
personal, non-commercial use only.
