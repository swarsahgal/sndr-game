# Hall props

`props.py` turns the Flora props (GLB + reference render) into the files in `models/env/`: each mesh is slimmed to a
triangle budget, the render is laid on from the front as its texture, and shards and the portal get a glow mask.
`envlib.js` is the loader the game uses. The hall layout and its music reactions live in `index.html` (search for `HALL`).
