# Character pipeline

How the three sculpted characters in `models/` were made from the image-to-3D GLBs and the concept images.

1. `prep.py`: turns each model to face the game's way, stands it on the ground at its game height, and lightens it
   (crowd 9,000 triangles, runner 22,000).
2. `concept.py`: cuts each character out of its concept image.
3. `rig.py`: projects the concept image's colours onto the model from the front (backs of heads, the kid's backpack,
   the jacket and vest backs are painted to match), places a skeleton (hips, chest, head, arms with elbows,
   legs with knees), binds the mesh to it, and packs `models/<name>.bin` + `models/characters.json`.
4. The game builds a skinned mesh from those files (`charGeometry` / `charInstance` in index.html) and poses the bones
   from code: the runner's run and jump, the blue kids' wave, the red bruisers' arms-out sway, all on the beat.

Joint heights per character are in `J` at the top of `rig.py`. To swap a character, re-export its GLB and concept image,
update the paths in `prep.py` and `concept.py`, check the joints, and rerun `python3 rig.py`.
