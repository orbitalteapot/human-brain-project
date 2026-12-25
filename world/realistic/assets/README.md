Your own files for the realistic world go here: textures for the house's surfaces (your
own photos, or your home scan's textures), furniture models, figures and a night sky.
Nothing is downloaded into this folder, and nothing in it is ever committed.

    materials/<role>/albedo.jpg   (+ normal, roughness, ao, height: .jpg or .png)
    models/<role>/<name>.glb      (.glb, .gltf or .fbx)
    humans/<name>.glb             being, visitor, Marit, Tobias, Ingrid, Nora or default
    sky/night.jpg                 (.jpg, .png or .hdr)

Then `python world/realistic/own_assets.py` registers them in `manifest.json` (its
`--roles` lists the names the world understands). In containers, `./hbp fetch` on the world
PC copies this folder into the world's assets volume and registers it there. Without files
of your own the house is drawn as the project draws it (docs/realistic-world.md).
