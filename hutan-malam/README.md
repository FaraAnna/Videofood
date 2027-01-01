# Hutan Malam — dokumentari mini hutan hujan Malaysia (16:9)

Video ~30s yang dijana sepenuhnya dengan kod: 3D prosedural (numpy + Blender Cycles), pasca-produksi, bunyi sintetik dan VO Bahasa Melayu.

- `src/lib.py` — pustaka aset (pokok, paku-pakis, lumut, cendawan, bahan)
- `src/shots.py` — enam shot, tempoh dan gerakan kamera
- `src/render.py` — render bingkai EXR: `python render.py <shot> <exr_dir> --res 1120x630 --spp 8`
- `src/post.py`, `src/finish.py` — kabus, kelip-kelip, grading: `python finish.py <exr_dir> <jpg_dir> 1,2,3,4,5,6`
- `src/vo.py`, `src/audio.py` — VO (model TTS Supertonic) dan runut bunyi

Keperluan: Python 3.13, `bpy numpy scipy pillow soundfile sherpa-onnx OpenEXR`, ffmpeg.
