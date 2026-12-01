# Datasets & Credits: MotionAI-LayeredMix-open

The bundled model `Sources/Motion/Resources/MotionAI-LayeredMix-open.mlpackage` was trained from random initialization on the open data below and nothing else. No game footage, no non-commercial datasets and no other model's weights were used.

| Source | Split | License | Official source |
| --- | --- | --- | --- |
| Original procedural scenes made for this project: generated geometry, textures, translucent panels, scrolling map insets, text, thin structures, fades | Train, validation, test (split by whole scene) | CC0 1.0, dedicated by the Motion project | Generated |
| *Big Buck Bunny*, Sunflower 1080p60 edition | Train | CC BY 3.0. © 2008 Blender Foundation / www.bigbuckbunny.org; Sunflower edition changes © 2013 Janus B. Kristensen | [peach.blender.org](https://peach.blender.org/about/) · [download](https://download.blender.org/demo/movies/BBB/bbb_sunflower_1080p_60fps_normal.mp4.zip) |
| *Sintel*, 2010 1080p edition | Validation | CC BY 3.0. © Blender Foundation / www.sintel.org | [durian.blender.org](https://durian.blender.org/sharing/) · [download](https://download.blender.org/demo/movies/Sintel.2010.1080p.mkv) |
| *Tears of Steel*, 1920-wide edition | Test | CC BY 3.0. (CC) Blender Foundation / mango.blender.org | [mango.blender.org](https://mango.blender.org/sharing/) · [download](https://download.blender.org/demo/movies/ToS/) |

Only picture was used. Films and generated scenes were scaled and padded to 1920 × 1080, encoded as low-latency HEVC Main 10 at 30 FPS (about 14 Mb/s, no B-frames), decoded, and the decoded endpoints were used as model inputs. The native in-between frames of each source served as the targets. No film frames are included in this repository.

## Source hashes (SHA-256)

| File | SHA-256 |
| --- | --- |
| Big Buck Bunny official ZIP | `68c456673409f8df09b80d0afe29ecb38ef110551fa8a93c83e54a96ebdaec78` |
| Big Buck Bunny extracted MP4 | `3aa2d8946ec7cf3b50b7148fb3338ca421e6ec34987b20a4044845d674794e3e` |
| Sintel official MKV | `fae11ed41b2c99dfbeabce7ea5458446e21e7b840a982f510f2341919c3d9920` |
| Tears of Steel official ZIP | `58f2dd086aeefe110b10a6d9d7529faa68cf6ec3035eb2410036b1e7896f426a` |
| Tears of Steel extracted MOV | `bd2b5bc6c16d4085034f47ef7e4b3938afe86b4eec4ac3cf2685367d3b0b23b0` |

## Licenses

- The model weights are released under the repository's MIT license, with the attributions above preserved as the CC BY 3.0 sources require.
- The generated training scenes are CC0 1.0.
- Apple's VideoToolbox (motion estimation) and Core ML (model execution) are used through public system APIs.
