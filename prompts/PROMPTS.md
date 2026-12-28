# Bokeh prompts

SDXL's CLIP encoders read about 77 tokens at a time. A long essay prompt may be cut off,
so keep the SDXL version short and put exclusions in the negative field.

## SDXL positive
photograph, 85mm f/1.4, [SUBJECT] in tack-sharp focus, [ACTION about to happen],
soft out-of-focus [FOREGROUND] framing the edge, creamy bokeh background,
volumetric haze, rim light, natural skin texture, gentle film grain

## SDXL negative
deep focus, everything sharp, flat lighting, plastic skin, oversharpened, HDR,
polygonal bokeh, text, watermark, cartoon

## Long-prompt models (LLM text encoder, e.g. Qwen-Image, FLUX)
A photorealistic photograph on a full-frame camera with an 85mm lens at f/1.4.
Three clear depth planes. Foreground: [ELEMENT], very close to the lens and melted into
large soft shapes. Subject: [SUBJECT], critically sharp, side-lit, with real skin and
fabric texture. Background: [PLACE], receding into haze with large round luminous
highlights. The moment is just before [NEXT EVENT]: weight shifting, fabric lifting,
eyes beginning to turn. Deep but open shadows, unclipped highlights, restrained colour.

If you post-process with nbp, generate with LESS blur (f/4 wording) so it is not blurred twice.
