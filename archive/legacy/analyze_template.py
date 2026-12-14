from pptx import Presentation
from pptx.util import Inches, Pt, Emu

prs = Presentation(r'C:\Minor Dataset\Project Presentation Template.pptx')
print(f'Slide width: {prs.slide_width}, height: {prs.slide_height}')
print(f'Slides: {len(prs.slides)}')
print(f'Layouts: {[l.name for l in prs.slide_layouts]}')
print()
for idx, slide in enumerate(prs.slides):
    print(f'=== SLIDE {idx+1} (layout: {slide.slide_layout.name}) ===')
    for shape in slide.shapes:
        info = f'  {shape.shape_type} | name="{shape.name}"'
        if hasattr(shape, 'image'):
            info += ' [IMAGE]'
        print(info)
        if shape.has_text_frame:
            for pi, para in enumerate(shape.text_frame.paragraphs):
                text = para.text.strip()
                if text:
                    font_info = ''
                    if para.runs:
                        r = para.runs[0]
                        try:
                            c = str(r.font.color.rgb) if r.font.color.type is not None else 'theme'
                        except:
                            c = 'none'
                        font_info = f' [font={r.font.name}, sz={r.font.size}, bold={r.font.bold}, color={c}]'
                    print(f'    "{text}"{font_info}')
    print()
