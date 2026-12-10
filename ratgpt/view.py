import base64
from io import BytesIO

from PIL import Image, ImageDraw

from .config import BITS


def rat(draw, x, y, direction, color):
    draw.line((x-8*direction, y, x-15*direction, y+4, x-20*direction, y), fill='#c99a9a', width=2)
    draw.ellipse((x-8, y-5, x+8, y+5), fill=color)
    draw.ellipse((x+direction*5-4, y-4, x+direction*5+4, y+4), fill=color)
    draw.ellipse((x+direction*3-3, y-8, x+direction*3+3, y-3), fill='#e4b0a4')
    draw.ellipse((x+direction*8-1, y-2, x+direction*8+1, y), fill='#10141c')


def animation(ops, token):
    selected = [o for o in ops if o['name'] in ('01 / Query', '02 / Key', '03 / Value', '04 / QK attention', '05 / Attention × value', '06 / Attention output', '07 / Feed-forward expand', '08 / Feed-forward contract', '09 / Vocabulary logits')]
    frames = []
    for frame in range(10):
        t = frame / 9
        im = Image.new('RGB', (900, 360), '#0b1320')
        d = ImageDraw.Draw(im)
        for index, op in enumerate(selected):
            x0, y0 = (index % 3)*300, (index // 3)*120
            row = op['a'][-1]
            col = token if index == len(selected)-1 else max(range(len(op['out'][-1])), key=op['out'][-1].__getitem__)
            for j in range(6):
                k = j % len(row)
                a, b = row[k], op['b'][k][col]
                i, h = (j+index)%BITS, (2*j+index)%BITS
                pa, pb = (abs(a)>>i)&1, (abs(b)>>h)&1
                cx, cy = x0+50+100*(j%3), y0+30+60*(j//3)
                d.rectangle((cx-47,cy-27,cx+47,cy+27), fill='#142333', outline='#2f4157')
                d.line((cx-43,cy,cx+43,cy), fill='#3c5065')
                d.line((cx,cy-24,cx,cy+24), fill='#3c5065')
                if pa and pb and t>=.5 and not op['disabled']:
                    sign = 1 if (a<0)==(b<0) else -1
                    y = cy-sign*(t-.5)*36
                    color = '#62efcf' if sign>0 else '#ff8398'
                    rat(d,cx-5,y,1,color)
                    rat(d,cx+5,y,-1,color)
                else:
                    dx = 30*abs(1-2*t)
                    if pa:
                        rat(d,cx-dx,cy,1,'#e5d9c3')
                    if pb:
                        rat(d,cx+dx,cy,-1,'#8fa7d4')
        frames.append(im)
    buf = BytesIO()
    frames[0].save(buf, format='GIF', save_all=True, append_images=frames[1:], duration=65, loop=0)
    return '<img alt="Collision replay" style="width:100%;border-radius:8px" src="data:image/gif;base64,' + base64.b64encode(buf.getvalue()).decode() + '">'
