import cv2, numpy as np, glob, os
from PIL import Image, ImageDraw
W,H=608,612
def shapes(draw,old,fill=255,grow=0):
    g=grow
    # latest comment bubble, heart circle, prev 1, prev 2 (frame coords)
    if old: draw.rounded_rectangle((88-g,266-g,468+g,322+g),radius=28+g,fill=fill); draw.ellipse((480-g,266-g,536+g,322+g),fill=fill)
    else:   draw.rounded_rectangle((88-g,266-g,468+g,378+g),radius=56+g,fill=fill); draw.ellipse((480-g,294-g,536+g,349+g),fill=fill)
    draw.rounded_rectangle((88-g,388-g,392+g,440+g),radius=26+g,fill=fill)
    draw.rounded_rectangle((88-g,450-g,318+g,502+g),radius=26+g,fill=fill)
# hole to refill in generated images = old + new shapes, grown
hole=Image.new('L',(W,H),0); d=ImageDraw.Draw(hole); shapes(d,True,grow=10); shapes(d,False,grow=10)
hole=np.array(hole)>0
hole[:, :84]=False
glass=Image.new('L',(W,H),0); ImageDraw.Draw(glass).rounded_rectangle((44,42,552,554),radius=60,fill=255)
glass=np.array(glass)>0
keep=((~hole)&glass).astype(np.float32)
for f in sorted(glob.glob('assets/raw/surface_*.jpg')):
    im=cv2.imread(f).astype(np.float32)
    im8=im.astype(np.uint8); outside=(~glass)
    # keep the glass edge out of the fill: inpaint the hole + the outside-glass ring at 1/4 size, then upscale
    q=4; sm=cv2.resize(im8,(W//q,H//q),interpolation=cv2.INTER_AREA)
    hm=cv2.resize((hole|outside).astype(np.uint8)*255,(W//q,H//q),interpolation=cv2.INTER_NEAREST)
    hm=cv2.dilate(hm,np.ones((3,3),np.uint8))
    fl=cv2.inpaint(sm,hm,9,cv2.INPAINT_TELEA)
    fl=cv2.GaussianBlur(cv2.resize(fl,(W,H),interpolation=cv2.INTER_CUBIC),(0,0),5).astype(np.float32)
    out=np.where(hole[...,None],fl,im)
    soft=cv2.GaussianBlur(hole.astype(np.float32),(0,0),3)[...,None]
    res=im*(1-soft)+out*soft
    cv2.imwrite('assets/'+os.path.basename(f),np.clip(res,0,255).astype(np.uint8),[cv2.IMWRITE_JPEG_QUALITY,88])
# Figma 1.1 bubbles only (antialiased mask via 4x supersample of simple shapes)
S=4; m=Image.new('L',(W*S,H*S),0); d=ImageDraw.Draw(m)
def sc(draw):
    class P:
        def rounded_rectangle(self,b,radius,fill): draw.rounded_rectangle(tuple(v*S for v in b),radius=radius*S,fill=fill)
        def ellipse(self,b,fill): draw.ellipse(tuple(v*S for v in b),fill=fill)
    return P()
shapes(sc(d),False)
m=m.resize((W,H),Image.LANCZOS)
s11=Image.open('/mnt/attach/outputs/anchor-panel-surface-1.1.png').convert('RGBA')
a=np.array(s11); a[...,3]=(a[...,3].astype(np.float32)*np.array(m)/255).astype(np.uint8)
Image.fromarray(a).save('assets/bubbles.png')
print('ok')
