import numpy as np
import cv2 as cv
from PIL import Image

def detect_pieces(image_path, min_area_frac=0.005, max_area_frac=0.45, debug_path=None):
    img = cv.imread(image_path)
    if img is None: raise FileNotFoundError(image_path)
    H, W = img.shape[:2]
    scale = min(1200/W, 1600/H, 1.0)
    if scale < 1.0:
        img = cv.resize(img, (int(W*scale), int(H*scale)))
        H, W = img.shape[:2]
    min_area = min_area_frac * H * W
    max_area = max_area_frac * H * W
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    cs = 30
    corners_hsv = np.concatenate([
        hsv[:cs,:cs].reshape(-1,3), hsv[:cs,-cs:].reshape(-1,3),
        hsv[-cs:,:cs].reshape(-1,3), hsv[-cs:,-cs:].reshape(-1,3)])
    hm = np.median(corners_hsv[:,0])
    sm = np.median(corners_hsv[:,1])
    vm = np.median(corners_hsv[:,2])
    table = cv.inRange(hsv,
        (max(0,hm-15),max(0,sm-50),max(0,vm-60)),
        (min(179,hm+15),min(255,sm+50),min(255,vm+60)))
    pmask = cv.bitwise_not(table)
    k = cv.getStructuringElement(cv.MORPH_RECT,(3,3))
    pmask = cv.morphologyEx(pmask, cv.MORPH_OPEN, k, iterations=2)
    pmask = cv.morphologyEx(pmask, cv.MORPH_CLOSE, k, iterations=2)
    cnts,_ = cv.findContours(pmask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    pieces = []
    for cnt in cnts:
        area = cv.contourArea(cnt)
        if area < min_area or area > max_area: continue
        x,y,w,h = cv.boundingRect(cnt)
        if w<30 or h<30: continue
        if max(w,h)/max(min(w,h),1)>6: continue
        hull = cv.convexHull(cnt)
        mask = np.zeros((H,W), dtype=np.uint8)
        cv.fillPoly(mask,[hull],255)
        pi = img.copy(); pi[mask==0]=[255,255,255]
        crop = cv.cvtColor(pi[y:y+h,x:x+w], cv.COLOR_BGR2RGB)
        crop_mask = mask[y:y+h,x:x+w]
        pieces.append({"id":len(pieces),"image":crop,"mask":crop_mask,
            "bbox":(x,y,w,h),"center":(x+w//2,y+h//2),"area":int(area),"contour":cnt})
    pieces.sort(key=lambda p:p["area"], reverse=True)
    for i,p in enumerate(pieces): p["id"]=i
    if debug_path:
        dbg = img.copy()
        for p in pieces:
            x,y,w,h = p["bbox"]
            cv.rectangle(dbg,(x,y),(x+w,y+h),(0,255,0),2)
            cv.putText(dbg,str(p["id"]),(x+5,y+25),cv.FONT_HERSHEY_SIMPLEX,0.8,(0,0,255),2)
        cv.imwrite(debug_path, dbg)
    print(f"  Detected {len(pieces)} pieces")
    return pieces, img, scale

def get_piece_64(piece):
    return np.array(Image.fromarray(piece["image"]).resize((64,64),Image.LANCZOS))

def get_piece_256(piece):
    return np.array(Image.fromarray(piece["image"]).resize((256,256),Image.LANCZOS))

if __name__=="__main__":
    import sys
    path = sys.argv[1] if len(sys.argv)>1 else "/home/sahil/puzzle_rl/data/test_images/backstory_pieces.jpeg"
    pieces,_,_ = detect_pieces(path, debug_path="/tmp/detected.png")
    for p in pieces:
        Image.fromarray(get_piece_256(p)).save(f"/tmp/piece_hq_{p['id']}.png")
    print(f"Saved {len(pieces)} pieces")
