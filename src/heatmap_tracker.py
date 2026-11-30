from ultralytics import YOLO
import cv2
import numpy as np
import pandas as pd
import os

os.makedirs("outputs",exist_ok=True)
Video_path=os.path.join("data","input.mp4")
output_video=os.path.join("outputs","output_heatmap.mp4")
output_csv=os.path.join("outputs","human_count_log.csv")
output_img=os.path.join("outputs","final_heatmap.png")

model=YOLO("yolo11x.pt")
cap=cv2.VideoCapture(Video_path)

if not cap.isOpened():
    raise IOError(f"Could not open video file:{Video_path}")

frame_width=int(cap.get(3))
frame_height=int(cap.get(4))
fps=cap.get(cv2.CAP_PROP_FPS)
total_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Video:{frame_width}x{frame_height},{fps:.1f} FPS,{total_frames} Frames")

out=cv2.VideoWriter(output_video,cv2.VideoWriter_fourcc(*"mp4v"),fps,(frame_width,frame_height))
heatmap=np.zeros((frame_height,frame_width),dtype=np.float32)

log_data=[]
frame_num=0

HEAT_INTENSITY=15
DECAY_RATE=0.98
BLOB_RADIUS=40

while cap.isOpened():
    ret,frame=cap.read()
    if not ret:
        break

    results=model(frame,verbose=False,classes=[0])
    boxes=results[0].boxes
    human_count=len(boxes)
    heatmap*=DECAY_RATE

    for box in boxes.xyxy:
        x1,y1,x2,y2=box.cpu().numpy()
        cx=int((x1+x2)/2)
        cy=int(y2)

        temp=np.zeros_like(heatmap)
        cv2.circle(temp,(cx,cy),BLOB_RADIUS,HEAT_INTENSITY,-1)
        heatmap+=temp

    heatmap_norm=np.clip(heatmap,0,255).astype(np.uint8)
    heatmap_color=cv2.applyColorMap(heatmap_norm,cv2.COLORMAP_JET)
    overlay=cv2.addWeighted(frame,0.6,heatmap_color,0.4,0)
    annotated=results[0].plot(img=overlay)

    cv2.putText(annotated,f"Humans:{human_count}",(20,40),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,255,0),3)
    out.write(annotated)

    log_data.append({
        "frame":frame_num,
        "timestamp":round(frame_num/fps,2),
        "human_count":human_count
    })
    frame_num+=1

    if frame_num%30==0:
        print(f"Processed {frame_num}/{total_frames} frames")

cap.release()
out.release()

df=pd.DataFrame(log_data)
df.to_csv(output_csv,index=False)
print(df.describe())

final_heatmap=cv2.applyColorMap(np.clip(heatmap,0,255).astype(np.uint8),cv2.COLORMAP_JET)
cv2.imwrite(output_img,final_heatmap)

print(f"Done. Saved {output_video}, {output_csv}, {output_img}")
