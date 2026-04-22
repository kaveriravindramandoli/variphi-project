import cv2

def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    frames = []
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % fps == 0:
            timestamp = frame_id / fps
            frames.append((frame, timestamp))

        frame_id += 1

    cap.release()
    return frames