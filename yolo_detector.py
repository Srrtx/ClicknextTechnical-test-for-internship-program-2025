from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, colors
import cv2 as cv

#SEATSIRI DANGJANTA - INTERN 2025
# Load YOLO model
model = YOLO("yolov8n.pt")

def draw_boxes(frame, boxes):
    """Draw detected bounding boxes on image frame"""
    # Create annotator object
    annotator = Annotator(frame)
    for box in boxes:
        class_id = box.cls
        if class_id != 15: continue # show only cat, if not cat skip it 
        # class_name = model.names[int(class_id)]
        class_name = model.names[15] #label class name is cat
        coordinator = box.xyxy[0] 
        confidence = box.conf    
        # Draw bounding box
        annotator.box_label(
            # box=coordinator, label=class_name, color=colors(class_id, True)
            # box=coordinator, label=str(class_id), color=(255,0,0), # show log tensor 15 is cat --> class_num = 15
            box=coordinator, label=class_name, color=(255,0,0) # show log 'tensor 15 is cat'
        )
    return annotator.result()

def detect_object(frame):
    """Detect object from image frame"""
    # Detect object from image frame
    results = model.predict(frame, stream=True)
    
    for result in results:
        frame = draw_boxes(frame, result.boxes)
    return frame

if __name__ == "__main__":
    video_path = "CatZoomies.mp4"
    cap = cv.VideoCapture(video_path)

    # Define the codec and create VideoWriter object
    # video_writer = cv.VideoWriter(
    #     video_path + "_demo.avi", cv.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720)
    # )
    
    while cap.isOpened():
        # Read image frame
        ret, frame = cap.read()
        if not ret:
            break
            # Detect cat from image frame
        frame_result = detect_object(frame)

            # Add text to video
        cv.putText(frame, 
                'Seatsiri + Clicknext-Internship-2024', 
                (600, 50), #position
                cv.FONT_HERSHEY_SIMPLEX, 1, #Font scale
                (0, 0, 255), #color
                2, #thickness
                cv.LINE_AA) 
        
        # Write result to video
        # video_writer.write(frame_result)

        # Show result
        cv.namedWindow("Video", cv.WINDOW_NORMAL)
        cv.imshow("Video", frame_result)

        if cv.waitKey(25) & 0xFF == ord('q'):
            break
        
    # Release the VideoCapture object and close the window
    # video_writer.release()
    cap.release()
    cv.destroyAllWindows()
