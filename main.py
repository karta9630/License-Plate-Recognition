#!/usr/bin/env python3
import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import pytesseract
import re
from ultralytics import YOLO

my_dict = []


class Identify:
    def __init__(self):
        rospy.init_node('license_plate_recognition', anonymous=True)
        self.image_pub = rospy.Publisher('/camera', Image, queue_size=20)  # 最新20 筆影像
        self.bridge = CvBridge()
        # 車牌辨識模型
        self.model = YOLO("best.pt")
        self.cap = cv2.VideoCapture(0)  # 開鏡頭
        if not self.cap.isOpened():
            rospy.logerr("error")
            exit()

    # Tesseract 文字辨識
    def Tesseract(self, roi):
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, threshold_roi = cv2.threshold(gray_roi, 128, 255, cv2.THRESH_BINARY)  # 2分去雜質小於128為黑色 其他為白背景
        custom_config = r'--oem 3 --psm 7'  # 最佳OCR 引擎、 偵測單行
        text = pytesseract.image_to_string(threshold_roi, config=custom_config)
        out = re.sub(r'[^A-Z0-9-|]', '', text)  # 文字處裡 避免特殊符號
        find=0 
        if re.match(r'^[A-Z0-9|].*[A-Z0-9|]$', out):
            my_dict.append(out)
            find = my_dict.count(out)
        if find > 1:  # 提高正確率
            return out.strip()
        else :
            return " "
            
    def start(self):
        rate = rospy.Rate(20)  # 20 Hz / sec
        while not rospy.is_shutdown():
            ret, frame = self.cap.read()
            if ret:
                # 進行車牌偵測
                results = self.model.predict(source=frame, conf=0.5, verbose=False)
                plates = []  # 儲檢測到的車牌框線位置

                for result in results[0].boxes:
                    x1, y1, x2, y2 = result.xyxy[0].int().tolist()
                    plates.append([x1, y1, x2 - x1, y2 - y1])  # 存儲車牌位置 (x1, y1, 寬度, 高度)

                for plate in plates:
                    x1, y1, w, h = plate
                    roi = frame[y1:y1 + h, x1:x1 + w]  # 抓取車牌區域
                    plate_text = self.Tesseract(roi)  # 文字辨識
                    cv2.rectangle(frame, (x1, y1), (x1 + w, y1 + h), (0, 255, 0), 2)  # 繪製矩形框
                    cv2.putText(frame, plate_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                    rospy.loginfo(f"Detected License Plate: {plate_text}")

                # 將影像轉為 ROS 訊息發佈
                ros_image = self.bridge.cv2_to_imgmsg(frame, "bgr8")
                self.image_pub.publish(ros_image)
                cv2.imshow("License Plate Recognition", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            rate.sleep()


if __name__ == '__main__':
    try:
        node = Identify()
        node.start()
    except rospy.ROSInterruptException:
        rospy.loginfo("License Plate Recognition Node Stopped.")
