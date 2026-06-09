# 实验：摄像头暗光增强与热力图效果展示
import cv2
import numpy as np
import sys
sys.path.insert(0, r"D:\desk\毕业设计\fushi")

# 导入增强与手部检测
from detect.utils.light_enhance import MotionHeatmapEnhancer
from detect.third_party.mediapipe_wrapper import MediaPipeHandDetector

def draw_landmarks(frame, landmarks):
	if landmarks is None:
		return frame
	vis = frame.copy()
	h, w = vis.shape[:2]
	for x, y, z in landmarks:
		px = int(x * w)
		py = int(y * h)
		cv2.circle(vis, (px, py), 3, (0, 255, 0), -1)
	return vis

def main():

	enhancer = MotionHeatmapEnhancer()
	detector = MediaPipeHandDetector(max_num_hands=1)
	cap = cv2.VideoCapture(0)
	if not cap.isOpened():
		print('无法打开摄像头')
		return

	prev_landmarks = None
	prev_center = None
	motion_strength = 0.0

	while True:
		ret, frame = cap.read()
		if not ret:
			print('无法读取摄像头帧')
			break

		# 检测手部关键点
		result = detector.detect(frame)
		landmarks = result.landmarks if result.detected and result.landmarks is not None else None
    
		# 运动强度估计
		if landmarks is not None:
			pts = np.asarray(landmarks, dtype=np.float32)
			center = np.mean(pts[:, :2], axis=0)
			if prev_center is not None:
				motion = np.linalg.norm(center - prev_center)
				motion_strength = 0.7 * motion_strength + 0.3 * motion
			prev_center = center
		else:
			prev_center = None
			motion_strength = 0.0
		prev_landmarks = landmarks

		# 增强与热力图
		enhanced, heatmap, meta = enhancer.enhance(frame, prev_landmarks, motion_strength)

		# 热力图伪彩色
		heatmap_color = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)

		# 可选：关键点可视化
		frame_vis = draw_landmarks(frame, landmarks)
		enhanced_vis = draw_landmarks(enhanced, landmarks)

		# 拼接显示
		show = np.hstack([
			frame,
			enhanced_vis,
			heatmap_color
		])
		cv2.imshow('原图 | 增强后 | 热力图', show)

		key = cv2.waitKey(1)
		if key == 27:
			break

	cap.release()
	cv2.destroyAllWindows()

if __name__ == '__main__':
	main()
