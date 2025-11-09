import cv2
import numpy as np
import time
from collections import Counter
from PIL import ImageFont, ImageDraw, Image


class FingerCountingRecognizer:
    """손가락 숫자 인식 시스템"""
    
    def __init__(self):
        # 피부색 범위 설정
        self.lower_skin_ycrcb = np.array([0, 133, 77], dtype=np.uint8)
        self.upper_skin_ycrcb = np.array([255, 173, 127], dtype=np.uint8)
        self.lower_skin_hsv = np.array([0, 20, 70], dtype=np.uint8)
        self.upper_skin_hsv = np.array([20, 255, 255], dtype=np.uint8)
        
        # 화면 크기
        self.screen_width = 1280
        self.screen_height = 720
        
        # ROI 영역
        self.roi_top = 100
        self.roi_bottom = 620
        self.roi_left = 340
        self.roi_right = 940
        
        # 인식 결과 표시
        self.result_gesture = ""
        self.result_color = (255, 255, 255)
        self.show_result_until = 0
        self.result_duration = 3.0
        
        # 인트로 화면
        self.show_intro = True
        self.intro_start_time = None
        self.intro_duration = 3.0
        
        # 디버깅 정보
        self.fingertips = []
        self.defect_count = 0
        
        # 한글 폰트 로드
        self._load_fonts()
    
    def _load_fonts(self):
        """폰트 로드"""
        try:
            self.font_large = ImageFont.truetype("malgun.ttf", 60)
            self.font_medium = ImageFont.truetype("malgun.ttf", 40)
            self.font_small = ImageFont.truetype("malgun.ttf", 30)
            self.font_tiny = ImageFont.truetype("malgun.ttf", 24)
        except:
            try:
                self.font_large = ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf", 60)
                self.font_medium = ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf", 40)
                self.font_small = ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumGothic.ttf", 30)
                self.font_tiny = ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumGothic.ttf", 24)
            except:
                self.font_large = ImageFont.load_default()
                self.font_medium = ImageFont.load_default()
                self.font_small = ImageFont.load_default()
                self.font_tiny = ImageFont.load_default()
    
    def put_korean_text(self, frame, text, position, font, color=(255, 255, 255)):
        """한글 텍스트 렌더링"""
        try:
            img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(img_pil)
            draw.text(position, text, font=font, fill=(color[2], color[1], color[0]))
            return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        except:
            cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            return frame
    
    def get_hand_mask(self, roi):
        """피부색 기반 손 마스크 생성"""
        # YCrCb 색공간 피부색 검출
        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        mask_ycrcb = cv2.inRange(ycrcb, self.lower_skin_ycrcb, self.upper_skin_ycrcb)
        
        # HSV 색공간 피부색 검출
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask_hsv = cv2.inRange(hsv, self.lower_skin_hsv, self.upper_skin_hsv)
        
        # 두 마스크 결합
        mask = cv2.bitwise_or(mask_ycrcb, mask_hsv)
        
        # 노이즈 제거
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        
        return mask
    
    def filter_valid_hand(self, contours):
        """유효한 손 윤곽선 필터링"""
        if not contours:
            return None
        
        valid_contours = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 5000 or area > 80000:
                continue
            
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = float(w) / h if h > 0 else 0
            if aspect_ratio < 0.3 or aspect_ratio > 1.5:
                continue
            
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            if hull_area > 0:
                solidity = float(area) / hull_area
                if solidity < 0.6:
                    continue
            
            valid_contours.append((contour, area))
        
        return max(valid_contours, key=lambda x: x[1])[0] if valid_contours else None
    
    def find_hand_center(self, contour):
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            return (cx, cy)
        return None
    
    def calculate_angle(self, v1, v2):
        """두 벡터 사이 각도 계산"""
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        
        if norm1 == 0 or norm2 == 0:
            return 180
        
        cos_angle = np.dot(v1, v2) / (norm1 * norm2)
        angle = np.arccos(np.clip(cos_angle, -1.0, 1.0)) * 180 / np.pi
        return angle
    
    def distance_between_points(self, p1, p2):
        """두 점 사이 거리"""
        return int(np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2))
    
    def get_finger_position(self, contour, center):
        """손가락 끝 위치 검출"""
        if center is None:
            return []
        
        cx, cy = center
        
        # Contour 단순화 및 Hull 추출
        contour = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        hull = cv2.convexHull(contour)
        
        points1 = [tuple(point[0]) for point in hull if cy > point[0][1]]
        
        # Convexity Defects 분석
        hull_indices = cv2.convexHull(contour, returnPoints=False)
        if len(hull_indices) < 3:
            self.fingertips = points1
            return points1
        
        try:
            defects = cv2.convexityDefects(contour, hull_indices)
            if defects is None:
                self.fingertips = points1
                return points1
            
            points2 = []
            self.defect_count = 0
            
            for i in range(defects.shape[0]):
                s, e, f, d = defects[i, 0]
                start = tuple(contour[s][0])
                end = tuple(contour[e][0])
                far = tuple(contour[f][0])
                
                angle = self.calculate_angle(
                    np.array(start) - np.array(far),
                    np.array(end) - np.array(far)
                )
                
                if angle < 90:
                    self.defect_count += 1
                    if start[1] < cy:
                        points2.append(start)
                    if end[1] < cy:
                        points2.append(end)
            
            # 결합 및 중복 제거
            points = list(set(points1 + points2))
            
            # 최종 각도 검증
            new_points = []
            for p0 in points:
                idx = -1
                for i, c0 in enumerate(contour):
                    c0 = tuple(c0[0])
                    if p0 == c0 or self.distance_between_points(p0, c0) < 20:
                        idx = i
                        break
                
                if idx >= 0:
                    prev_idx = idx - 1 if idx > 0 else len(contour) - 1
                    next_idx = idx + 1 if idx < len(contour) - 1 else 0
                    
                    prev = tuple(contour[prev_idx][0])
                    next_pt = tuple(contour[next_idx][0])
                    
                    angle = self.calculate_angle(
                        np.array(prev) - np.array(p0),
                        np.array(next_pt) - np.array(p0)
                    )
                    
                    if angle < 90:
                        new_points.append(p0)
            
            self.fingertips = new_points
            return new_points
            
        except:
            self.fingertips = points1
            return points1
    
    def recognize_gesture(self, fingers):
        """손가락 개수를 제스처로 변환"""
        fingers = min(fingers, 5)
        
        gestures = {
            0: ("ZERO", (0, 0, 255)),
            1: ("ONE", (255, 0, 255)),
            2: ("TWO", (0, 255, 255)),
            3: ("THREE", (255, 255, 0)),
            4: ("FOUR", (255, 128, 0)),
            5: ("FIVE", (0, 255, 0))
        }
        
        return gestures.get(fingers, ("UNCLEAR", (128, 128, 128)))
    
    def capture_gesture_with_sampling(self, cap):
        """2초간 샘플링하여 손가락 개수 인식"""
        finger_samples = []
        start_time = time.time()
        sample_duration = 2.0
        
        while time.time() - start_time < sample_duration:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (self.screen_width, self.screen_height))
            
            cv2.rectangle(frame, (self.roi_left, self.roi_top),
                         (self.roi_right, self.roi_bottom), (0, 255, 0), 6)
            
            roi = frame[self.roi_top:self.roi_bottom, self.roi_left:self.roi_right]
            mask = self.get_hand_mask(roi)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hand_contour = self.filter_valid_hand(contours)
            
            if hand_contour is not None:
                center = self.find_hand_center(hand_contour)
                fingertips = self.get_finger_position(hand_contour, center)
                fingers = min(len(fingertips), 5)
                finger_samples.append(fingers)
                
                cv2.drawContours(roi, [hand_contour], -1, (0, 255, 0), 3)
                if center:
                    cv2.circle(roi, center, 12, (255, 0, 255), -1)
                for tip in self.fingertips:
                    cv2.circle(roi, tip, 15, (0, 255, 255), -1)
                    cv2.circle(roi, tip, 18, (255, 255, 255), 3)
                
                frame = self.put_korean_text(frame, f"손가락: {fingers}개",
                    (self.roi_left, self.roi_bottom + 20), self.font_medium, (0, 255, 255))
            
            # 샘플링 진행 상황 표시
            elapsed = time.time() - start_time
            remaining = sample_duration - elapsed
            progress = int((elapsed / sample_duration) * 100)
            
            cv2.rectangle(frame, (200, 300), (1080, 420), (0, 0, 0), -1)
            frame = self.put_korean_text(frame, "샘플링 중...",
                (490, 290), self.font_large, (0, 255, 255))
            frame = self.put_korean_text(frame, f"{remaining:.1f}초 남음",
                (550, 370), self.font_small, (255, 255, 255))
            
            # 진행률 바
            bar_width = 800
            bar_x = 240
            bar_y = 450
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + 40), (50, 50, 50), -1)
            fill_width = int(progress / 100 * bar_width)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_width, bar_y + 40), (0, 255, 0), -1)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + 40), (255, 255, 255), 3)
            cv2.putText(frame, f"{progress}%", (bar_x + bar_width // 2 - 50, bar_y + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            
            cv2.imshow('손가락 숫자 세기', frame)
            cv2.waitKey(1)
        
        if not finger_samples:
            return None
        
        # 최빈값 계산
        finger_counter = Counter(finger_samples)
        most_common_fingers, count = finger_counter.most_common(1)[0]
        gesture, color = self.recognize_gesture(most_common_fingers)
        
        # 결과 화면 표시
        self.show_sampling_result(cap, finger_counter, len(finger_samples), 
                                  most_common_fingers, count, gesture, color)
        
        return gesture, color, most_common_fingers
    
    def show_sampling_result(self, cap, finger_counter, total_samples, 
                            most_common, count, gesture, gesture_color):
        """샘플링 결과 화면 표시 (3초)"""
        start_time = time.time()
        display_duration = 3.0
        
        while time.time() - start_time < display_duration:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (self.screen_width, self.screen_height))
            
            # ROI 표시
            cv2.rectangle(frame, (self.roi_left, self.roi_top),
                         (self.roi_right, self.roi_bottom), (0, 255, 0), 2)
            
            # 상단 중앙: 결과 박스
            cv2.rectangle(frame, (300, 30), (980, 200), (0, 0, 0), -1)
            cv2.rectangle(frame, (300, 30), (980, 200), gesture_color, 6)
            cv2.putText(frame, gesture, (500, 135),
                       cv2.FONT_HERSHEY_SIMPLEX, 2.5, gesture_color, 6)
            
            # 왼쪽 패널: 샘플링 통계
            panel_x = 20
            panel_y = 100
            panel_width = 300
            panel_height = 480
            
            cv2.rectangle(frame, (panel_x, panel_y), 
                         (panel_x + panel_width, panel_y + panel_height), 
                         (40, 40, 40), -1)
            cv2.rectangle(frame, (panel_x, panel_y), 
                         (panel_x + panel_width, panel_y + panel_height), 
                         (0, 255, 255), 3)
            
            y = panel_y + 15
            frame = self.put_korean_text(frame, "샘플링 결과", 
                (panel_x + 40, y-10), self.font_medium, (0, 255, 255))
            
            y += 50
            cv2.line(frame, (panel_x + 10, y), (panel_x + panel_width - 10, y), 
                    (100, 100, 100), 2)
            
            y += 15
            frame = self.put_korean_text(frame, f"총 샘플: {total_samples}개",
                (panel_x + 20, y), self.font_small, (255, 255, 255))
            
            y += 45
            frame = self.put_korean_text(frame, "손가락 개수 분포:",
                (panel_x + 20, y), self.font_tiny, (200, 200, 200))
            
            # 손가락 개수별 분포
            y += 35
            for fingers in range(6):
                cnt = finger_counter.get(fingers, 0)
                percentage = (cnt / total_samples) * 100 if total_samples > 0 else 0
                
                # 손가락 개수 표시
                frame = self.put_korean_text(frame, f"{fingers}개:",
                    (panel_x + 20, y), self.font_tiny, (255, 255, 255))
                
                # 횟수와 퍼센트 표시
                cv2.putText(frame, f"{cnt:2d} ({percentage:4.1f}%)",
                           (panel_x + 70, y + 18),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
                
                # 바 그래프 
                bar_width_max = 200
                bar_width = int((percentage / 100) * bar_width_max)
                bar_x = panel_x + 70
                bar_y = y + 25
                bar_height = 12
                
                # 배경 바
                cv2.rectangle(frame, (bar_x, bar_y), 
                             (bar_x + bar_width_max, bar_y + bar_height), 
                             (60, 60, 60), -1)
                
                # 실제 바
                bar_color = (0, 255, 0) if fingers == most_common else (100, 150, 255)
                if bar_width > 0:
                    cv2.rectangle(frame, (bar_x, bar_y), 
                                 (bar_x + bar_width, bar_y + bar_height), 
                                 bar_color, -1)
                
                # 테두리
                cv2.rectangle(frame, (bar_x, bar_y), 
                             (bar_x + bar_width_max, bar_y + bar_height), 
                             (150, 150, 150), 1)
                
                y += 45
            
            # 최종 결과
            y += 10
            cv2.line(frame, (panel_x + 10, y), (panel_x + panel_width - 10, y), 
                    (100, 100, 100), 2)
            
            y += 20
            frame = self.put_korean_text(frame, "최종 인식:",
                (panel_x + 20, y+65), self.font_small, (255, 255, 0))
            
            y += 35
            result_percentage = (count / total_samples) * 100 if total_samples > 0 else 0
            frame = self.put_korean_text(frame, f"{most_common}개 ({result_percentage:.1f}%)",
                (panel_x + 20, y+65), self.font_medium, (0, 255, 0))
            
            # 남은 시간
            remaining = display_duration - (time.time() - start_time)
            if int(remaining * 2) % 2 == 0:
                frame = self.put_korean_text(frame, f"{int(remaining)}초 후 사라짐",
                    (panel_x + 70, panel_y + panel_height+10), 
                    self.font_tiny, (255, 255, 255))
            
            cv2.imshow('손가락 숫자 세기', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
    
    def draw_welcome_screen(self, frame):
        """시작 안내 화면"""
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (self.screen_width, self.screen_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        
        cv2.rectangle(frame, (100, 50), (1180, 150), (0, 100, 200), -1)
        frame = self.put_korean_text(frame, "손가락 인식 프로그램", 
            (360, 55), self.font_large, (255, 255, 255))
        
        y_start = 160
        cv2.rectangle(frame, (100, y_start), (1180, y_start + 420), (40, 40, 40), -1)
        cv2.rectangle(frame, (100, y_start), (1180, y_start + 420), (100, 200, 100), 5)
        
        y = y_start + 20
        frame = self.put_korean_text(frame, "사용 방법:", (250, y), self.font_medium, (0, 300, 255))
        
        y += 60
        frame = self.put_korean_text(frame, '1. 초록 프레임에 손 위치', (300, y), self.font_small, (255, 255, 255))
        y += 55
        frame = self.put_korean_text(frame, '2. 스페이스바로 인식 시작', (300, y), self.font_small, (255, 255, 255))
        y += 55
        frame = self.put_korean_text(frame, '3. Q 또는 ESC로 종료', (300, y), self.font_small, (255, 255, 255))
        y += 70
        frame = self.put_korean_text(frame, '결과 3초간 표시', (300, y), self.font_small, (100, 255, 100))

        if self.intro_start_time and time.time() - self.intro_start_time >= self.intro_duration:
            if int(time.time() * 2) % 2 == 0:
                frame = self.put_korean_text(frame, "스페이스바를 눌러 시작", 
                    (410, 590), self.font_medium, (150, 255, 150))
        
        frame = self.put_korean_text(frame, "'Q' 또는 ESC로 종료", 
            (510, 670), self.font_tiny, (150, 150, 150))
        
        return frame
    
    def run(self):
        """메인 실행 루프"""
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        
        if not cap.isOpened():
            return
        
        prev_time = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (self.screen_width, self.screen_height))
            
            # 인트로 화면
            if self.show_intro:
                if self.intro_start_time is None:
                    self.intro_start_time = time.time()
                
                frame = self.draw_welcome_screen(frame)
                cv2.imshow('손가락 숫자 세기', frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break
                elif key == ord(' ') and time.time() - self.intro_start_time >= self.intro_duration:
                    self.show_intro = False
                continue
            
            # 메인 화면
            cv2.rectangle(frame, (self.roi_left, self.roi_top),
                         (self.roi_right, self.roi_bottom), (0, 255, 0), 6)
            
            frame = self.put_korean_text(frame, "여기에 손을 놓으세요",
                (self.roi_left + 140, self.roi_top - 50), self.font_small, (0, 255, 0))
            
            roi = frame[self.roi_top:self.roi_bottom, self.roi_left:self.roi_right]
            mask = self.get_hand_mask(roi)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hand_contour = self.filter_valid_hand(contours)
            
            if hand_contour is not None:
                cv2.drawContours(roi, [hand_contour], -1, (0, 255, 0), 3)
                
                hull = cv2.convexHull(hand_contour)
                cv2.drawContours(roi, [hull], -1, (0, 0, 255), 3)
                
                center = self.find_hand_center(hand_contour)
                if center:
                    cv2.circle(roi, center, 12, (255, 0, 255), -1)
                
                fingertips = self.get_finger_position(hand_contour, center)
                fingers = len(fingertips)
                
                for tip in self.fingertips:
                    cv2.circle(roi, tip, 15, (0, 255, 255), -1)
                    cv2.circle(roi, tip, 18, (255, 255, 255), 3)
                
                frame = self.put_korean_text(frame, f"손가락: {fingers}개",
                    (20, self.roi_bottom), self.font_medium, (0, 255, 255))
                
                area = cv2.contourArea(hand_contour)
                frame = self.put_korean_text(frame, f"면적: {int(area)}",
                    (20, self.roi_bottom + 65), self.font_small, (200, 200, 200))
                
                frame = self.put_korean_text(frame, f"Defects: {self.defect_count}",
                    (20, self.roi_bottom + 105), self.font_tiny, (150, 255, 150))
            else:
                frame = self.put_korean_text(frame, "손 감지 안됨",
                    (self.roi_left + 180, self.roi_top + 230), self.font_small, (0, 0, 255))
            
            # 결과 표시
            current_time = time.time()
            if current_time < self.show_result_until:
                cv2.rectangle(frame, (300, 30), (980, 200), (0, 0, 0), -1)
                cv2.rectangle(frame, (300, 30), (980, 200), self.result_color, 6)
                cv2.putText(frame, self.result_gesture, (500, 135),
                           cv2.FONT_HERSHEY_SIMPLEX, 2.5, self.result_color, 6)
            
            # 마스크 
            mask_small = cv2.resize(mask, (220, 220))
            mask_color = cv2.cvtColor(mask_small, cv2.COLOR_GRAY2BGR)
            frame[20:240, self.screen_width-240:self.screen_width-20] = mask_color
            frame = self.put_korean_text(frame, "마스크",
                (self.screen_width-220, 250), self.font_tiny, (255, 255, 255))
            
            # FPS 표시
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
            prev_time = curr_time
            
            frame = self.put_korean_text(frame, '종료: Q/ESC',
                (20, 20), self.font_tiny, (255, 255, 255))
            
            cv2.putText(frame, f"FPS: {int(fps)}",
                       (1100, self.screen_height - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)
            
            if int(curr_time * 2) % 2 == 0:
                frame = self.put_korean_text(frame, "스페이스바로 인식 시작",
                    (self.screen_width//2 - 180, self.screen_height - 55), 
                    self.font_small, (0, 255, 255))
            
            cv2.imshow('손가락 숫자 세기', frame)
            
            # 키 입력 처리
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:
                break
            elif key == ord(' '):
                result = self.capture_gesture_with_sampling(cap)
                
                if result:
                    gesture, color, fingers = result
                    self.result_gesture = gesture
                    self.result_color = color
                    self.show_result_until = time.time() + self.result_duration
        
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    recognizer = FingerCountingRecognizer()
    recognizer.run()
