import sys
import os
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QFileDialog, 
                             QProgressBar, QFrame, QStackedWidget)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer, QPropertyAnimation, QEasingCurve
from PyQt6.QtGui import QFont, QPixmap, QMovie, QPalette, QColor, QLinearGradient
import cv2
import numpy as np
import torch

# Import your existing modules
from court_detection_net import CourtDetectorNet
from court_reference import CourtReference
from bounce_detector import BounceDetector
from person_detector import PersonDetector
from ball_detector import BallDetector
from utils import scene_detect

PATH_BALL_TRACK_MODEL = r'ball_track.pt'
PATH_COURT_MODEL = r'court_detect.pt'
PATH_BOUNCE_MODEL = r'bounce_detect.cbm'


class VideoProcessor(QThread):
    progress = pyqtSignal(int, str)
    finished = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, input_path, output_path):
        super().__init__()
        self.input_path = input_path
        self.output_path = output_path
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def read_video(self, path_video):
        cap = cv2.VideoCapture(path_video)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        frames = []
        while cap.isOpened():
            ret, frame = cap.read()
            if ret:
                frames.append(frame)
            else:
                break    
        cap.release()
        return frames, fps

    def get_court_img(self):
        court_reference = CourtReference()
        court = court_reference.build_court_reference()
        court = cv2.dilate(court, np.ones((10, 10), dtype=np.uint8))
        court_img = (np.stack((court, court, court), axis=2)*255).astype(np.uint8)
        return court_img

    def process_frames(self, frames, scenes, bounces, ball_track, homography_matrices, 
                       kps_court, persons_top, persons_bottom):
        imgs_res = []
        width_minimap = 166
        height_minimap = 350
        is_track = [x is not None for x in homography_matrices] 
        
        for num_scene in range(len(scenes)):
            sum_track = sum(is_track[scenes[num_scene][0]:scenes[num_scene][1]])
            len_track = scenes[num_scene][1] - scenes[num_scene][0]

            eps = 1e-15
            scene_rate = sum_track/(len_track+eps)
            
            if (scene_rate > 0.5):
                court_img = self.get_court_img()

                for i in range(scenes[num_scene][0], scenes[num_scene][1]):
                    img_res = frames[i].copy()
                    inv_mat = homography_matrices[i]

                    if ball_track[i][0]:
                        for j in range(0, 7):
                            if i-j >= 0:
                                if ball_track[i-j][0]:
                                    draw_x = int(ball_track[i-j][0])
                                    draw_y = int(ball_track[i-j][1])
                                    img_res = cv2.circle(img_res, (draw_x, draw_y),
                                                        radius=3, color=(0, 255, 0), thickness=2)

                    if kps_court[i] is not None:
                        for j in range(len(kps_court[i])):
                            img_res = cv2.circle(img_res, (int(kps_court[i][j][0, 0]), 
                                                          int(kps_court[i][j][0, 1])),
                                                radius=0, color=(0, 0, 255), thickness=10)

                    height, width, _ = img_res.shape

                    if i in bounces and inv_mat is not None:
                        ball_point = ball_track[i]
                        ball_point = np.array(ball_point, dtype=np.float32).reshape(1, 1, 2)
                        ball_point = cv2.perspectiveTransform(ball_point, inv_mat)
                        court_img = cv2.circle(court_img, (int(ball_point[0, 0, 0]), 
                                                          int(ball_point[0, 0, 1])),
                                              radius=0, color=(0, 255, 255), thickness=50)

                    minimap = court_img.copy()

                    persons = persons_top[i] + persons_bottom[i]                    
                    for j, person in enumerate(persons):
                        if len(person[0]) > 0:
                            person_bbox = list(person[0])
                            img_res = cv2.rectangle(img_res, (int(person_bbox[0]), int(person_bbox[1])),
                                                   (int(person_bbox[2]), int(person_bbox[3])), 
                                                   [255, 0, 0], 2)

                            person_point = list(person[1])
                            person_point = np.array(person_point, dtype=np.float32).reshape(1, 1, 2)
                            person_point = cv2.perspectiveTransform(person_point, inv_mat)
                            minimap = cv2.circle(minimap, (int(person_point[0, 0, 0]), 
                                                          int(person_point[0, 0, 1])),
                                                radius=0, color=(255, 0, 0), thickness=80)

                    minimap = cv2.resize(minimap, (width_minimap, height_minimap))
                    img_res[30:(30 + height_minimap), 
                           (width - 30 - width_minimap):(width - 30), :] = minimap
                    imgs_res.append(img_res)
            else:    
                imgs_res = imgs_res + frames[scenes[num_scene][0]:scenes[num_scene][1]] 
        return imgs_res

    def write_video(self, imgs_res, fps, path_output_video):
        height, width = imgs_res[0].shape[:2]
        out = cv2.VideoWriter(path_output_video, cv2.VideoWriter_fourcc(*'mp4v'), 
                             fps, (width, height))
        for num in range(len(imgs_res)):
            frame = imgs_res[num]
            out.write(frame)
        out.release()

    def run(self):
        try:
            self.progress.emit(5, "Reading video...")
            frames, fps = self.read_video(self.input_path)
            
            self.progress.emit(15, "Detecting scenes...")
            scenes = scene_detect(self.input_path)
            
            self.progress.emit(25, "Detecting ball...")
            ball_detector = BallDetector(PATH_BALL_TRACK_MODEL, self.device)
            ball_track = ball_detector.infer_model(frames)
            
            self.progress.emit(45, "Detecting court...")
            court_detector = CourtDetectorNet(PATH_COURT_MODEL, self.device)
            homography_matrices, kps_court = court_detector.infer_model(frames)
            
            self.progress.emit(65, "Detecting players...")
            person_detector = PersonDetector(self.device)
            persons_top, persons_bottom = person_detector.track_players(
                frames, homography_matrices, filter_players=False)
            
            self.progress.emit(80, "Detecting bounces...")
            bounce_detector = BounceDetector(PATH_BOUNCE_MODEL)
            x_ball = [x[0] for x in ball_track]
            y_ball = [x[1] for x in ball_track]
            bounces = bounce_detector.predict(x_ball, y_ball)
            
            self.progress.emit(90, "Processing frames...")
            imgs_res = self.process_frames(frames, scenes, bounces, ball_track, 
                                          homography_matrices, kps_court, 
                                          persons_top, persons_bottom)
            
            self.progress.emit(95, "Writing output video...")
            self.write_video(imgs_res, fps, self.output_path)
            
            self.progress.emit(100, "Complete!")
            self.finished.emit(self.output_path)
            
        except Exception as e:
            self.error.emit(str(e))


class TennisAnalyzerGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.input_video_path = None
        self.output_video_path = None
        self.processor = None
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("Tennis Video Analyzer")
        self.setGeometry(100, 100, 900, 700)
        self.setStyleSheet("""
            QMainWindow {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #0f0c29, stop:0.5 #302b63, stop:1 #24243e);
            }
        """)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(40, 40, 40, 40)
        main_layout.setSpacing(30)

        # Title
        title = QLabel("🎾 Tennis Video Analyzer")
        title.setFont(QFont("Segoe UI", 32, QFont.Weight.Bold))
        title.setStyleSheet("color: white; margin-bottom: 20px;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_layout.addWidget(title)

        # Stacked widget for different views
        self.stacked_widget = QStackedWidget()
        main_layout.addWidget(self.stacked_widget)

        # Page 1: Upload view
        self.upload_page = self.create_upload_page()
        self.stacked_widget.addWidget(self.upload_page)

        # Page 2: Processing view
        self.processing_page = self.create_processing_page()
        self.stacked_widget.addWidget(self.processing_page)

        # Page 3: Results view
        self.results_page = self.create_results_page()
        self.stacked_widget.addWidget(self.results_page)

    def create_upload_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # Upload card
        card = QFrame()
        card.setStyleSheet("""
            QFrame {
                background: rgba(255, 255, 255, 0.1);
                border-radius: 20px;
                padding: 60px;
            }
        """)
        card_layout = QVBoxLayout(card)
        card_layout.setSpacing(30)

        # Icon/Image placeholder
        icon_label = QLabel("📹")
        icon_label.setFont(QFont("Segoe UI", 80))
        icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_label.setStyleSheet("color: rgba(255, 255, 255, 0.8);")
        card_layout.addWidget(icon_label)

        # Instructions
        instructions = QLabel("Upload your tennis match video")
        instructions.setFont(QFont("Segoe UI", 18))
        instructions.setStyleSheet("color: rgba(255, 255, 255, 0.9);")
        instructions.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card_layout.addWidget(instructions)

        # File name label
        self.file_label = QLabel("No file selected")
        self.file_label.setFont(QFont("Segoe UI", 12))
        self.file_label.setStyleSheet("color: rgba(255, 255, 255, 0.6);")
        self.file_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.file_label.setWordWrap(True)
        card_layout.addWidget(self.file_label)

        # Upload button
        self.upload_btn = QPushButton("Choose Video File")
        self.upload_btn.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        self.upload_btn.setMinimumHeight(60)
        self.upload_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.upload_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #667eea, stop:1 #764ba2);
                color: white;
                border: none;
                border-radius: 30px;
                padding: 15px 40px;
                font-weight: bold;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #764ba2, stop:1 #667eea);
            }
            QPushButton:pressed {
                background: #5a4d8a;
            }
        """)
        self.upload_btn.clicked.connect(self.select_video)
        card_layout.addWidget(self.upload_btn)

        # Analyze button
        self.analyze_btn = QPushButton("Analyze Video")
        self.analyze_btn.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        self.analyze_btn.setMinimumHeight(60)
        self.analyze_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.analyze_btn.setEnabled(False)
        self.analyze_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #f093fb, stop:1 #f5576c);
                color: white;
                border: none;
                border-radius: 30px;
                padding: 15px 40px;
                font-weight: bold;
            }
            QPushButton:hover:enabled {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #f5576c, stop:1 #f093fb);
            }
            QPushButton:pressed:enabled {
                background: #d64560;
            }
            QPushButton:disabled {
                background: rgba(255, 255, 255, 0.1);
                color: rgba(255, 255, 255, 0.3);
            }
        """)
        self.analyze_btn.clicked.connect(self.start_analysis)
        card_layout.addWidget(self.analyze_btn)

        layout.addWidget(card)
        return page

    def create_processing_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # Processing card
        card = QFrame()
        card.setStyleSheet("""
            QFrame {
                background: rgba(255, 255, 255, 0.1);
                border-radius: 20px;
                padding: 60px;
            }
        """)
        card_layout = QVBoxLayout(card)
        card_layout.setSpacing(30)

        # Processing icon
        processing_icon = QLabel("⚙️")
        processing_icon.setFont(QFont("Segoe UI", 80))
        processing_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        processing_icon.setStyleSheet("color: rgba(255, 255, 255, 0.8);")
        card_layout.addWidget(processing_icon)

        # Status label
        self.status_label = QLabel("Initializing...")
        self.status_label.setFont(QFont("Segoe UI", 18))
        self.status_label.setStyleSheet("color: rgba(255, 255, 255, 0.9);")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card_layout.addWidget(self.status_label)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimumHeight(20)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: none;
                border-radius: 10px;
                background: rgba(255, 255, 255, 0.1);
                text-align: center;
                color: white;
                font-weight: bold;
            }
            QProgressBar::chunk {
                border-radius: 10px;
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #667eea, stop:1 #764ba2);
            }
        """)
        card_layout.addWidget(self.progress_bar)

        layout.addWidget(card)
        return page

    def create_results_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # Results card
        card = QFrame()
        card.setStyleSheet("""
            QFrame {
                background: rgba(255, 255, 255, 0.1);
                border-radius: 20px;
                padding: 60px;
            }
        """)
        card_layout = QVBoxLayout(card)
        card_layout.setSpacing(30)

        # Success icon
        success_icon = QLabel("✅")
        success_icon.setFont(QFont("Segoe UI", 80))
        success_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        success_icon.setStyleSheet("color: rgba(255, 255, 255, 0.8);")
        card_layout.addWidget(success_icon)

        # Success message
        success_msg = QLabel("Analysis Complete!")
        success_msg.setFont(QFont("Segoe UI", 24, QFont.Weight.Bold))
        success_msg.setStyleSheet("color: rgba(255, 255, 255, 0.9);")
        success_msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card_layout.addWidget(success_msg)

        # Output path label
        self.output_label = QLabel("")
        self.output_label.setFont(QFont("Segoe UI", 12))
        self.output_label.setStyleSheet("color: rgba(255, 255, 255, 0.7);")
        self.output_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.output_label.setWordWrap(True)
        card_layout.addWidget(self.output_label)

        # Button container
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(20)

        # Open video button
        self.open_btn = QPushButton("Open Video")
        self.open_btn.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        self.open_btn.setMinimumHeight(60)
        self.open_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #667eea, stop:1 #764ba2);
                color: white;
                border: none;
                border-radius: 30px;
                padding: 15px 40px;
                font-weight: bold;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #764ba2, stop:1 #667eea);
            }
        """)
        self.open_btn.clicked.connect(self.open_output_video)
        btn_layout.addWidget(self.open_btn)

        # New analysis button
        self.new_analysis_btn = QPushButton("New Analysis")
        self.new_analysis_btn.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        self.new_analysis_btn.setMinimumHeight(60)
        self.new_analysis_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.new_analysis_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #f093fb, stop:1 #f5576c);
                color: white;
                border: none;
                border-radius: 30px;
                padding: 15px 40px;
                font-weight: bold;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #f5576c, stop:1 #f093fb);
            }
        """)
        self.new_analysis_btn.clicked.connect(self.reset_app)
        btn_layout.addWidget(self.new_analysis_btn)

        card_layout.addLayout(btn_layout)
        layout.addWidget(card)
        return page

    def select_video(self):
        file_dialog = QFileDialog()
        video_path, _ = file_dialog.getOpenFileName(
            self, "Select Video File", "", 
            "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)"
        )
        
        if video_path:
            self.input_video_path = video_path
            self.file_label.setText(f"Selected: {os.path.basename(video_path)}")
            self.analyze_btn.setEnabled(True)

    def start_analysis(self):
        if not self.input_video_path:
            return

        # Generate output path
        base_name = os.path.splitext(os.path.basename(self.input_video_path))[0]
        output_dir = os.path.dirname(self.input_video_path)
        self.output_video_path = os.path.join(output_dir, f"{base_name}_analyzed.mp4")

        # Switch to processing page
        self.stacked_widget.setCurrentWidget(self.processing_page)

        # Start processing
        self.processor = VideoProcessor(self.input_video_path, self.output_video_path)
        self.processor.progress.connect(self.update_progress)
        self.processor.finished.connect(self.analysis_complete)
        self.processor.error.connect(self.analysis_error)
        self.processor.start()

    def update_progress(self, value, status):
        self.progress_bar.setValue(value)
        self.status_label.setText(status)

    def analysis_complete(self, output_path):
        self.output_label.setText(f"Saved to: {output_path}")
        self.stacked_widget.setCurrentWidget(self.results_page)

    def analysis_error(self, error_msg):
        self.status_label.setText(f"Error: {error_msg}")
        self.status_label.setStyleSheet("color: #ff6b6b;")

    def open_output_video(self):
        if self.output_video_path and os.path.exists(self.output_video_path):
            os.startfile(self.output_video_path) if sys.platform == "win32" else os.system(f'open "{self.output_video_path}"')

    def reset_app(self):
        self.input_video_path = None
        self.output_video_path = None
        self.file_label.setText("No file selected")
        self.analyze_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.status_label.setText("Initializing...")
        self.status_label.setStyleSheet("color: rgba(255, 255, 255, 0.9);")
        self.stacked_widget.setCurrentWidget(self.upload_page)


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = TennisAnalyzerGUI()
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()