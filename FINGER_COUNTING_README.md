# Finger Counting Recognition System

손가락 개수를 인식하는 컴퓨터 비전 프로그램입니다. 피부색 검출과 Convexity Defects 알고리즘을 사용하여 0~5까지의 손가락 개수를 실시간으로 인식합니다.

## 주요 기능

- **실시간 손가락 개수 인식** (0~5)
- **2초 샘플링 시스템**: 안정적인 인식을 위한 다중 샘플링
- **시각적 결과 표시**: 샘플링 통계 및 바 그래프
- **피부색 기반 검출**: YCrCb + HSV 색공간 사용
- **고급 검출 알고리즘**: Convexity Defects + 각도 필터링

## 필수 요구사항

### Python 버전
- Python 3.7 이상

### 필수 라이브러리

```
opencv-python>=4.5.0
numpy>=1.19.0
Pillow>=8.0.0
```

## 설치 방법

### 1. Python 설치 확인

```powershell
python --version
```

### 2. 프로젝트 다운로드

```powershell
# 프로젝트 폴더로 이동
cd your-project-folder
```

### 3. 필수 라이브러리 설치

**방법 1: requirements.txt 사용 (권장)**

```powershell
pip install -r requirements.txt
```

**방법 2: 개별 설치**

```powershell
pip install opencv-python numpy Pillow
```

### 4. 한글 폰트 설정 (Windows)

Windows에서는 "맑은 고딕(malgun.ttf)" 폰트가 자동으로 사용됩니다.  
Linux 사용자는 Nanum 폰트가 필요합니다:

```bash
# Ubuntu/Debian
sudo apt-get install fonts-nanum

# Fedora
sudo dnf install google-nanum-fonts
```

## 사용 방법

### 1. 프로그램 실행

```powershell
python finger_counting.py
```

### 2. 시작 화면

프로그램 실행 후 3초 뒤 **스페이스바**를 눌러 시작합니다.

### 3. 손가락 인식

1. **초록색 프레임**에 손을 위치시킵니다
2. 손가락을 펼칩니다 (0~5개)
3. **스페이스바**를 누릅니다
4. 2초간 샘플링이 진행됩니다
5. 결과가 3초간 표시됩니다

### 4. 종료

**Q** 또는 **ESC** 키를 눌러 종료합니다.

## 최적 사용 환경

### 권장 환경
- **배경**: 단순한 단색 배경 (흰색, 검정색 등)
- **조명**: 밝고 일정한 조명
- **손 위치**: 초록색 프레임 안에 손만 위치
- **카메라**: 720p 이상

### 주의사항
- 복잡한 배경은 인식률이 낮을 수 있습니다
- 피부색과 비슷한 색의 물체는 피하세요
- 손가락을 명확하게 펼쳐주세요

## 기술 스택

### 알고리즘
- **피부색 검출**: YCrCb + HSV 색공간
- **윤곽선 검출**: OpenCV Contours
- **손가락 끝 검출**: 
  - Convex Hull
  - Convexity Defects
  - 각도 기반 필터링 (< 90도)
  - 중심점 기준 필터링

### 라이브러리
- **OpenCV**: 영상 처리 및 컴퓨터 비전
- **NumPy**: 수치 계산
- **Pillow**: 한글 텍스트 렌더링

## 파일 구조

```
finger-counting-recognition/
│
├── finger_counting_system.py   # 메인 프로그램
├── requirements.txt             # 필수 라이브러리 목록
└── README.md                    # 프로젝트 설명서
```

## 문제 해결

### 카메라가 열리지 않을 때

```powershell
# 웹캠 권한 확인
# Windows: 설정 > 개인 정보 > 카메라
```

### 한글이 깨질 때

```powershell
# 폰트 경로 확인
# Windows: C:\Windows\Fonts\malgun.ttf
# Linux: /usr/share/fonts/truetype/nanum/
```

### 인식률이 낮을 때

1. **조명 개선**: 밝은 곳으로 이동
2. **배경 단순화**: 단색 배경 사용
3. **손 위치 조정**: 프레임 중앙에 손 배치
4. **손가락 명확히**: 손가락을 확실히 펼치기

### 라이브러리 설치 오류

```powershell
# pip 업그레이드
python -m pip install --upgrade pip

# 관리자 권한으로 실행
# PowerShell을 관리자 권한으로 실행 후 설치
```

## 💡 팁

### 인식률 향상

1. **배경**: 손과 대비되는 색상 사용
2. **조명**: 위에서 비추는 조명 사용
3. **자세**: 손바닥을 카메라를 향하게
4. **거리**: 카메라에서 적당한 거리 유지

### 제스처 인식

- **0 (주먹)**: 손을 꽉 쥐기
- **1 (엄지)**: 엄지만 펴기
- **2 (브이)**: 검지와 중지 펴기
- **3 (세 손가락)**: 검지, 중지, 약지 펴기
- **4 (네 손가락)**: 엄지만 접기
- **5 (펼친 손)**: 모든 손가락 펴기


