import contextlib
import os
import sys
import tempfile
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from ultralytics import YOLO


MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          'face_landmarker.task')
MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/face_landmarker/'
             'face_landmarker/float16/1/face_landmarker.task')

HAND_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               'hand_landmarker.task')
HAND_MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/hand_landmarker/'
                  'hand_landmarker/float16/1/hand_landmarker.task')

# 目标检测权重。yolo11s 的容量约为 yolov8n 的 3 倍，配合 imgsz=480 时
# 单次推理约 31ms（yolov8n@640 约 21ms），帧率基本不受影响。
# 用绝对路径，避免工作目录不同时 ultralytics 去 GitHub 重新下载。
YOLO_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               'yolo11s.pt')
YOLO_IMG_SIZE = 480


@contextlib.contextmanager
def silence_native_stderr():
    """临时把 C 层 stderr（fd 2）接走，屏蔽 MediaPipe 原生日志。


    """
    saved_fd = os.dup(2)
    tmp = tempfile.TemporaryFile()
    try:
        os.dup2(tmp.fileno(), 2)
        yield
    except Exception:
        sys.stderr.flush()
        os.dup2(saved_fd, 2)
        tmp.seek(0)
        sys.stderr.write(tmp.read().decode('utf-8', 'replace'))
        sys.stderr.flush()
        raise
    else:
        sys.stderr.flush()
        os.dup2(saved_fd, 2)
    finally:
        os.close(saved_fd)
        tmp.close()


class BaseVideoLandmarker:
    """VIDEO 模式关键点检测器的公共部分。

    只收敛三件真正重复的事：模型文件校验、严格递增的时间戳护栏、
    BGR 帧转 mp.Image。各子类的 options 构造仍各自实现——人脸和手部的
    参数名不同（num_faces / num_hands、min_face_detection_confidence /
    min_hand_detection_confidence），抽成 **kwargs 泛化反而容易把已经在
    工作的人脸路径悄悄改坏。

    last_timestamp_ms 每实例独立。两者共用一个计数器虽然仍然合法
    （时间戳还是一个比一个大），但会让手部跟踪器在没跑手部检测的帧上
    被跳过，症状是"检测精度变差"而不是时间戳报错，很难排查。
    """

    def __init__(self, model_path, model_url):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"找不到模型文件: {model_path}\n"
                f"请下载后放到脚本同目录:\n  {model_url}"
            )
        self.last_timestamp_ms = -1

    def _bump_timestamp(self, timestamp_ms):
        """VIDEO 模式要求时间戳严格递增，重复或回退会直接报错"""
        if timestamp_ms <= self.last_timestamp_ms:
            timestamp_ms = self.last_timestamp_ms + 1
        self.last_timestamp_ms = timestamp_ms
        return timestamp_ms

    @staticmethod
    def _to_mp_image(frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


class FaceLandmarkDetector(BaseVideoLandmarker):
    """人脸关键点检测。

    detect() 返回归一化关键点列表，布局与旧版 refine_landmarks=True 一致：
    前 468 个是面部网格，468-477 是左右虹膜。下游的 compute_ear /
    compute_mar / GazeEstimator / get_face_bbox 只依赖 .x / .y，
    因此不需要改动。
    """

    def __init__(self, model_path=MODEL_PATH, min_detection_confidence=0.5,
                 min_tracking_confidence=0.5):
        super().__init__(model_path, MODEL_URL)

        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,  # 摄像头逐帧流
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        with silence_native_stderr():
            self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame, timestamp_ms):
        """frame: BGR ndarray；timestamp_ms: 毫秒，必须严格递增"""
        result = self.landmarker.detect_for_video(
            self._to_mp_image(frame), self._bump_timestamp(timestamp_ms))
        if result.face_landmarks:
            return result.face_landmarks[0]
        return None

    def close(self):
        self.landmarker.close()


class HandLandmarkDetector(BaseVideoLandmarker):
    """手部关键点检测（MediaPipe HandLandmarker，Tasks API）。

    detect() 返回手的列表，每只手是 21 个归一化关键点（索引见 HAND_* 常量）；
    没检测到返回空列表。与 FaceLandmarkDetector 一样是 VIDEO 模式，时间戳
    必须严格递增。

    刻意不读 result.handedness：画面在 main() 里已经水平镜像过，MediaPipe
    输出的左右手标签是相对被摄者的，镜像后与画面左右相反，按标签分支会得到
    反直觉的结果。现有规则都不需要区分左右手。

    num_hands 默认 1：实测单手模式约 13ms/帧，而 num_hands=2 只要画面里
    出现手就会涨到约 27ms/帧（翻倍），是明显的性能瓶颈。代价是只返回
    置信度最高的那只手，极端情况下可能漏掉拿物品的那只——桌面场景通常
    只有一只手上抬，影响很小。若确实需要双手，把它改回 2 即可。
    """

    def __init__(self, model_path=HAND_MODEL_PATH, num_hands=2,
                 min_detection_confidence=0.5, min_tracking_confidence=0.5):
        super().__init__(model_path, HAND_MODEL_URL)

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        with silence_native_stderr():
            self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.num_hands = num_hands

    def detect(self, frame, timestamp_ms):
        """frame: BGR ndarray；timestamp_ms: 毫秒，必须严格递增。

        返回 list[list[NormalizedLandmark]]，可能是空列表。
        """
        result = self.landmarker.detect_for_video(
            self._to_mp_image(frame), self._bump_timestamp(timestamp_ms))
        return result.hand_landmarks or []

    def close(self):
        self.landmarker.close()


def compute_ear(landmarks, eye_indices, img_w, img_h):
    pts = np.array([
        [landmarks[i].x * img_w, landmarks[i].y * img_h]
        for i in eye_indices
    ])
    # 垂直距离
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    # 水平距离
    h = np.linalg.norm(pts[0] - pts[3])
    ear = (v1 + v2) / (2.0 * h)
    return ear

LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


class BlinkDetector:
    def __init__(self, ear_threshold=0.21, consecutive_frames=3):
        self.ear_threshold = ear_threshold
        self.consecutive_frames = consecutive_frames
        self.frame_counter = 0
        self.blink_count = 0
        self.total_closed_frames = 0
        self.closed_start_time = None
        self.occluded_since = None
        self.last_is_closed = False
        self.last_closure = 0.0

    def update(self, ear_left, ear_right, timestamp, occluded=False):
        ear_avg = (ear_left + ear_right) / 2.0

        if occluded:
            # 手或杯子挡住眼睛时 EAR 会掉进闭合区，白记一次眨眼并虚增
            # blink_rate，进而污染疲劳评分。遮挡期间冻结状态机。
            if self.occluded_since is None:
                self.occluded_since = timestamp
            return {
                'blink_count': self.blink_count,
                'is_eye_closed': self.last_is_closed,
                'closure_duration': self.last_closure,
                'ear_avg': ear_avg,
            }

        if self.occluded_since is not None:
            # 遮挡结束后把计时起点顺延，免得遮挡时长被算进闭眼时长
            shift = timestamp - self.occluded_since
            self.occluded_since = None
            if self.closed_start_time is not None:
                self.closed_start_time += shift

        if ear_avg < self.ear_threshold:
            self.frame_counter += 1
            if self.closed_start_time is None:
                self.closed_start_time = timestamp
        else:
            if self.frame_counter >= self.consecutive_frames:
                self.blink_count += 1
            self.frame_counter = 0
            self.closed_start_time = None

        # 闭眼持续时间（秒）
        if self.closed_start_time:
            closure_duration = timestamp - self.closed_start_time
        else:
            closure_duration = 0

        self.last_is_closed = ear_avg < self.ear_threshold
        self.last_closure = closure_duration
        return {
            'blink_count': self.blink_count,
            'is_eye_closed': self.last_is_closed,
            'closure_duration': closure_duration,
            'ear_avg': ear_avg
        }


MOUTH_OUTER = [61, 291, 39, 181]  # 左右上下

# 面部锚点：把手部动作和脸的位置关联起来用。
# 13/14 是内唇上/下缘中点（compute_mar 已在用）；127/356 位于脸部轮廓上、
# 位置偏高（耳前），适合做"手机贴耳"的参考点。两者都不区分左右——画面在
# main() 里已水平镜像，强行分左右会与实际相反。
MOUTH_UPPER_IDX = 13
MOUTH_LOWER_IDX = 14
EAR_ANCHOR_INDICES = (127, 356)

# MediaPipe 手部 21 点里本文件用到的索引
HAND_WRIST = 0


def compute_mar(landmarks, img_w, img_h):
    # 嘴巴上边缘中点、下边缘中点
    upper = np.array([
        landmarks[13].x * img_w, landmarks[13].y * img_h
    ])
    lower = np.array([
        landmarks[14].x * img_w, landmarks[14].y * img_h
    ])
    left = np.array([
        landmarks[61].x * img_w, landmarks[61].y * img_h
    ])
    right = np.array([
        landmarks[291].x * img_w, landmarks[291].y * img_h
    ])

    vertical = np.linalg.norm(upper - lower)
    horizontal = np.linalg.norm(left - right)
    mar = vertical / horizontal
    return mar


class YawnDetector:
    """哈欠检测。

    """

    def __init__(self, mar_threshold=0.45, min_duration=1.5,
                 release_seconds=0.3):
        self.mar_threshold = mar_threshold
        self.min_duration = min_duration
        self.release_seconds = release_seconds
        self.yawn_start = None
        self.below_since = None
        self.counted = False
        self.yawn_count = 0
        self.occluded_since = None
        self.last_result = {'yawn_count': 0, 'is_yawning': False,
                            'yawn_duration': 0.0}

    def update(self, mar, timestamp, occluded=False):
        if occluded:
            # 杯子边缘盖住嘴唇会让 13/14 抖动、把 MAR 顶过阈值，凭空启动一个
            # 哈欠、1.5 秒后计入。遮挡期间冻结状态机并原样返回上次结果。
            # 注意 yawn_duration 必须保留而不是清零——计时一旦重启，
            # 遮挡结束时会重复计一次。
            if self.occluded_since is None:
                self.occluded_since = timestamp
            return dict(self.last_result)

        if self.occluded_since is not None:
            # 遮挡结束后把两个计时起点顺延，免得遮挡时长被算进张嘴时长
            shift = timestamp - self.occluded_since
            self.occluded_since = None
            if self.yawn_start is not None:
                self.yawn_start += shift
            if self.below_since is not None:
                self.below_since += shift

        if mar > self.mar_threshold:
            self.below_since = None
            if self.yawn_start is None:
                self.yawn_start = timestamp
        elif self.yawn_start is not None:
            # 短暂抖动不算闭嘴，保持计时连续
            if self.below_since is None:
                self.below_since = timestamp
            if timestamp - self.below_since >= self.release_seconds:
                self.yawn_start = None
                self.below_since = None
                self.counted = False

        if self.yawn_start is None:
            duration = 0.0
        else:
            duration = timestamp - self.yawn_start

        # 张嘴持续够久就立即计数，不必等嘴闭上。原来的实现在闭合时才
        # 结算，用户张着嘴看不到计数变化，会以为没检测到。
        if (not self.counted and duration >= self.min_duration):
            self.yawn_count += 1
            self.counted = True

        self.last_result = {
            'yawn_count': self.yawn_count,
            'is_yawning': duration >= self.min_duration,
            'yawn_duration': duration,
        }
        return dict(self.last_result)


class GazeEstimator:
    def __init__(self):
        # 左眼：内眼角33，外眼角133；右眼：内眼角362，外眼角263
        self.eye_corners = {
            'left': (33, 133),
            'right': (362, 263)
        }
        # 虹膜中心（MediaPipe 虹膜关键点）
        self.iris_centers = {
            'left': 468,
            'right': 473
        }

    def estimate(self, landmarks, img_w, img_h):
        results = {}
        # 虹膜是关键点里索引最大的，先确认模型确实输出了它们
        if len(landmarks) <= max(self.iris_centers.values()):
            return results
        for side in ['left', 'right']:
            inner_idx, outer_idx = self.eye_corners[side]
            iris_idx = self.iris_centers[side]

            inner = np.array([landmarks[inner_idx].x, landmarks[inner_idx].y])
            outer = np.array([landmarks[outer_idx].x, landmarks[outer_idx].y])
            iris = np.array([landmarks[iris_idx].x, landmarks[iris_idx].y])

            eye_width = np.linalg.norm(inner - outer)
            if eye_width < 1e-6:
                continue

            # 虹膜在眼眶中的相对位置 (0=内眼角, 1=外眼角)
            ratio = np.linalg.norm(iris - inner) / eye_width

            # ratio ≈ 0.5 表示看前方
            if ratio < 0.3:
                direction = 'right'  # 看右边（画面镜像）
            elif ratio > 0.7:
                direction = 'left'
            else:
                direction = 'center'
            results[side] = {'ratio': ratio, 'direction': direction}

        return results


# COCO 类别中相关的：
# 67: cell phone
# 41: cup
# 39: bottle

PHONE_CLASSES = {67}
DRINK_CLASSES = {39, 41}
GESTURE_OBJECT_CLASSES = PHONE_CLASSES | DRINK_CLASSES
CLASS_NAMES = {67: 'phone', 41: 'cup', 39: 'bottle'}

# ---- 手部动作判定参数 ------------------------------------------------
# 凡涉及距离/位移的阈值一律按 face_h / face_w 归一化，不用原始像素——
# 摄像头距离变化能让画面里脸的尺寸差出两倍。

# 握持：物体框与手部框的交集占物体框面积的比例。
# 原来 0.30 对"握在边缘"的情形太严——比如手机贴耳时手只抓住下半部，
# 手机大部分伸在手框之外，交集占比上不去。
HOLD_OVERLAP_RATIO = 0.15
# 物体中心落在手框附近（手框按自身尺寸外扩）。保持较小值——"握边缘"
# 的情形交给下面的中心距条件处理，这里放宽反而会把"手放在杯子旁边"误判。
HOLD_CENTER_MARGIN = 0.25
# 中心距兜底：用较大框的对角线归一化。握着物体边缘时，物体中心可能落在
# 手框之外，这时按中心距离判断比按重叠面积更可靠。
HOLD_MAX_CENTER_DIST = 0.70
# 去抖：最近 HOLD_DEBOUNCE_FRAMES 帧里有 HOLD_CONFIRM_FRAMES 帧成立才算握持
HOLD_DEBOUNCE_FRAMES = 5
HOLD_CONFIRM_FRAMES = 3
# 物体框整个从缓存里消失（YOLO 漏检）时，仍认为在握持的宽限期
HOLD_GRACE_S = 1.0

# 举起：三个条件必须同时满足（斜率 + 幅度 + 终点高度）
LIFT_WINDOW_S = 1.5          # 最小二乘拟合的时间窗
LIFT_MIN_SLOPE = 0.06        # 上移速度下限（脸高/秒）
LIFT_MIN_RISE = 0.18         # 窗口内最大抬升幅度（相对脸高）
LIFT_LATCH_S = 1.0           # 触发后保持显示的时长，避免一帧就闪过去

# 打电话 / 喝水
PHONE_EAR_RATIO = 0.55       # 手机中心到耳点距离 / 脸宽
PHONE_CALL_MIN_S = 0.6
DRINK_TOP_RATIO = 0.12       # 杯口到嘴的垂直距离 / 脸高
DRINK_SIDE_RATIO = 0.20      # 横向偏移 / 脸宽
DRINK_MIN_S = 0.8
ACTION_RELEASE_S = 0.3       # 通用的抖动释放时间

# 手部推理的门控与频率：
#   * 有相关物品靠近脸 → 每帧都跑（举起判定靠逐帧腕关节轨迹，隔帧会抹平斜率）
#   * 没有相关物品     → 每 HAND_IDLE_INTERVAL 帧跑一次，保证抬手时骨架可见
# 完全不跑会让用户以为手部检测坏了；每帧跑又太贵（约 13ms/帧）。
HAND_IDLE_INTERVAL = 2

# 关联手机/杯子时的置信度下限，与入库门槛保持一致。实测保温杯的检出
# 置信度常在 0.3~0.45 波动，0.35 仍会漏；放宽后靠几何条件（手确实
# 重叠/贴近目标）和去抖控制误报。
HOLD_CONF_THRESHOLD = 0.25


class DistractionDetector:
    """检测手机/杯子等物品，按固定帧间隔跑 YOLO 推理并缓存结果。

    YOLO 在 CPU 上单帧推理开销远大于人脸关键点，逐帧调用会把主循环
    拖慢到十几 FPS，导致 EAR 采样不足、眨眼检测失准。这里每 interval
    帧才推理一次，中间的帧复用缓存的检测框——物品位置本身变化很慢，
    而"是否靠近面部"的判断每帧都用当前 face_bbox 重新计算，所以面部
    移动不会受影响。

    模型用 yolo11s（容量约为 yolov8n 的 3 倍），推理分辨率 imgsz=480：
    实测单次约 31ms，比 yolov8n@640（约 21ms）只多一点，但检出能力更强。
    注意 imgsz 只作用于 YOLO，人脸/手部仍处理完整的摄像头帧。
    """

    def __init__(self, model_path=YOLO_MODEL_PATH, interval=3,
                 conf_threshold=0.4, store_conf_threshold=0.25,
                 imgsz=YOLO_IMG_SIZE):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"找不到 YOLO 权重: {model_path}\n"
                f"请把 yolo11s.pt 放到脚本同目录（可用 hf-mirror 下载）"
            )
        self.model_path = model_path
        self.interval = interval
        self.imgsz = imgsz
        self.conf_threshold = conf_threshold
        # 入库门槛比"靠近判定"低：保温杯、马克杯这类非常规形状的容器，
        # YOLO 的置信度常在 0.3~0.45 之间波动，按 0.4 入库会大量漏检。
        # 低置信框只给手部关联用，靠近判定仍按 conf_threshold=0.4 过滤。
        self.store_conf_threshold = store_conf_threshold
        self.model = None  # 延迟加载，导入模块时不必占用内存
        self.frame_counter = 0
        # [(cls_id, conf, x1, y1, x2, y2), ...]
        self.cached_objects = []

    def _load_model(self):
        if self.model is None:
            self.model = YOLO(self.model_path)

    def _detect(self, frame):
        # imgsz 只影响 YOLO 内部的推理分辨率，返回的检测框会自动换算回
        # 原图坐标；人脸/手部检测仍处理完整的摄像头帧，不受此参数影响。
        results = self.model(frame, imgsz=self.imgsz, verbose=False)
        objects = []
        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                if conf < self.store_conf_threshold:
                    continue
                cls_id = int(box.cls[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                objects.append((cls_id, conf, x1, y1, x2, y2))
        return objects

    def has_relevant_object(self, face_bbox=None):
        """缓存里是否有【值得跟手】的手机/杯瓶类目标。

        传入 face_bbox 时只统计靠近面部的目标——桌角、背景里放着的杯子
        不该让手部推理每帧都跑。face_bbox 为 None（人脸暂时丢失）时退回
        旧行为，避免杯子挡住脸的关键时刻把手部检测一起关掉。

        代价：物品从桌上被拿起、还没靠近脸的那一小段，手部不会启动，
        因此"举起"动作的起始阶段可能漏采样。物品抬到脸附近后会正常触发。
        """
        for cls_id, conf, x1, y1, x2, y2 in self.cached_objects:
            if cls_id not in GESTURE_OBJECT_CLASSES:
                continue
            if face_bbox is None or is_near_face([x1, y1, x2, y2], face_bbox):
                return True
        return False

    def update(self, frame, face_bbox):
        """face_bbox 允许为 None。

        原代码在 face_bbox 为 None 时会抛 TypeError；主循环改成无条件调用后
        必须容忍这一点——而且人脸被杯子挡住的瞬间正是最不该让检测停摆的时候。

        这里只负责"物品在哪、离脸近不近"。手部关联全部交给 GestureTracker，
        避免两处各算一遍还可能结论不一致。
        """
        # 首次（counter=0）以及之后每 interval 帧推理一次
        if self.frame_counter % self.interval == 0:
            self._load_model()
            self.cached_objects = self._detect(frame)
        self.frame_counter += 1

        distraction = {'phone': False, 'drink': False,
                       'objects': self.cached_objects}
        if face_bbox is None:
            return distraction

        for cls_id, conf, x1, y1, x2, y2 in self.cached_objects:
            # 靠近判定仍用较高门槛：低置信框只给手部关联用，避免误报
            if conf < self.conf_threshold:
                continue
            # 每帧都用当前面部区域判断是否靠近
            if not is_near_face([x1, y1, x2, y2], face_bbox):
                continue
            if cls_id in PHONE_CLASSES:      # cell phone
                distraction['phone'] = True
            elif cls_id in DRINK_CLASSES:    # bottle or cup
                distraction['drink'] = True

        return distraction


def is_near_face(obj_bbox, face_bbox):
    """判断物体与面部区域是否重叠"""
    ox1, oy1, ox2, oy2 = obj_bbox
    fx1, fy1, fx2, fy2 = face_bbox
    # 扩大面部区域 1.5 倍
    fw, fh = fx2 - fx1, fy2 - fy1
    fx1 -= fw * 0.25
    fx2 += fw * 0.25
    fy1 -= fh * 0.25
    fy2 += fh * 0.25
    # 计算重叠面积
    ix1 = max(ox1, fx1)
    iy1 = max(oy1, fy1)
    ix2 = min(ox2, fx2)
    iy2 = min(oy2, fy2)
    if ix1 >= ix2 or iy1 >= iy2:
        return False
    return True


# 手部关联不复用 is_near_face：它把【第二个参数】外扩 25%，参数顺序不同
# 语义就变了，很容易写反。下面几个函数的语义写在名字里。

def bbox_area(b):
    x1, y1, x2, y2 = b
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def bbox_intersection_area(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 >= ix2 or iy1 >= iy2:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def bbox_center_inside(inner, outer, margin_ratio=HOLD_CENTER_MARGIN):
    """inner 的中心是否落在 outer 按自身尺寸外扩 margin_ratio 后的范围内"""
    ox1, oy1, ox2, oy2 = outer
    mw = (ox2 - ox1) * margin_ratio
    mh = (oy2 - oy1) * margin_ratio
    cx = (inner[0] + inner[2]) / 2.0
    cy = (inner[1] + inner[3]) / 2.0
    return (ox1 - mw <= cx <= ox2 + mw) and (oy1 - mh <= cy <= oy2 + mh)


def _bbox_center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def _bbox_diag(b):
    return ((b[2] - b[0]) ** 2 + (b[3] - b[1]) ** 2) ** 0.5


def bbox_center_distance_ratio(a, b):
    """两个框的中心距，用较大框的对角线归一化。"""
    ax, ay = _bbox_center(a)
    bx, by = _bbox_center(b)
    dist = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
    return dist / max(_bbox_diag(a), _bbox_diag(b), 1e-6)


def object_in_hand(obj_bbox, hand_bbox):
    """物体是否被这只手拿着。三个条件取或：

      1) 交集占物体框面积的比例够高 —— 手机/杯子这类与手掌尺寸相当的目标
      2) 物体中心落在手框附近 —— 500ml 瓶子、马克杯这类比手部外接框还大的
         目标，其面积主导分母，只靠条件 1 会失效
      3) 中心距够近 —— 握着物体边缘时（如手机贴耳，手只抓住下半部），物体
         中心可能落在手框之外，前两条都不成立，这时只能靠距离兜底
    """
    if hand_bbox is None:
        return False
    if (bbox_intersection_area(obj_bbox, hand_bbox)
            / max(bbox_area(obj_bbox), 1e-6)) >= HOLD_OVERLAP_RATIO:
        return True
    if bbox_center_inside(obj_bbox, hand_bbox):
        return True
    return bbox_center_distance_ratio(obj_bbox, hand_bbox) <= HOLD_MAX_CENTER_DIST


def region_box(landmarks, indices, w, h, pad=0.2):
    """把一组关键点围成的区域框出来，再按自身尺寸外扩 pad。"""
    xs = [landmarks[i].x * w for i in indices]
    ys = [landmarks[i].y * h for i in indices]
    bw, bh = max(xs) - min(xs), max(ys) - min(ys)
    return [min(xs) - bw * pad, min(ys) - bh * pad,
            max(xs) + bw * pad, max(ys) + bh * pad]


def region_occluded(box, blockers):
    """box 是否被任意一个 blocker 框压住。"""
    return any(bbox_intersection_area(box, b) > 0 for b in blockers)


def _slope_per_second(ts, ys):
    """对 (t, y) 做最小二乘拟合，返回斜率（像素/秒）。向上移动时为负。"""
    n = len(ts)
    if n < 2:
        return 0.0
    mt = sum(ts) / n
    my = sum(ys) / n
    den = sum((t - mt) ** 2 for t in ts)
    if den < 1e-9:
        return 0.0
    return sum((t - mt) * (y - my) for t, y in zip(ts, ys)) / den


class SustainedFlag:
    """"条件持续够久才成立"的判定器，断开后还容忍一段抖动。

    打电话和喝水都是"保持某个姿势一段时间"，用同一套逻辑。写法沿用
    YawnDetector 里那套 since / lost_since 滞回，避免在阈值附近反复跳变。
    """

    def __init__(self, min_s, release_s=ACTION_RELEASE_S):
        self.min_s = min_s
        self.release_s = release_s
        self.since = None
        self.lost_since = None
        self.active = False

    def update(self, condition, timestamp):
        if condition:
            self.lost_since = None
            if self.since is None:
                self.since = timestamp
            if timestamp - self.since >= self.min_s:
                self.active = True
        elif self.since is not None:
            if self.lost_since is None:
                self.lost_since = timestamp
            if timestamp - self.lost_since >= self.release_s:
                self.since = None
                self.lost_since = None
                self.active = False
        return self.active


class GestureTracker:
    """把手部与物品的逐帧几何整理成带时间维度的动作状态。

    输出四个动作位：holding(握持) / lifting(举起) / phone_call(打电话) /
    drinking(喝水)。

    关键设计——"举起"用的是【腕关节 y 的轨迹】，不是 YOLO 的物体框。物体框
    每 interval 帧才刷新一次，快速举起时滞后能占到总位移的两三成，足以把
    斜率抹平；腕关节每帧都有。物体框只参与"是否握持"这种静态包含判定。

    尺度一律按脸高/脸宽归一化，不用原始像素：摄像头距离变化能让画面里脸的
    尺寸差出两倍。
    """

    def __init__(self):
        self.hold_hist = deque(maxlen=HOLD_DEBOUNCE_FRAMES)
        self.wrist_hist = deque()          # [(t, y)]，按 LIFT_WINDOW_S 裁剪
        self.last_held_time = None
        self.lift_until = -1e9
        self.lift_armed = True
        self.lift_count = 0
        self.phone_flag = SustainedFlag(PHONE_CALL_MIN_S)
        self.drink_flag = SustainedFlag(DRINK_MIN_S)

    @staticmethod
    def _associate(hands, objects):
        """找出手-物品配对，返回 (hand, obj) 或 (None, None)。

        关联只在这一处做，避免和别的模块各算一遍还可能结论不一致。
        """
        for obj in objects:
            cls_id, conf, x1, y1, x2, y2 = obj
            if cls_id not in GESTURE_OBJECT_CLASSES or conf < HOLD_CONF_THRESHOLD:
                continue
            box = [x1, y1, x2, y2]
            for hand in hands:
                if object_in_hand(box, hand['bbox']):
                    return hand, obj
        return None, None

    def _update_holding(self, timestamp, paired, has_relevant):
        self.hold_hist.append(paired is not None)
        if sum(self.hold_hist) >= HOLD_CONFIRM_FRAMES:
            self.last_held_time = timestamp
            return True
        # 物体框整个从缓存消失（YOLO 漏检）时给宽限期；但如果物品还在缓存里、
        # 只是没和手关联上，就说明真的放下了，立即释放。
        if (not has_relevant and self.last_held_time is not None
                and timestamp - self.last_held_time < HOLD_GRACE_S):
            return True
        return False

    def _update_lifting(self, timestamp, wrist_y, holding, mouth_y, face_h):
        if wrist_y is not None:
            self.wrist_hist.append((timestamp, wrist_y))
        while (self.wrist_hist
               and timestamp - self.wrist_hist[0][0] > LIFT_WINDOW_S):
            self.wrist_hist.popleft()

        active = timestamp < self.lift_until
        if not holding:
            # 没握着东西就绝不算"举起"——否则挠头、扶眼镜全会误报
            self.wrist_hist.clear()
            self.lift_armed = True
            return active
        if len(self.wrist_hist) < 3 or mouth_y is None or not face_h:
            return active

        ts = [t for t, _ in self.wrist_hist]
        ys = [y for _, y in self.wrist_hist]
        rise = (max(ys) - ys[-1]) / face_h              # 窗口内最大抬升（相对脸高）
        up_rate = -_slope_per_second(ts, ys) / face_h   # 上移速度（脸高/秒）

        # 手回落到位后重新武装，保证一次连续举起只计 1 次
        if rise < LIFT_MIN_RISE * 0.5:
            self.lift_armed = True

        if (self.lift_armed and rise >= LIFT_MIN_RISE
                and up_rate >= LIFT_MIN_SLOPE and wrist_y < mouth_y):
            self.lift_count += 1
            self.lift_until = timestamp + LIFT_LATCH_S
            self.lift_armed = False
            active = True
        return active

    @staticmethod
    def _near_ear(ocx, ocy, face_w, ear_points):
        """手机中心是否贴近任一只耳朵。

        刻意不区分左右耳：画面已水平镜像，按左右分支会与实际相反；取最近
        距离即可。头部转 30° 时耳点会向脸中心偏移、判定变松，真正拦住一次性
        转头的是下面的持续时间要求。
        """
        if not ear_points or not face_w:
            return False
        limit = PHONE_EAR_RATIO * face_w
        return any(((ocx - ex) ** 2 + (ocy - ey) ** 2) ** 0.5 < limit
                   for ex, ey in ear_points)

    @staticmethod
    def _near_mouth(obj, mouth_xy, face_w, face_h):
        """杯口是否凑到嘴边。

        用物体【上边缘】而不是中心：杯子到嘴边时杯口在嘴上、杯身在嘴下，
        用中心会偏向小杯子，高玻璃杯会失效。
        """
        _, _, x1, y1, x2, y2 = obj
        mx, my = mouth_xy
        if abs(y1 - my) / max(face_h, 1e-6) >= DRINK_TOP_RATIO:
            return False
        cx = (x1 + x2) / 2.0
        return abs(cx - mx) / max(face_w, 1e-6) < DRINK_SIDE_RATIO

    def update(self, timestamp, hands, objects, face, frame_h, has_relevant):
        """hands: [{'landmarks': [...21 点...], 'bbox': [x1,y1,x2,y2]}]。

        objects: DistractionDetector 的缓存框。
        face: {'mouth': (x,y), 'ears': [(x,y), ...], 'wh': (w,h)}，人脸丢失时传 None。
        frame_h: 画面高度，用于把归一化的腕关节 y 换算成像素。
        """
        hand, obj = self._associate(hands, objects)
        holding = self._update_holding(timestamp, hand, has_relevant)

        # 举起信号优先取握着东西的那只手；YOLO 把物体框漏检时会关联不上手，
        # 此时退用第一只手，免得一次真实的举起被截断（holding 已由宽限期维持）
        signal_hand = hand if hand is not None else (hands[0] if hands else None)
        # 腕关节 y 归一化到【整帧】，所以要乘画面高度而不是脸高
        wrist_y = (signal_hand['landmarks'][HAND_WRIST].y * frame_h
                   if signal_hand is not None else None)

        if face is None:
            mouth_y, face_w, face_h, ears = None, 0.0, 0.0, []
        else:
            mouth_y = face['mouth'][1]
            face_w, face_h = face['wh']
            ears = face['ears']

        lifting = self._update_lifting(timestamp, wrist_y, holding,
                                       mouth_y, face_h)

        phone_cond = drink_cond = False
        if obj is not None and face_h:
            cls_id, _, x1, y1, x2, y2 = obj
            ocx, ocy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            if cls_id in PHONE_CLASSES:
                phone_cond = self._near_ear(ocx, ocy, face_w, ears)
            elif cls_id in DRINK_CLASSES and face['mouth'] is not None:
                drink_cond = self._near_mouth(obj, face['mouth'], face_w, face_h)

        return {
            'is_holding': holding,
            'is_lifting': lifting,
            'is_phone_call': self.phone_flag.update(phone_cond, timestamp),
            'is_drinking': self.drink_flag.update(drink_cond, timestamp),
            'lift_count': self.lift_count,
            'hand_object': CLASS_NAMES.get(obj[0]) if obj is not None else None,
            'held_obj_box': list(obj[2:]) if obj is not None else None,
        }



# 只画眼睛 / 虹膜 / 嘴唇，共 80 条线段。刻意排除 TESSELATION(2556 条) 和
# CONTOURS(124 条，后者本身就是脸轮廓+嘴唇+虹膜的合集，与下面几组重复)。
# 用 MediaPipe 自己的连线定义，不用硬编码索引。
FACE_DRAW_GROUPS = (
    (vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE,   (0, 255, 0),   False),
    (vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE,  (0, 255, 0),   False),
    (vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS,  (0, 255, 255), True),
    (vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS, (0, 255, 255), True),
    (vision.FaceLandmarksConnections.FACE_LANDMARKS_LIPS,       (0, 200, 255), False),
)


def draw_face_regions(frame, landmarks, w, h):
    """只画眼睛/虹膜/嘴唇，替掉原来的 478 点全脸网格。

    注意：MediaPipe 的 face_landmarker.task 始终输出 478 点，模型层面没有
    "只算部分关键点"的选项。这里省下的是【渲染开销】（478 次 cv2.circle
    → 80 次 cv2.line），不是推理开销；推理上的减负靠 main() 对手部检测的门控。
    """
    pts = [(int(p.x * w), int(p.y * h)) for p in landmarks]
    n = len(pts)
    for group, color, needs_iris in FACE_DRAW_GROUPS:
        if needs_iris and n < 478:   # 虹膜索引 468-477，模型没输出就跳过
            continue
        for c in group:
            cv2.line(frame, pts[c.start], pts[c.end], color, 1)


def draw_hand(frame, hand, w, h, held=False):
    """画手部骨架。握持时变红，方便肉眼核对关联判定对不对。"""
    pts = [(int(p.x * w), int(p.y * h)) for p in hand['landmarks']]
    color = (0, 0, 255) if held else (255, 200, 0)
    for c in vision.HandLandmarksConnections.HAND_CONNECTIONS:
        cv2.line(frame, pts[c.start], pts[c.end], color, 2)
    for p in pts:
        cv2.circle(frame, p, 2, color, -1)


def draw_objects(frame, objects, held_box=None):
    """画出缓存的物品框；与手关联上的那个用红色高亮。

    没有这个可视化，调 HOLD_OVERLAP_RATIO 之类的阈值就是瞎猜。
    """
    for cls_id, conf, x1, y1, x2, y2 in objects:
        if cls_id not in GESTURE_OBJECT_CLASSES:
            continue
        held = held_box is not None and [x1, y1, x2, y2] == held_box
        color = (0, 0, 255) if held else (180, 180, 180)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(frame, "%s %.2f" % (CLASS_NAMES.get(cls_id, '?'), conf),
                    (int(x1), max(12, int(y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def _gesture_label(metrics):
    """把四个动作位压成一个标签，优先级从高到低。"""
    if metrics['is_phone_call']:
        return "PHONE CALL"
    if metrics['is_drinking_confirmed']:
        return "DRINKING"
    if metrics['is_lifting']:
        return "LIFTING"
    if metrics['is_holding']:
        return "HOLDING %s" % (metrics['hand_object'] or "")
    return "IDLE"


def draw_dashboard(frame, metrics):
    """在画面上叠加检测参数。

    先把各行文本收集起来、再按行数算面板高度。原来的固定面板
    (10,10)-(380,260) 已经塞满——最坏情况下 Score 行正好压在底边 260，
    任何新增行都会画到面板之外。改成自动尺寸后不会再溢出。
    """
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    lines = []          # (text, color, scale)

    # 疲劳指标
    color = (0, 255, 0) if not metrics['is_eye_closed'] else (0, 0, 255)
    lines.append((f"EAR: {metrics['ear_avg']:.3f}", color, 0.6))
    lines.append((f"MAR: {metrics['mar']:.3f}", (255, 255, 0), 0.6))
    lines.append((f"Blinks/min: {metrics['blink_rate']:.0f}",
                  (255, 255, 255), 0.6))

    if metrics['is_yawning']:
        lines.append((f"Yawns: {metrics['yawn_count']}"
                      f" [OPEN {metrics['yawn_duration']:.1f}s]",
                      (0, 165, 255), 0.6))
    else:
        lines.append((f"Yawns: {metrics['yawn_count']}", (255, 255, 255), 0.6))

    gaze_color = (0, 255, 0) if metrics['gaze_direction'] == 'center' else (0, 165, 255)
    lines.append((f"Gaze: {metrics['gaze_direction']}", gaze_color, 0.6))

    # 分心行为：这里只是"像手机/杯子的东西离脸近"，并不确认拿着，所以措辞
    # 用 NEAR；PHONE CALL / DRINKING 这两个词留给经手部确认的动作。
    if metrics['is_phone']:
        lines.append(("!! PHONE NEAR !!", (0, 0, 255), 0.7))
    if metrics['is_drinking']:
        lines.append(("!! CUP NEAR !!", (0, 0, 255), 0.7))

    # 手部与动作
    if metrics['hand_object']:
        hand_text = f"Hand: {metrics['hand_object']}"
        hand_color = (0, 0, 255)
    elif metrics['hand_detected']:
        hand_text, hand_color = "Hand: detected", (255, 200, 0)
    else:
        hand_text, hand_color = "Hand: none", (140, 140, 140)
    lines.append((hand_text, hand_color, 0.6))

    gesture_active = (metrics['is_phone_call']
                      or metrics['is_drinking_confirmed']
                      or metrics['is_lifting'])
    lines.append((f"Gesture: {_gesture_label(metrics)}",
                  (0, 165, 255) if gesture_active else (255, 255, 255), 0.6))

    if metrics['lift_count']:
        lines.append((f"Lifts: {metrics['lift_count']}", (255, 255, 255), 0.6))

    # 综合疲劳评分
    score = metrics['fatigue_score']
    if score > 0.65:
        score_color, status = (0, 0, 255), "SEVERE FATIGUE"
    elif score > 0.35:
        score_color, status = (0, 165, 255), "MILD FATIGUE"
    else:
        score_color, status = (0, 255, 0), "NORMAL"
    lines.append((f"Score: {score:.2f} [{status}]", score_color, 0.6))

    # 性能读数：让"减轻负担"可测量，而不是靠感觉
    lines.append((f"{metrics['fps']:.1f} FPS  {metrics['frame_ms']:.0f} ms",
                  (200, 200, 200), 0.5))

    line_h, top_pad, bot_pad = 30, 30, 16
    panel_w = min(400, w - 20)
    panel_h = top_pad + line_h * len(lines) + bot_pad
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h),
                  (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    y = 10 + top_pad
    for text, color, scale in lines:
        cv2.putText(frame, text, (20, y), font, scale, color, 2)
        y += line_h

    return frame


class FatigueScorer:
    def __init__(self):
        # 各指标权重（可调）
        self.weights = {
            'eye_closure': 0.35,  # 闭眼权重最高
            'yawn': 0.25,
            'blink_rate': 0.15,
            'gaze': 0.15,
            'distraction': 0.10
        }

    def compute(self, metrics):
        score = 0.0

        # 闭眼评分（0-1）
        if metrics['closure_duration'] > 2.0:
            eye_score = 1.0
        elif metrics['closure_duration'] > 1.0:
            eye_score = 0.7
        elif metrics['closure_duration'] > 0.5:
            eye_score = 0.4
        else:
            eye_score = 0.0
        score += self.weights['eye_closure'] * eye_score

        # 打哈欠评分
        yawn_score = min(metrics['yawn_count'] / 5.0, 1.0)
        score += self.weights['yawn'] * yawn_score

        # 眨眼频率评分（正常 15-20 次/分钟）
        br = metrics['blink_rate']
        if br < 10 or br > 30:
            blink_score = 0.8
        elif br < 13 or br > 25:
            blink_score = 0.4
        else:
            blink_score = 0.0
        score += self.weights['blink_rate'] * blink_score

        # 视线评分
        gaze_score = 1.0 if metrics['gaze_direction'] != 'center' else 0.0
        score += self.weights['gaze'] * gaze_score

        # 分心行为评分
        dist_score = 0.0
        if metrics['is_phone']:
            dist_score = 1.0
        if metrics['is_drinking']:
            dist_score = max(dist_score, 0.7)
        score += self.weights['distraction'] * dist_score

        return min(score, 1.0)


WINDOW_NAME = 'Fatigue Detection Demo'


def window_closed(winname=WINDOW_NAME):
    """判断用户是否点了窗口的关闭按钮（X）。


    """
    try:
        return cv2.getWindowProperty(winname, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("无法打开摄像头")
        return

    face_landmark_detector = FaceLandmarkDetector()
    blink_detector = BlinkDetector()
    yawn_detector = YawnDetector()
    gaze_estimator = GazeEstimator()
    distraction_detector = DistractionDetector()
    gesture_tracker = GestureTracker()
    scorer = FatigueScorer()

    # 手部模型缺失不该让整个 demo 起不来：软失败，后面按 hand_detector is None 判断
    try:
        hand_detector = HandLandmarkDetector()
    except FileNotFoundError as exc:
        print(f"[warn] 未启用手部动作检测: {exc}")
        hand_detector = None

    import time
    start_time = time.time()
    blink_timestamps = []

    # 人脸被杯子挡住时会连续丢帧。这些读数保留上一次的值，避免面板闪成 0
    state = {'ear_avg': 0.0, 'mar': 0.0, 'is_eye_closed': False,
             'closure_duration': 0.0, 'gaze_direction': 'center',
             'yawn_count': 0, 'is_yawning': False, 'yawn_duration': 0.0}

    hands = []
    last_relevant_time = -1e9
    frame_index = 0
    prev_t = None          # 首帧没有"上一帧"，不能拿进入循环前的时刻当基准
    fps = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # 镜像
            h, w = frame.shape[:2]
            now = time.time()
            timestamp = now - start_time
            frame_ms = 0.0
            if prev_t is not None:
                frame_ms = (now - prev_t) * 1000.0
                if frame_ms > 0:
                    inst = 1000.0 / frame_ms
                    fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
            prev_t = now

            landmarks = face_landmark_detector.detect(frame, int(timestamp * 1000))

            lm = None
            face = None
            face_bbox = None
            mouth_box = eyes_box = None
            if landmarks:
                lm = landmarks

                # 1. EAR / MAR / 视线（只算，先不喂给检测器）
                ear_left = compute_ear(lm, LEFT_EYE, w, h)
                ear_right = compute_ear(lm, RIGHT_EYE, w, h)
                mar = compute_mar(lm, w, h)
                gaze_result = gaze_estimator.estimate(lm, w, h)
                gaze_direction = gaze_result.get('left', {}).get('direction', 'center')

                # 2. 面部参考区：嘴中心、两耳、bbox，以及嘴/眼两个遮挡判定区
                up, lo = lm[MOUTH_UPPER_IDX], lm[MOUTH_LOWER_IDX]
                face_bbox = get_face_bbox(lm, w, h)
                face = {
                    'mouth': ((up.x + lo.x) / 2 * w, (up.y + lo.y) / 2 * h),
                    'ears': [(lm[i].x * w, lm[i].y * h)
                             for i in EAR_ANCHOR_INDICES],
                    'wh': (face_bbox[2] - face_bbox[0],
                           face_bbox[3] - face_bbox[1]),
                }
                mouth_box = region_box(lm, (MOUTH_UPPER_IDX, MOUTH_LOWER_IDX,
                                            MOUTH_OUTER[0], MOUTH_OUTER[1]), w, h)
                eyes_box = region_box(lm, LEFT_EYE + RIGHT_EYE, w, h)

            # 3. 分心行为：无条件调用。人脸短暂丢失时也要继续，否则杯子挡住嘴
            #    的那一刻——最该检测的时刻——反而全部停摆
            distraction = distraction_detector.update(frame, face_bbox)
            objects = distraction['objects']

            # 4. 手部：有相关物品靠近脸时每帧跑（举起判定需要逐帧腕关节轨迹）；
            #    否则按 HAND_IDLE_INTERVAL 降频，保证抬手时骨架仍然可见。
            #    完全不跑会让用户以为手部检测坏了。
            has_object = distraction_detector.has_relevant_object(face_bbox)
            if has_object:
                last_relevant_time = timestamp
            in_grace = timestamp - last_relevant_time < HOLD_GRACE_S
            urgent = has_object or in_grace
            due = urgent or (frame_index % HAND_IDLE_INTERVAL == 0)
            if hand_detector is not None and due:
                hands = [{'landmarks': hl, 'bbox': get_face_bbox(hl, w, h)}
                         for hl in hand_detector.detect(frame,
                                                        int(timestamp * 1000))]
            # 非采样帧沿用上一次结果（最多差一帧，显示上无感）
            frame_index += 1

            # 5. 遮挡判定：手或物品压住嘴/眼时，MAR 与 EAR 都是噪声。
            #    必须放在眨眼/哈欠更新之前，因为判定要用到手部框。
            #
            #    只把【手】和【手机/杯瓶】当作遮挡物。这里绝不能把 objects 里的
            #    全部检测结果都算进去：YOLO 只要画面里有人就会输出 person 类，
            #    那个人体框覆盖整个上半身、必然和嘴部/眼部区域相交，会让遮挡
            #    判定恒为 True，把眨眼和哈欠永久冻结。
            # 遮挡物只取置信度过线（0.4）的框：低置信框现在也进了缓存，
            # 如果算进遮挡物，一个误检的杯子就可能把哈欠/眨眼冻结掉。
            blockers = ([hd['bbox'] for hd in hands]
                        + [list(o[2:]) for o in objects
                           if (o[0] in GESTURE_OBJECT_CLASSES
                               and o[1] >= distraction_detector.conf_threshold)])
            mouth_occluded = (mouth_box is not None
                              and region_occluded(mouth_box, blockers))
            eyes_occluded = (eyes_box is not None
                             and region_occluded(eyes_box, blockers))

            # 6. 眨眼 / 哈欠（遮挡时冻结），以及眨眼频率
            if landmarks:
                blink_result = blink_detector.update(
                    ear_left, ear_right, timestamp, occluded=eyes_occluded)
                yawn_result = yawn_detector.update(
                    mar, timestamp, occluded=mouth_occluded)

                blink_timestamps = [t for t in blink_timestamps
                                    if timestamp - t < 60]
                if blink_result['blink_count'] > len(blink_timestamps):
                    blink_timestamps.append(timestamp)

                state.update({
                    'ear_avg': blink_result['ear_avg'],
                    'mar': mar,
                    'is_eye_closed': blink_result['is_eye_closed'],
                    'closure_duration': blink_result['closure_duration'],
                    'gaze_direction': gaze_direction,
                    'yawn_count': yawn_result['yawn_count'],
                    'is_yawning': yawn_result['is_yawning'],
                    'yawn_duration': yawn_result['yawn_duration'],
                })

            # 7. 手部动作
            gesture = gesture_tracker.update(timestamp, hands, objects, face,
                                             h, has_object)

            # 9. 汇总指标
            metrics = dict(state)
            metrics.update({
                'blink_rate': len(blink_timestamps),
                'is_phone': distraction['phone'],
                'is_drinking': distraction['drink'],
                'hand_detected': bool(hands),
                'hand_object': gesture['hand_object'],
                'is_holding': gesture['is_holding'],
                'is_lifting': gesture['is_lifting'],
                'is_phone_call': gesture['is_phone_call'],
                'is_drinking_confirmed': gesture['is_drinking'],
                'lift_count': gesture['lift_count'],
                'mouth_occluded': mouth_occluded,
                'fps': fps,
                'frame_ms': frame_ms,
            })
            metrics['fatigue_score'] = scorer.compute(metrics)

            # 9. 绘制
            frame = draw_dashboard(frame, metrics)
            if landmarks:
                draw_face_regions(frame, lm, w, h)
            draw_objects(frame, objects, gesture['held_obj_box'])
            for hand in hands:
                draw_hand(frame, hand, w, h, held=gesture['is_holding'])

            # 10. 疲劳报警
            if metrics['fatigue_score'] > 0.7:
                cv2.putText(frame, "!!! DROWSY ALERT !!!",
                            (w // 2 - 200, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            # 点窗口 X 与按 q 都退出；window_closed 必须在 waitKey 之后、
            # 下一次 imshow 之前判断，否则窗口已经被重建了
            if key == ord('q') or window_closed():
                break
    finally:
        cap.release()
        for det in (face_landmark_detector, hand_detector):
            if det is not None:
                try:
                    det.close()
                except Exception:
                    pass
        cv2.destroyAllWindows()


def get_face_bbox(landmarks, w, h):
    """从关键点获取面部边界框"""
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]
    return [min(xs), min(ys), max(xs), max(ys)]


if __name__ == '__main__':
    main()