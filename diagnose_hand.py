"""手部检测诊断工具（临时脚本，可随时删除）。

用途：对着摄像头拿起手机/杯子，观察控制台输出，判断问题出在哪一层：
  * hand=NO              -> 手部模型没检出，可能是光照/角度/遮挡
  * 无相关物品            -> YOLO 没检出手机/杯瓶（问题在目标检测，不在关联）
  * 有物品但 HOLD=NO     -> 关联判定失败（看 overlap / center_in / dist 三个数）

运行:  python diagnose_hand.py
退出:  按 q 或点窗口关闭按钮
"""
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main as app

WINDOW = 'Hand Diagnose'


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("无法打开摄像头")
        return

    face_det = app.FaceLandmarkDetector()
    hand_det = app.HandLandmarkDetector()
    obj_det = app.DistractionDetector()
    obj_det._load_model()
    # 诊断模式：把 YOLO 入库门槛压到极低，先看它"到底看到了什么、认成什么"。
    # 正式程序里这个值是 0.25。
    obj_det.store_conf_threshold = 0.05
    names = getattr(obj_det.model, 'names', {}) or {}

    print("阈值: overlap>=%.2f  center_margin=%.2f  dist<=%.2f  conf>=%.2f"
          % (app.HOLD_OVERLAP_RATIO, app.HOLD_CENTER_MARGIN,
             app.HOLD_MAX_CENTER_DIST, app.HOLD_CONF_THRESHOLD))
    print("诊断模式: YOLO 入库门槛已压到 0.05，会显示全部类别")
    print("-" * 78)

    start = time.time()
    last_report = -1.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            ts = time.time() - start

            lm = face_det.detect(frame, int(ts * 1000))
            face_bbox = app.get_face_bbox(lm, w, h) if lm else None

            distraction = obj_det.update(frame, face_bbox)
            objects = [o for o in distraction['objects']
                       if o[0] in app.GESTURE_OBJECT_CLASSES]

            hand_lms = hand_det.detect(frame, int(ts * 1000))
            hands = [{'landmarks': hl, 'bbox': app.get_face_bbox(hl, w, h)}
                     for hl in hand_lms]

            # 每 0.5 秒报告一次，避免刷屏
            if ts - last_report >= 0.5:
                last_report = ts
                print("\n[%.1fs] 画面 %dx%d" % (ts, w, h))
                if not hands:
                    print("   手部: 未检出")
                for i, hd in enumerate(hands):
                    b = hd['bbox']
                    print("   手部#%d bbox=(%.0f,%.0f,%.0f,%.0f)" %
                          (i, b[0], b[1], b[2], b[3]))
                all_objs = distraction['objects']
                if not all_objs:
                    print("   YOLO: 没有任何检测")
                else:
                    print("   YOLO 原始检测（按置信度排序，* = 当前的相关类别）:")
                    for cls_id, conf, x1, y1, x2, y2 in sorted(
                            all_objs, key=lambda o: -o[1])[:8]:
                        nm = names.get(cls_id, str(cls_id))
                        mark = " *" if cls_id in app.GESTURE_OBJECT_CLASSES else ""
                        print("      %-14s conf=%.3f bbox=(%.0f,%.0f,%.0f,%.0f)%s"
                              % (nm, conf, x1, y1, x2, y2, mark))

                if not objects:
                    print("   -> 相关物品: 无（看上面有没有把保温杯认成别的类别）")
                for cls_id, conf, x1, y1, x2, y2 in objects:
                    name = app.CLASS_NAMES.get(cls_id, names.get(cls_id, str(cls_id)))
                    box = [x1, y1, x2, y2]
                    print("   物品: %-6s conf=%.2f bbox=(%.0f,%.0f,%.0f,%.0f)"
                          % (name, conf, x1, y1, x2, y2))
                    for i, hd in enumerate(hands):
                        ov = (app.bbox_intersection_area(box, hd['bbox'])
                              / max(app.bbox_area(box), 1e-6))
                        ci = app.bbox_center_inside(box, hd['bbox'])
                        dr = app.bbox_center_distance_ratio(box, hd['bbox'])
                        held = app.object_in_hand(box, hd['bbox'])
                        verdict = "是" if held else "否"
                        print("      vs 手#%d: 重叠=%.2f 中心内=%s 距离比=%.2f"
                              "  conf>=%.2f:%s  -> 握持=%s"
                              % (i, ov, ci, dr, app.HOLD_CONF_THRESHOLD,
                                 conf >= app.HOLD_CONF_THRESHOLD, verdict))

            # 可视化
            if lm:
                app.draw_face_regions(frame, lm, w, h)
            # 诊断模式画出【所有】检测框，相关类别红色、其它灰色
            for cls_id, conf, x1, y1, x2, y2 in distraction['objects']:
                col = ((0, 0, 255) if cls_id in app.GESTURE_OBJECT_CLASSES
                       else (160, 160, 160))
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                cv2.putText(frame, "%s %.2f" % (names.get(cls_id, cls_id), conf),
                            (int(x1), max(12, int(y1) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            for hd in hands:
                app.draw_hand(frame, hd, w, h, held=False)
            for i, hd in enumerate(hands):
                b = hd['bbox']
                cv2.putText(frame, "hand#%d" % i,
                            (int(b[0]), max(14, int(b[1]) - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or app.window_closed(WINDOW):
                break
    finally:
        cap.release()
        face_det.close()
        hand_det.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
