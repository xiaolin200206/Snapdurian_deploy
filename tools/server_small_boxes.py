"""Server-log statistic reported in the paper (Section "What deployment exposed"): among photographs the app
   reported as "detected", how many had only tiny confirmed boxes (confidence >= 0.5)? The paper reports 242 of 471
   photographs (all uploads up to November 2026) whose largest confirmed box covered less than 0.5% of the image
   (= "tiny" + "small" below). Run inside the app server container:
   docker compose exec -T app python - < tools/server_small_boxes.py
   The database itself stays private (it holds every upload)."""
import json, sqlite3, statistics

c = sqlite3.connect("/data/snapdurian.db")
rows = c.execute("SELECT detections FROM photos WHERE verdict='detected'").fetchall()

edge = full = tiny = small = 0
biggest = []
for (d,) in rows:
    boxes = [x["box"] for x in json.loads(d) if x["conf"] >= 0.5]
    if not boxes:
        continue
    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
    m = max(areas)
    biggest.append(m)
    if all(min(b[0], b[1]) < 0.01 or max(b[2], b[3]) > 0.99 for b in boxes):
        edge += 1
    if all(a > 0.8 for a in areas):
        full += 1
    if m < 0.001:
        tiny += 1
    elif m < 0.005:
        small += 1

n = len(biggest)
print(f"'检测到'的照片：{n} 张")
print(f"  所有确认框都贴着照片边：{edge} 张")
print(f"  所有确认框都占了整张 80% 以上：{full} 张")
print(f"  最大的确认框也不到整张的 0.1%：{tiny} 张")
print(f"  最大的确认框在 0.1%-0.5% 之间：{small} 张")
if n:
    print(f"  最大确认框面积的中位数：整张的 {statistics.median(biggest) * 100:.2f}%")
