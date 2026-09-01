# การตั้งค่า Google Colab

หน้านี้ใช้เตรียมความพร้อมก่อนเข้าอบรม ควรทำให้เสร็จ **ก่อนวันอบรม** เพื่อไม่ให้เสียเวลาในห้อง

---

## 1. เปิด Notebook

1. เข้าสู่ระบบบัญชี Google ของท่าน
2. คลิกปุ่ม **Open in Colab** จากหน้า [README](../../blob/main/README.md) ของ repository
3. Colab จะเปิด notebook ในโหมดอ่านอย่างเดียว
4. คลิก **File → Save a copy in Drive** เพื่อสร้างสำเนาที่แก้ไขได้ของตนเอง

> 💡 ถ้าไม่ทำขั้นตอนที่ 4 การแก้ไขของท่านจะไม่ถูกบันทึก

---

## 2. เปิดใช้งาน GPU

**สำคัญมาก** — ถ้าไม่เปิด GPU แล็บจะใช้เวลานานกว่าเดิม 8–10 เท่า

```
Runtime → Change runtime type → Hardware accelerator → T4 GPU → Save
```

ตรวจสอบว่าเปิดสำเร็จหรือไม่ด้วยการรันเซลล์นี้

```python
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
print("✅ พบ GPU:", gpus[0].name) if gpus else print("⚠️ ไม่พบ GPU")
```

ถ้ายังไม่พบ GPU ให้ลอง `Runtime → Disconnect and delete runtime` แล้วตั้งค่าใหม่อีกครั้ง

---

## 3. รันเซลล์

| การกระทำ | ปุ่มลัด |
|---|---|
| รันเซลล์ปัจจุบัน แล้วไปเซลล์ถัดไป | `Shift + Enter` |
| รันเซลล์ปัจจุบัน อยู่ที่เดิม | `Ctrl + Enter` |
| รันทุกเซลล์ตั้งแต่ต้น | `Runtime → Run all` |
| หยุดเซลล์ที่กำลังทำงาน | `Ctrl + M` แล้ว `I` |

> ⚠️ **ต้องรันเซลล์ตามลำดับจากบนลงล่าง** เพราะเซลล์หลัง ๆ ใช้ตัวแปรจากเซลล์ก่อนหน้า
> ถ้าเจอ `NameError` มักแปลว่าข้ามเซลล์ไป

---

## 4. ตั้งค่า API Key (เฉพาะแล็บ 2 ตอนที่ 5–7)

ต้องใช้ **Colab Secrets** เท่านั้น ห้ามพิมพ์ key ลงในเซลล์โค้ดโดยตรง

### ขั้นตอน

1. คลิกไอคอน **รูปกุญแจ 🔑** ที่แถบด้านซ้ายของ Colab
2. กด **+ Add new secret**
3. ช่อง **Name** ใส่ `ANTHROPIC_API_KEY`
4. ช่อง **Value** วางค่า API key ของท่าน
5. เปิดสวิตช์ **Notebook access** ให้เป็นสีเขียว

### ตรวจสอบ

```python
from google.colab import userdata
key = userdata.get('ANTHROPIC_API_KEY')
print("✅ พบ key แล้ว" if key else "⚠️ ยังไม่พบ key")
```

### ทำไมต้องใช้ Secrets

ถ้าพิมพ์ key ลงในเซลล์โค้ดตรง ๆ แล้วแชร์ notebook หรือ push ขึ้น GitHub
key จะติดไปด้วยและถูกนำไปใช้โดยผู้อื่นได้ทันที ซึ่งหมายถึงค่าใช้จ่ายที่ท่านต้องรับผิดชอบ

> **ไม่มี API key ก็เข้าอบรมได้** แล็บ 2 ตอนที่ 1–4 (RNN/LSTM) ทำได้ครบถ้วนโดยไม่ต้องใช้ key
> สำหรับตอนที่ 5–7 แนะนำให้จับคู่กับเพื่อนที่มี key

---

## 5. ข้อจำกัดของ Colab รุ่นฟรี

| ข้อจำกัด | รายละเอียด | ผลกระทบต่อแล็บ |
|---|---|---|
| เวลาใช้ GPU | จำกัดต่อวัน ไม่ประกาศตัวเลขแน่นอน | ปกติเพียงพอสำหรับทั้งวัน |
| ตัดการเชื่อมต่อเมื่อไม่ใช้งาน | ประมาณ 90 นาที | อย่าปิดแท็บทิ้งไว้ระหว่างพัก |
| เวลาสูงสุดต่อ session | ประมาณ 12 ชั่วโมง | ไม่กระทบ |
| ไฟล์ที่อัปโหลด | หายเมื่อ runtime ถูกตัด | บันทึกผลงานลง Google Drive |

### บันทึกไฟล์ลง Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
model.save('/content/drive/MyDrive/my_model.keras')
```

---

## 6. ทดสอบความพร้อม

รันเซลล์นี้ก่อนวันอบรม ถ้าผ่านทั้งหมดแปลว่าพร้อมแล้ว

```python
import tensorflow as tf, numpy as np, matplotlib, sklearn
print("TensorFlow  :", tf.__version__)
print("NumPy       :", np.__version__)
print("Matplotlib  :", matplotlib.__version__)
print("scikit-learn:", sklearn.__version__)
print("GPU         :", tf.config.list_physical_devices('GPU') or "⚠️ ยังไม่ได้เปิด")

# ทดสอบดาวน์โหลดชุดข้อมูล
(X, y), _ = tf.keras.datasets.fashion_mnist.load_data()
print("ชุดข้อมูล   :", X.shape, "✅ พร้อมใช้งาน")
```

---

## หากติดปัญหา

ดูหน้า **[[แก้ปัญหาที่พบบ่อย|Troubleshooting]]**
