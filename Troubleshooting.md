# แก้ปัญหาที่พบบ่อย

---

## ปัญหาเกี่ยวกับ Colab

### `NameError: name 'X_train' is not defined`
**สาเหตุ:** ข้ามเซลล์ หรือ runtime ถูกตัดการเชื่อมต่อแล้วเชื่อมใหม่ ทำให้ตัวแปรหายหมด
**วิธีแก้:** `Runtime → Run all` เพื่อรันตั้งแต่ต้น หรือรันเซลล์ที่ข้ามไปตามลำดับ

### รันช้ามาก / แต่ละ epoch ใช้เวลาหลายนาที
**สาเหตุ:** ยังไม่ได้เปิด GPU
**วิธีแก้:** `Runtime → Change runtime type → T4 GPU → Save` แล้วรันใหม่ทั้งหมด
ตรวจสอบด้วย `tf.config.list_physical_devices('GPU')`

### `Your session crashed after using all available RAM`
**สาเหตุ:** โหลดข้อมูลใหญ่เกินไป หรือฝึกหลายโมเดลติดกันโดยไม่ล้างหน่วยความจำ
**วิธีแก้:**
```python
import gc, tensorflow as tf
tf.keras.backend.clear_session()
gc.collect()
```
หรือลด `batch_size` ลง แล้ว `Runtime → Restart runtime`

### หลุดการเชื่อมต่อระหว่างพักเบรก
**สาเหตุ:** Colab ตัดการเชื่อมต่อเมื่อไม่มีการใช้งานประมาณ 90 นาที
**วิธีแก้:** อย่าปิดแท็บ และรันเซลล์ใดเซลล์หนึ่งก่อนออกไปพัก
บันทึกโมเดลลง Drive ถ้าฝึกนาน

### `Cannot connect to GPU backend` / GPU เต็มโควตา
**วิธีแก้:** ใช้ CPU ไปก่อน (ลด epochs ลงครึ่งหนึ่ง) หรือรอ 12–24 ชั่วโมง
ในห้องอบรม แนะนำให้จับคู่ใช้เครื่องกับเพื่อน

---

## ปัญหาเกี่ยวกับโมเดล

### Loss เป็น `nan`
**สาเหตุที่พบบ่อยที่สุด (เรียงตามความน่าจะเป็น):**
1. ลืม normalize ข้อมูล (ค่าพิกเซล 0–255 แทนที่จะเป็น 0–1)
2. Learning rate สูงเกินไป
3. มีค่า NaN หรือ inf ในข้อมูลตั้งแต่ต้น

**วิธีตรวจ:**
```python
print(X_train.min(), X_train.max())
print("มี NaN:", np.isnan(X_train).any())
```

### Accuracy ค้างที่ประมาณ 10% (เท่ากับการเดาสุ่ม)
**สาเหตุ:**
- ใช้ loss function ผิดชนิด — label เป็นตัวเลขแต่ใช้ `categorical_crossentropy`
  (ต้องใช้ `sparse_categorical_crossentropy`)
- ชั้น output ใช้ activation ผิด (ต้องเป็น `softmax` สำหรับหลายคลาส)
- Learning rate สูงหรือต่ำเกินไปมาก

### `ValueError: Input 0 of layer is incompatible with the layer`
**สาเหตุ:** รูปร่างข้อมูลไม่ตรงกับที่โมเดลคาดหวัง

| โมเดล | รูปร่างที่ต้องการ |
|---|---|
| Dense | `(ตัวอย่าง, features)` |
| Conv2D | `(ตัวอย่าง, สูง, กว้าง, channel)` |
| LSTM / RNN | `(ตัวอย่าง, ขั้นเวลา, features)` |

**วิธีแก้:** `print(X.shape)` แล้วเพิ่มมิติด้วย `X[..., np.newaxis]` ถ้าจำเป็น

### train accuracy ต่ำกว่า val accuracy
**ไม่ใช่ความผิดปกติ** ถ้าโมเดลมี Dropout หรือ Data Augmentation
เพราะทั้งสองทำงานเฉพาะตอน train เท่านั้น ไม่ทำงานตอน validate

### โมเดลไม่เรียนรู้เลย loss ไม่ลด
**ลำดับการตรวจสอบ:**
1. Learning rate — ลองลดลง 10 เท่า และเพิ่มขึ้น 10 เท่า
2. ข้อมูล normalize แล้วหรือยัง
3. label ตรงกับข้อมูลหรือไม่ (สลับกันหรือเปล่า)
4. ลองฝึกกับข้อมูลแค่ 100 ตัวอย่าง — โมเดลที่ถูกต้องต้อง overfit ได้ 100%
   ถ้าทำไม่ได้แปลว่ามีบั๊กในโมเดลหรือข้อมูล

---

## ปัญหาเกี่ยวกับ API

### `SecretNotFoundError` หรือ `API_KEY` ว่างเปล่า
**วิธีแก้:**
1. คลิกไอคอนกุญแจ 🔑 ที่แถบซ้าย
2. ตรวจสอบว่าชื่อ secret สะกดตรงกันทุกตัวอักษร: `ANTHROPIC_API_KEY`
3. ตรวจสอบว่าเปิดสวิตช์ **Notebook access** แล้ว
4. รันเซลล์ที่โหลด key ใหม่อีกครั้ง

### `authentication_error` / `invalid x-api-key`
**สาเหตุ:** key ผิด หมดอายุ หรือคัดลอกมาไม่ครบ (มีช่องว่างติดมา)
**วิธีแก้:** สร้าง key ใหม่จากหน้า console ของผู้ให้บริการ แล้วอัปเดตใน Colab Secrets

### `rate_limit_error` หรือ `429 Too Many Requests`
**สาเหตุ:** เรียก API ถี่เกินไป หรือหลายคนใช้ key เดียวกัน
**วิธีแก้:** เว้นระยะระหว่างการเรียก
```python
import time
time.sleep(2)
```

### `model not found` หรือชื่อโมเดลใช้ไม่ได้
**สาเหตุ:** ชื่อรุ่นเปลี่ยนไป หรือบัญชีของท่านยังไม่มีสิทธิ์เข้าถึงรุ่นนั้น
**วิธีแก้:** เปลี่ยนค่าตัวแปร `MODEL` ในเซลล์ให้ตรงกับรุ่นที่บัญชีของท่านเข้าถึงได้
(ดูรายชื่อรุ่นได้จากเอกสารของผู้ให้บริการ)

### `json.JSONDecodeError` ตอนแปลงผลลัพธ์เป็น JSON
**สาเหตุ:** โมเดลใส่ข้อความอธิบายหรือ markdown code fence มาด้วย
**วิธีแก้:** ระบุใน prompt ให้ชัดว่า "ตอบเป็น JSON เท่านั้น ห้ามมีข้อความอื่น"
และตั้ง `temperature=0` พร้อมทำความสะอาดก่อน parse
```python
cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
```

---

## ปัญหาเกี่ยวกับข้อมูล

### ดาวน์โหลดชุดข้อมูลไม่สำเร็จ
**วิธีแก้:** ลองรันใหม่อีกครั้ง (บางครั้งเป็นปัญหาชั่วคราวของเซิร์ฟเวอร์)
ถ้ายังไม่ได้ให้ล้าง cache
```python
!rm -rf ~/.keras/datasets/
```

### `tensorflow_datasets` ไม่พบ
```python
!pip install -q tensorflow-datasets
```
แล้ว `Runtime → Restart runtime` ก่อนรันต่อ

### กราฟไม่แสดงภาษาไทย (ขึ้นเป็นสี่เหลี่ยม)
**สาเหตุ:** matplotlib ไม่มีฟอนต์ไทย
**วิธีแก้:**
```python
!apt-get install -y fonts-thai-tlwg -qq
import matplotlib
matplotlib.font_manager.fontManager.addfont('/usr/share/fonts/truetype/tlwg/Loma.ttf')
matplotlib.rc('font', family='Loma')
```
หรือใช้ชื่อคลาสภาษาอังกฤษในกราฟแทน (ซึ่งเป็นวิธีที่แล็บนี้ใช้)

---

## ยังแก้ไม่ได้

1. อ่านข้อความ error **บรรทัดสุดท้าย** ก่อนเสมอ — มักบอกสาเหตุตรง ๆ
2. คัดลอกข้อความ error ไปค้นหา
3. ถามผู้ช่วยสอนในห้อง หรือเปิด [Issue](../../issues) ใน repository
   พร้อมแนบข้อความ error และหมายเลขเซลล์ที่มีปัญหา
