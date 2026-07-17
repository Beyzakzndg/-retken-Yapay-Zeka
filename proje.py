import cv2
from ultralytics import YOLO

# YOLOv8'in en hafif ve en hızlı modeli olan 'nano' versiyonunu yüklüyoruz.
# İlk çalıştırdığınızda modeli (yolov8n.pt) otomatik olarak indirecektir.
model = YOLO('yolov8n.pt')

# Bilgisayarın varsayılan kamerasını (0) başlatıyoruz. 
# Harici bir web kamerası kullanıyorsanız bu değeri 1 veya 2 yapabilirsiniz.
cap = cv2.VideoCapture(0)

print("Kamera açılıyor... Çıkmak için 'q' tuşuna basın.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Kameradan görüntü alınamadı!")
        break

    # Sınıf ortamına uygun nesneleri filtreliyoruz:
    # 0: insan, 24: sırt çantası, 56: sandalye, 63: laptop, 67: telefon, 73: kitap
    # Eğer odadaki her şeyi algılamasını isterseniz 'classes' kısmını silebilirsiniz.
    results = model(frame, stream=True, classes=[0, 24, 56, 63, 67, 73])

    # Çerçeveleri (bounding boxes) görüntünün üzerine çizdiriyoruz
    for r in results:
        annotated_frame = r.plot()

    # İşlenmiş görüntüyü ekranda gösteriyoruz
    cv2.imshow("Canli Sinif Obje Tespiti", annotated_frame)

    # 'q' tuşuna basılırsa döngüyü kır ve programı kapat
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Kamera bağlantısını serbest bırak ve pencereleri kapat
cap.release()
cv2.destroyAllWindows()