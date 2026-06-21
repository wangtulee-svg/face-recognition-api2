"""
face-test.py - ທົດສອບການຈຳແນກໃບໜ້າດ້ວຍຮູບທີ່ຕ້ອງການ
"""

from PIL import Image, ImageDraw, ImageFont
import face_recognition
import numpy as np
import pickle
import os
import sys

def load_known_faces():
    """ໂຫຼດຂໍ້ມູນໃບໜ້າທີ່ຮູ້ຈັກຈາກ pickle file"""
    if not os.path.exists('faces.p'):
        print("❌ ບໍ່ພົບໄຟລ໌ faces.p")
        print("💡 ກະລຸນາຮັນ face-model.py ກ່ອນ")
        sys.exit(1)
    
    with open('faces.p', 'rb') as f:
        return pickle.load(f)

def recognize_faces(image_path, known_names, known_encodings, tolerance=0.6):
    """
    ຈຳແນກໃບໜ້າໃນຮູບ
    
    Args:
        image_path: ເສັ້ນທາງຮູບ
        known_names: ລາຍຊື່ທີ່ຮູ້ຈັກ
        known_encodings: ລາຍຊື່ການເຂົ້າລະຫັດທີ່ຮູ້ຈັກ
        tolerance: ຄ່າຄວາມທົນທານ (0.6 = default)
    
    Returns:
        tuple: (faces, face_locations, image)
    """
    # ໂຫຼດຮູບ
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"ບໍ່ພົບໄຟລ໌: {image_path}")
    
    image = Image.open(image_path)
    image_np = np.array(image)
    
    # ຫາໃບໜ້າ
    face_locations = face_recognition.face_locations(image_np)
    face_encodings = face_recognition.face_encodings(image_np, face_locations)
    
    if not face_locations:
        print("⚠️ ບໍ່ພົບໃບໜ້າໃນຮູບນີ້")
        return [], [], image
    
    # ຈຳແນກໃບໜ້າ
    faces = []
    for face_encoding, face_location in zip(face_encodings, face_locations):
        if known_encodings:
            face_distances = face_recognition.face_distance(known_encodings, face_encoding)
            best_match_index = np.argmin(face_distances)
            
            if face_distances[best_match_index] <= tolerance:
                name = known_names[best_match_index]
            else:
                name = "Unknown 🤔"
        else:
            name = "No known faces 😅"
        
        faces.append((name, face_location))
    
    return faces, face_locations, image

def draw_boxes(image, faces):
    """
    ວາດກອບ ແລະ ຊື່ໃສ່ໃບໜ້າ
    
    Args:
        image: PIL Image object
        faces: List of (name, face_location)
    """
    draw = ImageDraw.Draw(image)
    
    # ລອງໃຊ້ font ທີ່ມີ
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except:
        font = ImageFont.load_default()
    
    for name, face_location in faces:
        top, right, bottom, left = face_location
        
        # ວາດກອບສີຂຽວ
        draw.rectangle([left, top, right, bottom], outline="green", width=3)
        
        # ວາດພື້ນຫຼັງສຳລັບຊື່
        text_bbox = draw.textbbox((left, top - 30), name, font=font)
        draw.rectangle(text_bbox, fill="green")
        
        # ວາດຊື່
        draw.text((left, top - 30), name, fill="white", font=font)

def main():
    """ຟັງຊັນຫຼັກ"""
    print("=" * 50)
    print("🔍 Face Recognition Test")
    print("=" * 50)
    
    # ໂຫຼດຂໍ້ມູນ
    known_names, known_encodings = load_known_faces()
    print(f"✅ ໂຫຼດຂໍ້ມູນສຳເລັດ: {len(known_names)} ຄົນ")
    
    # ເລືອກຮູບທີ່ຕ້ອງການທົດສອບ
    test_image = 'test/4_footballer2.webp'
    
    if not os.path.exists(test_image):
        print(f"⚠️ ບໍ່ພົບໄຟລ໌: {test_image}")
        print("💡 ກະລຸນາກຳນົດເສັ້ນທາງຮູບທີ່ຕ້ອງການທົດສອບ")
        
        # ໃຫ້ຜູ້ໃຊ້ປ້ອນເສັ້ນທາງ
        test_image = input("📁 ປ້ອນເສັ້ນທາງຮູບ (ຫຼືກົດ Enter ເພື່ອຍົກເລີກ): ").strip()
        if not test_image or not os.path.exists(test_image):
            print("❌ ຍົກເລີກການທົດສອບ")
            return
    
    print(f"\n📸 ກຳລັງວິເຄາະຮູບ: {test_image}")
    
    try:
        # ຈຳແນກໃບໜ້າ
        faces, face_locations, image = recognize_faces(
            test_image, known_names, known_encodings
        )
        
        if not faces:
            print("⚠️ ບໍ່ພົບໃບໜ້າໃນຮູບນີ້")
            return
        
        # ວາດກອບ ແລະ ຊື່
        draw_boxes(image, faces)
        
        # ສະແດງຜົນ
        print(f"\n✅ ພົບໃບໜ້າທັງໝົດ: {len(faces)} ໃບໜ້າ")
        for i, (name, _) in enumerate(faces, 1):
            print(f"   {i}. {name}")
        
        # ສະແດງຮູບ
        image.show()
        print("\n🖼️ ກົດ X ຫຼື ປິດໜ້າຕ່າງເພື່ອປິດຮູບ")
        
    except Exception as e:
        print(f"❌ ຜິດພາດ: {str(e)}")

if __name__ == "__main__":
    main()