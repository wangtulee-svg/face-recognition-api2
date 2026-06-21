"""
face-model.py - ສ້າງຂໍ້ມູນໃບໜ້າທີ່ຮູ້ຈັກ ແລະ ບັນທຶກໃສ່ pickle file
"""

import face_recognition
import pickle
import os
import sys
from pathlib import Path

def load_known_faces(face_list):
    """
    ໂຫຼດຮູບ ແລະ ເຂົ້າລະຫັດໃບໜ້າ
    
    Args:
        face_list: List of [name, filename]
    
    Returns:
        tuple: (names, encodings)
    """
    known_face_names = []
    known_face_encodings = []
    
    for name, filename in face_list:
        # ກວດສອບວ່າມີໄຟລ໌ບໍ່
        if not os.path.exists(filename):
            print(f"⚠️ ບໍ່ພົບໄຟລ໌: {filename}")
            continue
            
        try:
            print(f"📸 ກຳລັງປະມວນຜົນ: {name} ({filename})")
            face_image = face_recognition.load_image_file(filename)
            encodings = face_recognition.face_encodings(face_image)
            
            if encodings:
                known_face_names.append(name)
                known_face_encodings.append(encodings[0])
                print(f"   ✅ ສຳເລັດ: {name}")
            else:
                print(f"   ❌ ບໍ່ພົບໃບໜ້າໃນ: {filename}")
                
        except Exception as e:
            print(f"   ❌ ຜິດພາດກັບ {filename}: {str(e)}")
    
    return known_face_names, known_face_encodings

def main():
    """ຟັງຊັນຫຼັກ"""
    
    # ກຳນົດລາຍຊື່ໃບໜ້າທີ່ຮູ້ຈັກ
    known_faces = [
        ['CR7', 'Cristiano_Ronaldo.jpg'],
        ['Messi', 'messi.webp'],
        ['Haaland', 'Haaland.jpg'],
        ['Mbappe', 'Mbappe.webp'],
        # ເພີ່ມຄົນໃໝ່ທີ່ນີ້:
        # ['YourName', 'your_photo.jpg'],
    ]
    
    print("=" * 50)
    print("🚀 Face Recognition Model Training")
    print("=" * 50)
    
    # ໂຫຼດ ແລະ ເຂົ້າລະຫັດໃບໜ້າ
    names, encodings = load_known_faces(known_faces)
    
    if not names:
        print("\n❌ ບໍ່ມີໃບໜ້າທີ່ສາມາດໂຫຼດໄດ້!")
        sys.exit(1)
    
    # ບັນທຶກຂໍ້ມູນ
    output_file = 'faces.p'
    with open(output_file, 'wb') as f:
        pickle.dump((names, encodings), f)
    
    print("\n" + "=" * 50)
    print(f"✅ ບັນທຶກຂໍ້ມູນສຳເລັດ!")
    print(f"   📁 ໄຟລ໌: {output_file}")
    print(f"   👤 ຈຳນວນໃບໜ້າ: {len(names)} ຄົນ")
    print("=" * 50)
    
    # ສະແດງລາຍຊື່
    print("\n📋 ລາຍຊື່ໃບໜ້າທີ່ຮູ້ຈັກ:")
    for i, name in enumerate(names, 1):
        print(f"   {i}. {name}")

if __name__ == "__main__":
    main()