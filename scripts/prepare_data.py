# scripts/prepare_data.py
import json
import os

# Customer service Q&A data
customer_service_data = [
    # Thông tin chung
    {
        "category": "general",
        "question": "Cửa hàng mở cửa lúc mấy giờ?",
        "answer": "Cửa hàng chúng tôi mở cửa từ 8:00 sáng đến 9:00 tối hàng ngày, kể cả thứ 7 và Chủ nhật."
    },
    {
        "category": "general", 
        "question": "Địa chỉ cửa hàng ở đâu?",
        "answer": "Chúng tôi có 3 chi nhánh: 123 Nguyễn Huệ Q1, 456 Lý Tự Trọng Q3, và 789 Cách Mạng Tháng 8 Q10."
    },
    
    # Sản phẩm
    {
        "category": "product",
        "question": "Có những sản phẩm gì?",
        "answer": "Chúng tôi cung cấp đa dạng các sản phẩm điện tử, thời trang, gia dụng và mỹ phẩm chính hãng."
    },
    {
        "category": "product",
        "question": "Hàng có bảo hành không?",
        "answer": "Tất cả sản phẩm điện tử có bảo hành chính hãng từ 12-24 tháng. Sản phẩm khác bảo hành theo quy định nhà sản xuất."
    },
    
    # Đặt hàng
    {
        "category": "order",
        "question": "Làm sao để đặt hàng?",
        "answer": "Quý khách có thể đặt hàng qua website, app mobile, hotline 1900-xxxx hoặc trực tiếp tại cửa hàng."
    },
    {
        "category": "order",
        "question": "Đặt hàng online có an toàn không?",
        "answer": "Website của chúng tôi được mã hóa SSL, thanh toán qua cổng bảo mật. Cam kết bảo mật thông tin khách hàng 100%."
    },
    
    # Giao hàng
    {
        "category": "shipping",
        "question": "Phí giao hàng bao nhiêu?",
        "answer": "Miễn phí giao hàng cho đơn từ 500k trong nội thành. Ngoại thành và tỉnh phí từ 30-50k tùy khu vực."
    },
    {
        "category": "shipping",
        "question": "Giao hàng mất bao lâu?",
        "answer": "Nội thành: 1-2 ngày. Ngoại thành: 2-3 ngày. Tỉnh khác: 3-5 ngày làm việc."
    },
    
    # Thanh toán
    {
        "category": "payment",
        "question": "Có những hình thức thanh toán nào?",
        "answer": "Chấp nhận tiền mặt, chuyển khoản, thẻ ATM, Visa/Master, ví điện tử (Momo, ZaloPay, VNPay)."
    },
    {
        "category": "payment",
        "question": "Có thể trả góp không?",
        "answer": "Có, hỗ trợ trả góp 0% lãi suất qua thẻ tín dụng cho đơn hàng từ 3 triệu đồng."
    },
    
    # Đổi trả
    {
        "category": "return",
        "question": "Chính sách đổi trả như thế nào?",
        "answer": "Đổi trả trong 7 ngày với sản phẩm lỗi. 30 ngày với sản phẩm còn nguyên seal. Hoàn tiền 100% nếu sản phẩm lỗi do nhà sản xuất."
    },
    {
        "category": "return",
        "question": "Làm sao để đổi trả hàng?",
        "answer": "Mang sản phẩm và hóa đơn đến cửa hàng hoặc gọi hotline để được hướng dẫn đổi trả tại nhà."
    },
    
    # Khuyến mãi
    {
        "category": "promotion",
        "question": "Có chương trình khuyến mãi nào không?",
        "answer": "Luôn có khuyến mãi cuối tuần giảm 10-50%. Theo dõi fanpage để cập nhật Flash Sale hàng ngày."
    },
    {
        "category": "promotion",
        "question": "Có chương trình tích điểm không?",
        "answer": "Có, tích 1 điểm cho mỗi 100k mua hàng. Đổi điểm lấy voucher giảm giá đến 500k."
    }
]

# Product catalog
products_data = [
    {
        "id": "SP001",
        "name": "iPhone 15 Pro Max",
        "category": "Điện thoại",
        "price": 34990000,
        "description": "iPhone 15 Pro Max 256GB chính hãng Apple Việt Nam",
        "in_stock": True
    },
    {
        "id": "SP002",
        "name": "Samsung Galaxy S24 Ultra",
        "category": "Điện thoại",
        "price": 33990000,
        "description": "Samsung Galaxy S24 Ultra 512GB, S-Pen, AI tích hợp",
        "in_stock": True
    },
    {
        "id": "SP003",
        "name": "Laptop Dell XPS 13",
        "category": "Laptop",
        "price": 42990000,
        "description": "Dell XPS 13 Core i7, 16GB RAM, 512GB SSD, màn hình 4K",
        "in_stock": False
    }
]

# Intent training data
intent_data = [
    {"text": "tôi muốn mua hàng", "intent": "purchase"},
    {"text": "đặt hàng như thế nào", "intent": "purchase"},
    {"text": "giá của sản phẩm này", "intent": "price_check"},
    {"text": "bao nhiêu tiền", "intent": "price_check"},
    {"text": "kiểm tra đơn hàng", "intent": "order_tracking"},
    {"text": "đơn hàng của tôi ở đâu", "intent": "order_tracking"},
    {"text": "tôi muốn đổi trả", "intent": "return"},
    {"text": "sản phẩm bị lỗi", "intent": "complaint"},
    {"text": "không hài lòng", "intent": "complaint"},
    {"text": "cảm ơn", "intent": "thanks"},
    {"text": "xin chào", "intent": "greeting"},
    {"text": "tạm biệt", "intent": "goodbye"}
]

# Save all data
os.makedirs("./data/raw", exist_ok=True)

with open("./data/raw/customer_service_qa.json", 'w', encoding='utf-8') as f:
    json.dump(customer_service_data, f, ensure_ascii=False, indent=2)

with open("./data/raw/products.json", 'w', encoding='utf-8') as f:
    json.dump(products_data, f, ensure_ascii=False, indent=2)

with open("./data/raw/intent_training.json", 'w', encoding='utf-8') as f:
    json.dump(intent_data, f, ensure_ascii=False, indent=2)

print("✅ Data prepared successfully!")
print("📁 Files created:")
print("  - data/raw/customer_service_qa.json")
print("  - data/raw/products.json")
print("  - data/raw/intent_training.json")