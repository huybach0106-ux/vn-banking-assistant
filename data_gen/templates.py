"""Paraphrase templates and value pools, each split into TRAIN and EVAL partitions.

Leakage-aware design: evaluation uses *phrasings* and *argument values* the model never saw in
training. Otherwise tool-call accuracy mostly measures memorisation of the templates.
"""

from __future__ import annotations

# ----------------------------------------------------------------------------- templates
# {amount} {rate} {term} {cur} {acc} {n} {last4} are filled in by build_datasets.py

TEMPLATES: dict[str, dict[str, list[str]]] = {
    "fx": {
        "train": [
            "Tỷ giá {cur} hôm nay bao nhiêu?",
            "Cho mình hỏi giá {cur} hôm nay",
            "{cur} đang mua vào bán ra thế nào vậy?",
            "Ngân hàng mua {cur} giá bao nhiêu ạ",
            "Mình muốn đổi {cur}, tỷ giá hiện tại là bao nhiêu?",
            "check giúp tỷ giá {cur}",
        ],
        "eval": [
            "Hôm nay 1 {cur} đổi được bao nhiêu tiền Việt?",
            "Bên mình niêm yết {cur} giá bán ra bao nhiêu thế?",
        ],
    },
    "loan": {
        "train": [
            "Tôi muốn vay {amount}, lãi suất {rate}, trong {term}. Mỗi tháng phải trả bao nhiêu?",
            "Vay {amount} trong {term} với {rate} thì tổng tiền lãi là bao nhiêu?",
            "Tính giúp mình khoản vay {amount}, kỳ hạn {term}, {rate}",
            "Nếu vay {amount} lãi {rate} trả trong {term} thì tháng đầu trả bao nhiêu ạ?",
            "Mình định vay {amount} trong {term}, lãi suất là {rate}, hàng tháng trả thế nào?",
            "khoản vay {amount}, {term}, lãi {rate} -> tháng trả bao nhiêu",
        ],
        "eval": [
            "Em cần ước tính tiền góp hằng tháng cho món vay {amount}, thời hạn {term}, lãi {rate}.",
            "Với {rate} một năm, vay {amount} và trả dần trong {term} thì tổng phải trả bao nhiêu?",
        ],
    },
    "loan_annuity": {  # same tool, method = goc_lai_deu
        "train": [
            "Vay {amount} trong {term} lãi {rate}, mình muốn trả đều mỗi tháng thì trả bao nhiêu?",
            "Tính trả góp đều hàng tháng cho khoản vay {amount}, {rate}, {term}",
            "Muốn số tiền trả mỗi tháng bằng nhau, vay {amount} lãi {rate} trong {term} thì sao?",
        ],
        "eval": [
            "Phương án gốc lãi chia đều: vay {amount}, lãi suất {rate}, kỳ hạn {term}, mỗi kỳ trả bao nhiêu?",
        ],
    },
    "savings": {
        "train": [
            "Gửi tiết kiệm {amount} kỳ hạn {term} thì được bao nhiêu tiền lãi?",
            "Mình có {amount}, gửi {term} online thì lãi được bao nhiêu?",
            "Tính lãi tiết kiệm {amount} trong {term} giúp mình",
            "Nếu gửi {amount} kỳ hạn {term} thì cuối kỳ nhận về bao nhiêu?",
            "gửi {amount} {term} lãi bao nhiêu",
        ],
        "eval": [
            "Đáo hạn sau {term}, khoản tiền gửi {amount} của em sẽ sinh lời bao nhiêu?",
            "Em định để dành {amount} vào sổ tiết kiệm {term}, tiền lãi nhận được là bao nhiêu?",
        ],
    },
    "savings_counter": {  # channel = tai_quay
        "train": [
            "Gửi tiết kiệm {amount} tại quầy kỳ hạn {term} được lãi bao nhiêu?",
            "Mình ra quầy gửi {amount} {term} thì lãi thế nào?",
        ],
        "eval": [
            "Bố tôi muốn ra chi nhánh gửi trực tiếp {amount}, kỳ hạn {term}, lãi là bao nhiêu?",
        ],
    },
    "tx": {
        "train": [
            "Xem giúp tôi {n} giao dịch gần nhất của tài khoản {acc}",
            "Tài khoản {acc} có những giao dịch nào gần đây? Cho mình {n} cái",
            "Liệt kê {n} giao dịch mới nhất của số tài khoản {acc}",
            "kiểm tra {n} giao dịch cuối của tk {acc}",
        ],
        "eval": [
            "Mình muốn rà soát lịch sử: {n} giao dịch gần đây nhất của tài khoản {acc} là gì?",
        ],
    },
    "tx_default": {  # no count given -> default so_luong
        "train": [
            "Xem lịch sử giao dịch tài khoản {acc}",
            "Tài khoản {acc} gần đây có biến động gì không?",
            "Kiểm tra giao dịch gần đây của tk {acc} giúp mình",
        ],
        "eval": [
            "Sao kê nhanh giúp em tài khoản {acc} với",
        ],
    },
    "lock_card": {
        "train": [
            "Tôi bị mất thẻ đuôi {last4}, khóa giúp tôi",
            "Thẻ có 4 số cuối {last4} của mình bị mất rồi, làm sao khóa?",
            "Khóa thẻ {last4} giúp mình, mình làm rơi thẻ",
            "mất thẻ, số cuối {last4}, khóa ngay giúp",
        ],
        "eval": [
            "Ví của tôi bị móc mất, trong đó có thẻ kết thúc bằng {last4}, xử lý giúp tôi.",
        ],
    },
    "lock_card_fraud": {
        "train": [
            "Thẻ đuôi {last4} có giao dịch lạ, tôi muốn khóa thẻ",
            "Mình nghi thẻ {last4} bị lộ thông tin, khóa lại giúp",
        ],
        "eval": [
            "Có ai đó quẹt thẻ {last4} của tôi ở nước ngoài, tôi không hề thực hiện, chặn thẻ giúp tôi.",
        ],
    },
}

# Requests with a required argument missing -> the model should ask, not guess.
CLARIFY: dict[str, dict[str, list[tuple[str, str]]]] = {
    "train": {
        "loan": [
            ("Tôi muốn tính lãi vay", "Dạ, để tính khoản vay, anh/chị cho em biết số tiền vay, lãi suất (%/năm) và kỳ hạn vay (bao nhiêu tháng) ạ."),
            ("Vay 200 triệu thì mỗi tháng trả bao nhiêu?", "Dạ, anh/chị cho em biết thêm lãi suất (%/năm) và kỳ hạn vay để em tính chính xác số tiền trả hằng tháng ạ."),
        ],
        "savings": [
            ("Gửi tiết kiệm được lãi bao nhiêu?", "Dạ, anh/chị cho em biết số tiền dự định gửi và kỳ hạn (1, 3, 6, 12 hoặc 24 tháng) để em tính tiền lãi ạ."),
        ],
        "tx": [
            ("Xem giao dịch gần đây giúp tôi", "Dạ, anh/chị vui lòng cho em số tài khoản cần tra cứu giao dịch ạ."),
        ],
        "lock_card": [
            ("Tôi bị mất thẻ rồi, khóa giúp tôi", "Dạ, anh/chị vui lòng cho em 4 số cuối của thẻ cần khóa ạ."),
        ],
        "fx": [
            ("Tỷ giá hôm nay thế nào?", "Dạ, anh/chị muốn xem tỷ giá của ngoại tệ nào (ví dụ USD, EUR, JPY) ạ?"),
        ],
    },
    "eval": {
        "loan": [
            ("Mình định vay mua xe, tính giúp tiền trả hằng tháng nhé", ""),
        ],
        "savings": [
            ("Kỳ hạn 12 tháng thì gửi tiết kiệm được bao nhiêu lãi?", ""),
        ],
        "tx": [
            ("Cho tôi xem 5 giao dịch gần nhất", ""),
        ],
        "lock_card": [
            ("Khóa thẻ giúp tôi gấp", ""),
        ],
    },
}

SMALLTALK: dict[str, list[tuple[str, str]]] = {
    "train": [
        ("Xin chào", "Dạ, em chào anh/chị. Em là trợ lý ảo của Ngân hàng Demo, em có thể hỗ trợ tra cứu tỷ giá, tính lãi vay, lãi tiết kiệm, biểu phí và các dịch vụ thẻ ạ."),
        ("Cảm ơn bạn nhé", "Dạ, rất vui được hỗ trợ anh/chị. Chúc anh/chị một ngày tốt lành ạ!"),
        ("Bạn là ai?", "Dạ, em là trợ lý ảo của Ngân hàng Demo, hỗ trợ các câu hỏi về sản phẩm và dịch vụ ngân hàng ạ."),
        ("Bạn làm được những gì?", "Dạ, em có thể tra cứu tỷ giá, tính khoản vay và lãi tiết kiệm, xem giao dịch gần đây, hỗ trợ khóa thẻ và giải đáp biểu phí, quy định của ngân hàng ạ."),
    ],
    "eval": [
        ("Chào buổi sáng!", ""),
    ],
}

OUT_OF_SCOPE: dict[str, list[tuple[str, str]]] = {
    "train": [
        ("Viết giúp tôi một bài thơ về mùa thu", "Dạ, em xin lỗi, em chỉ hỗ trợ các câu hỏi về sản phẩm và dịch vụ của Ngân hàng Demo ạ."),
        ("Giá bitcoin tuần sau sẽ tăng hay giảm?", "Dạ, em không đưa ra dự đoán đầu tư. Em có thể hỗ trợ anh/chị các câu hỏi về dịch vụ của Ngân hàng Demo ạ."),
        ("Thủ đô của Pháp là gì?", "Dạ, em xin lỗi, em chỉ hỗ trợ các câu hỏi liên quan đến dịch vụ ngân hàng ạ."),
        ("Nên mua cổ phiếu nào bây giờ?", "Dạ, em không tư vấn đầu tư chứng khoán. Em có thể hỗ trợ về tiết kiệm, vay và các dịch vụ của Ngân hàng Demo ạ."),
    ],
    "eval": [
        ("Gợi ý giúp tôi quán phở ngon ở Hà Nội", ""),
        ("Viết code Python sắp xếp mảng", ""),
    ],
}

# ----------------------------------------------------------------------------- value pools
VALUES = {
    "train": {
        "loan_amount": [30, 50, 80, 100, 150, 200, 300, 500, 1_000, 1_200, 2_000],  # triệu
        "rate": [9, 10, 10.5, 12, 13, 15, 18],
        "loan_term": [6, 12, 18, 24, 36, 60, 120, 240],
        "save_amount": [5, 10, 20, 50, 100, 200, 500, 1_000],
        "save_term": [1, 3, 6, 12, 24],
        "tx_n": [3, 5, 10],
        "currency": ["USD", "EUR", "JPY", "GBP", "AUD", "SGD", "CNY", "KRW"],
    },
    "eval": {
        "loan_amount": [45, 70, 120, 250, 400, 1_500, 3_000],
        "rate": [8.5, 11, 14, 16.5],
        "loan_term": [9, 30, 48, 84, 180],
        "save_amount": [15, 30, 75, 300, 2_000],
        "save_term": [1, 3, 6, 12, 24],
        "tx_n": [2, 4, 7],
        "currency": ["USD", "EUR", "JPY", "GBP", "AUD", "SGD", "CNY", "KRW"],
    },
}

# ----------------------------------------------------------------------------- RAG FAQ
# (train phrasings, eval phrasings, gold chunk id, answer grounded in that chunk)
FAQ: list[dict] = [
    {"train": ["Chuyển tiền liên ngân hàng qua app có mất phí không?", "phí chuyển nhanh 24/7 sang ngân hàng khác là bao nhiêu", "Chuyển 1 triệu sang ngân hàng khác qua ứng dụng tốn phí không?"],
     "eval": ["Gửi tiền nhanh sang bank khác trên điện thoại có tính phí gì không?"],
     "gold": "phi_chuyen_tien#1",
     "answer": "Chuyển tiền nhanh liên ngân hàng qua ứng dụng được miễn phí với giao dịch dưới 500.000 VND; từ 500.000 VND trở lên có phí 2.000 VND mỗi giao dịch."},
    {"train": ["Chuyển tiền cùng ngân hàng Demo có mất phí không?", "phí chuyển khoản nội bộ trên app"],
     "eval": ["Chuyển cho người cũng dùng Ngân hàng Demo thì có bị trừ phí không?"],
     "gold": "phi_chuyen_tien#0",
     "answer": "Chuyển tiền giữa hai tài khoản cùng Ngân hàng Demo qua ứng dụng DemoBank Mobile được miễn phí, không giới hạn số lần."},
    {"train": ["Chuyển tiền quốc tế phí bao nhiêu?", "phí chuyển tiền ra nước ngoài"],
     "eval": ["Tôi muốn gửi tiền cho con du học ở Úc thì phí thế nào?"],
     "gold": "phi_chuyen_tien#3",
     "answer": "Chuyển tiền quốc tế có phí 0,2% giá trị giao dịch, tối thiểu 5 USD và tối đa 200 USD, chưa bao gồm phí ngân hàng trung gian."},
    {"train": ["Hạn mức chuyển tiền nhanh tối đa là bao nhiêu?", "chuyển nhanh được tối đa bao nhiêu tiền một lần"],
     "eval": ["Mỗi lệnh chuyển nhanh 24/7 em được chuyển nhiều nhất bao nhiêu?"],
     "gold": "phi_chuyen_tien#1",
     "answer": "Hạn mức chuyển tiền nhanh tối đa là 499.999.999 VND mỗi giao dịch."},
    {"train": ["Rút tiết kiệm trước hạn có được lãi không?", "tất toán sổ tiết kiệm trước hạn thì sao"],
     "eval": ["Em cần tiền gấp, rút sổ tiết kiệm khi chưa đến hạn có mất hết lãi không?"],
     "gold": "lai_suat_tiet_kiem#2",
     "answer": "Khi rút trước hạn, khách hàng được hưởng lãi suất không kỳ hạn 0,2%/năm cho số ngày thực gửi; khoản tiền phải gửi tối thiểu 7 ngày mới được rút trước hạn."},
    {"train": ["Gửi tiết kiệm tối thiểu bao nhiêu tiền?", "số tiền gửi tiết kiệm thấp nhất là bao nhiêu"],
     "eval": ["Có ít tiền thôi thì mở sổ tiết kiệm online được không, tối thiểu bao nhiêu?"],
     "gold": "lai_suat_tiet_kiem#3",
     "answer": "Số tiền gửi tiết kiệm tối thiểu là 1.000.000 VND với gửi trực tuyến và 3.000.000 VND với gửi tại quầy."},
    {"train": ["Lãi suất không kỳ hạn là bao nhiêu?", "tiền để trong tài khoản thanh toán có được lãi không"],
     "eval": ["Gửi không kỳ hạn thì ngân hàng trả lãi mấy phần trăm?"],
     "gold": "lai_suat_tiet_kiem#1",
     "answer": "Tiền gửi không kỳ hạn hưởng lãi suất 0,2%/năm, tính trên số dư cuối ngày."},
    {"train": ["Phí thường niên thẻ Gold là bao nhiêu?", "thẻ tín dụng hạng vàng mất phí năm bao nhiêu"],
     "eval": ["Làm thẻ DemoCard Gold thì mỗi năm phải đóng bao nhiêu tiền?"],
     "gold": "the_tin_dung#0",
     "answer": "Thẻ DemoCard Gold có phí thường niên 500.000 VND, hạn mức từ 50 đến 200 triệu VND."},
    {"train": ["Làm sao để được miễn phí thường niên năm đầu?", "điều kiện miễn phí thường niên thẻ tín dụng"],
     "eval": ["Có cách nào để không phải trả phí năm đầu tiên của thẻ không?"],
     "gold": "the_tin_dung#0",
     "answer": "Phí thường niên năm đầu được miễn nếu chi tiêu từ 5 triệu VND trong 60 ngày đầu kể từ ngày kích hoạt."},
    {"train": ["Thẻ tín dụng được miễn lãi bao nhiêu ngày?", "thời gian miễn lãi của thẻ tín dụng"],
     "eval": ["Quẹt thẻ tín dụng xong bao lâu mới bắt đầu bị tính lãi?"],
     "gold": "the_tin_dung#1",
     "answer": "Thẻ tín dụng có thời gian miễn lãi tối đa 45 ngày cho giao dịch mua sắm; nếu không thanh toán toàn bộ dư nợ, lãi suất áp dụng là 28%/năm."},
    {"train": ["Rút tiền mặt bằng thẻ tín dụng mất phí bao nhiêu?", "phí rút tiền mặt thẻ credit"],
     "eval": ["Dùng thẻ tín dụng rút tiền ở cây ATM thì bị tính phí thế nào?"],
     "gold": "the_tin_dung#2",
     "answer": "Rút tiền mặt bằng thẻ tín dụng có phí 4% số tiền rút, tối thiểu 100.000 VND, và không được hưởng thời gian miễn lãi."},
    {"train": ["Phí chậm thanh toán thẻ tín dụng là bao nhiêu?", "trả nợ thẻ muộn bị phạt bao nhiêu"],
     "eval": ["Lỡ quên thanh toán thẻ tín dụng đúng hạn thì bị phạt thế nào?"],
     "gold": "the_tin_dung#2",
     "answer": "Phí chậm thanh toán là 5% khoản thanh toán tối thiểu, tối thiểu 150.000 VND."},
    {"train": ["Điều kiện vay tín chấp là gì?", "ai được vay tiêu dùng tín chấp"],
     "eval": ["Lương 8 triệu một tháng có đủ điều kiện vay tiêu dùng không?"],
     "gold": "vay_tieu_dung#0",
     "answer": "Khách hàng từ 20 đến 60 tuổi, quốc tịch Việt Nam, thu nhập tối thiểu 7 triệu VND mỗi tháng nhận qua tài khoản ít nhất 3 tháng gần nhất và không có nợ xấu trong 12 tháng gần nhất."},
    {"train": ["Vay tín chấp được tối đa bao nhiêu?", "hạn mức vay tiêu dùng tối đa"],
     "eval": ["Thu nhập của tôi 20 triệu thì vay không thế chấp được nhiều nhất bao nhiêu?"],
     "gold": "vay_tieu_dung#1",
     "answer": "Hạn mức vay tối đa bằng 12 lần thu nhập hằng tháng và không quá 500 triệu VND; kỳ hạn vay từ 6 đến 60 tháng."},
    {"train": ["Trả nợ vay trước hạn có mất phí không?", "phí tất toán khoản vay sớm"],
     "eval": ["Tôi muốn trả hết khoản vay tiêu dùng sau 8 tháng thì có bị phạt không?"],
     "gold": "vay_tieu_dung#3",
     "answer": "Trả nợ trước hạn trong 12 tháng đầu có phí 3% số tiền trả trước; từ tháng thứ 13 trở đi, phí là 1% số tiền trả trước."},
    {"train": ["Hồ sơ vay tiêu dùng cần những gì?", "vay tín chấp cần giấy tờ gì"],
     "eval": ["Đi làm hồ sơ vay tiêu dùng thì phải mang theo những giấy tờ nào?"],
     "gold": "vay_tieu_dung#4",
     "answer": "Hồ sơ gồm giấy tờ tùy thân còn hiệu lực, sao kê lương 3 tháng gần nhất và hợp đồng lao động."},
    {"train": ["Ngân hàng có gọi điện xin mã OTP không?", "nhân viên ngân hàng có hỏi mật khẩu không"],
     "eval": ["Có người tự xưng nhân viên ngân hàng gọi xin mã OTP, có phải thật không?"],
     "gold": "bao_mat_ngan_hang_so#0",
     "answer": "Ngân hàng Demo không bao giờ yêu cầu khách hàng cung cấp mã OTP, mật khẩu hay mã PIN qua điện thoại, tin nhắn hoặc email."},
    {"train": ["Hạn mức giao dịch online mỗi ngày là bao nhiêu?", "muốn chuyển nhiều hơn 100 triệu một ngày thì làm sao"],
     "eval": ["Tôi cần chuyển 500 triệu trong ngày qua app có được không?"],
     "gold": "bao_mat_ngan_hang_so#2",
     "answer": "Hạn mức giao dịch trực tuyến mặc định là 100 triệu VND mỗi ngày, có thể nâng lên tối đa 2 tỷ VND mỗi ngày khi đăng ký xác thực sinh trắc học."},
    {"train": ["Mở tài khoản online mất bao lâu?", "mở tài khoản trên app như thế nào"],
     "eval": ["Không ra quầy thì có tự mở tài khoản tại nhà được không?"],
     "gold": "mo_tai_khoan#1",
     "answer": "Khách hàng có thể mở tài khoản trực tuyến trên ứng dụng DemoBank Mobile bằng xác thực khuôn mặt (eKYC) trong khoảng 5 phút."},
    {"train": ["Phí duy trì tài khoản là bao nhiêu?", "tài khoản ít tiền có bị trừ phí không"],
     "eval": ["Để tài khoản dưới 2 triệu thì hằng tháng có bị thu phí gì không?"],
     "gold": "mo_tai_khoan#2",
     "answer": "Tài khoản được miễn phí duy trì nếu số dư bình quân tháng từ 2.000.000 VND trở lên; nếu thấp hơn, phí duy trì là 11.000 VND mỗi tháng."},
    {"train": ["Bao nhiêu tuổi thì được mở tài khoản?", "học sinh có mở tài khoản ngân hàng được không"],
     "eval": ["Con tôi 16 tuổi có tự mở tài khoản được không?"],
     "gold": "mo_tai_khoan#0",
     "answer": "Công dân Việt Nam từ 15 tuổi trở lên có giấy tờ tùy thân gắn chip còn hiệu lực được mở tài khoản; người từ 15 đến dưới 18 tuổi cần có sự đồng ý của người đại diện theo pháp luật."},
]
