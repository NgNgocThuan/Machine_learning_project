
import re
import sys
from pathlib import Path

import pandas as pd

NHOM_SAN_PHAM = "SAN_PHAM"
NHOM_SAN_PHAM_NGOAI_MAU = "SAN_PHAM_NGOAI_MAU"
NHOM_PHI_VAN_CHUYEN = "PHI_VAN_CHUYEN"
NHOM_PHI_DICH_VU = "PHI_DICH_VU"
NHOM_CHIET_KHAU = "CHIET_KHAU"
NHOM_DIEU_CHINH_THU_CONG = "DIEU_CHINH_THU_CONG"
NHOM_HANG_MAU = "HANG_MAU"
NHOM_VOUCHER = "VOUCHER"
NHOM_KHONG_XAC_DINH = "KHONG_XAC_DINH"

MAU_MA_SAN_PHAM = re.compile(r"^\d{5}[A-Z]{0,2}$")

TU_DIEN_MA_DAC_BIET = {
    "POST": NHOM_PHI_VAN_CHUYEN,
    "DOT": NHOM_PHI_VAN_CHUYEN,
    "C2": NHOM_PHI_VAN_CHUYEN,
    "AMAZONFEE": NHOM_PHI_DICH_VU,
    "BANK CHARGES": NHOM_PHI_DICH_VU,
    "CRUK": NHOM_PHI_DICH_VU,
    "D": NHOM_CHIET_KHAU,
    "M": NHOM_DIEU_CHINH_THU_CONG,
    "B": NHOM_DIEU_CHINH_THU_CONG,
    "S": NHOM_HANG_MAU,
    "PADS": NHOM_SAN_PHAM_NGOAI_MAU,
}

TU_DIEN_TIEN_TO = {
    "GIFT_": NHOM_VOUCHER,
    "DCGS": NHOM_SAN_PHAM_NGOAI_MAU,
}

NHOM_DUOC_GIU = {NHOM_SAN_PHAM, NHOM_SAN_PHAM_NGOAI_MAU}

Y_NGHIA_NHOM = {
    NHOM_SAN_PHAM: "Sản phẩm bán thật, mã theo mẫu 5 chữ số kèm chữ cái",
    NHOM_SAN_PHAM_NGOAI_MAU: "Sản phẩm thật nhưng mã không theo mẫu chuẩn (PADS, DCGS...)",
    NHOM_PHI_VAN_CHUYEN: "Phí vận chuyển, không phản ánh sản phẩm khách chọn mua",
    NHOM_PHI_DICH_VU: "Phí ngân hàng, hoa hồng, phí sàn Amazon, là chi phí của cửa hàng",
    NHOM_CHIET_KHAU: "Chiết khấu, luôn nằm trong hóa đơn hủy với số lượng âm",
    NHOM_DIEU_CHINH_THU_CONG: "Điều chỉnh kế toán thủ công (Manual, nợ xấu), đơn giá rất lớn",
    NHOM_HANG_MAU: "Hàng mẫu (Samples), số lượng 1 hoặc -1",
    NHOM_VOUCHER: "Phiếu quà tặng Dotcomgiftshop, không phải hàng hóa",
    NHOM_KHONG_XAC_DINH: "Mã không khớp mẫu nào, cần kiểm tra thủ công",
}

QUY_TAC_GIU = "GIU"
QUY_TAC_LOAI = "LOAI"


def chuan_hoa_ma(ma_hang):
    """Bỏ khoảng trắng hai đầu và viết hoa để so khớp ổn định (m và M là một mã)."""
    return str(ma_hang).strip().upper()


def phan_loai_ma_san_pham(ma_hang):
    """Trả về tên nhóm của một StockCode."""
    ma = chuan_hoa_ma(ma_hang)
    if ma in TU_DIEN_MA_DAC_BIET:
        return TU_DIEN_MA_DAC_BIET[ma]
    for tien_to, nhom in TU_DIEN_TIEN_TO.items():
        if ma.startswith(tien_to):
            return nhom
    if MAU_MA_SAN_PHAM.match(ma):
        return NHOM_SAN_PHAM
    return NHOM_KHONG_XAC_DINH


def gan_nhom_ma(du_lieu):
    """Thêm hai cột NhomMa và LaSanPham vào bản sao của du_lieu."""
    ket_qua = du_lieu.copy()
    # Chỉ phân loại trên các mã duy nhất rồi map lại, nhanh hơn apply trên 541k dòng.
    bang_nhom = {ma: phan_loai_ma_san_pham(ma) for ma in ket_qua["StockCode"].unique()}
    ket_qua["NhomMa"] = ket_qua["StockCode"].map(bang_nhom)
    ket_qua["LaSanPham"] = ket_qua["NhomMa"].isin(NHOM_DUOC_GIU)
    return ket_qua


def thong_ke_ma_dac_biet(du_lieu):
    """
    Thống kê từng mã không thuộc nhóm SAN_PHAM (mã đặc biệt).
    Mỗi dòng của kết quả là một StockCode.
    """
    co_nhom = gan_nhom_ma(du_lieu)
    can_thong_ke = co_nhom[co_nhom["NhomMa"] != NHOM_SAN_PHAM].copy()
    can_thong_ke["MaChuanHoa"] = can_thong_ke["StockCode"].map(chuan_hoa_ma)
    can_thong_ke["TongTien"] = can_thong_ke["Quantity"] * can_thong_ke["UnitPrice"]
    can_thong_ke["LaHoaDonHuy"] = can_thong_ke["InvoiceNo"].astype(str).str.startswith("C")
    can_thong_ke["ThieuKhachHang"] = can_thong_ke["CustomerID"].isna()

    def mo_ta_pho_bien(chuoi_mo_ta):
        gia_tri = chuoi_mo_ta.dropna().astype(str).str.strip()
        return gia_tri.value_counts().index[0] if len(gia_tri) else ""

    bang = can_thong_ke.groupby("MaChuanHoa").agg(
        NhomMa=("NhomMa", "first"),
        MoTaPhoBien=("Description", mo_ta_pho_bien),
        SoDong=("StockCode", "size"),
        SoHoaDon=("InvoiceNo", "nunique"),
        SoDongHoaDonHuy=("LaHoaDonHuy", "sum"),
        SoDongThieuKhachHang=("ThieuKhachHang", "sum"),
        SoLuongNhoNhat=("Quantity", "min"),
        SoLuongLonNhat=("Quantity", "max"),
        DonGiaNhoNhat=("UnitPrice", "min"),
        DonGiaLonNhat=("UnitPrice", "max"),
        TongTien=("TongTien", "sum"),
    ).reset_index().rename(columns={"MaChuanHoa": "MaSanPham"})

    bang["QuyTac"] = bang["NhomMa"].map(
        lambda nhom: QUY_TAC_GIU if nhom in NHOM_DUOC_GIU else QUY_TAC_LOAI
    )
    bang["YNghiaNhom"] = bang["NhomMa"].map(Y_NGHIA_NHOM)
    bang["TongTien"] = bang["TongTien"].round(2)
    return bang.sort_values(["SoDong"], ascending=False).reset_index(drop=True)


def thong_ke_truoc_sau(du_lieu_truoc, du_lieu_sau):
    """Bảng so sánh số lượng trước và sau khi loại dòng không phải sản phẩm."""
    def tom_tat(bang):
        san_pham = bang[bang["StockCode"].map(phan_loai_ma_san_pham).isin(NHOM_DUOC_GIU)]
        return {
            "SoDong": len(bang),
            "SoHoaDon": bang["InvoiceNo"].nunique(),
            "SoMaSanPhamKhacNhau": san_pham["StockCode"].map(chuan_hoa_ma).nunique(),
            "SoKhachHang": bang["CustomerID"].nunique(),
            "TongSoLuong": int(bang["Quantity"].sum()),
            "TongTien": round(float((bang["Quantity"] * bang["UnitPrice"]).sum()), 2),
        }

    truoc, sau = tom_tat(du_lieu_truoc), tom_tat(du_lieu_sau)
    bang = pd.DataFrame({"ChiSo": list(truoc), "Truoc": list(truoc.values()), "Sau": list(sau.values())})
    bang["ChenhLech"] = bang["Sau"] - bang["Truoc"]
    return bang


def xu_ly_ma_dac_biet(du_lieu, giu_cot_phu=False):
    """
    Loại các dòng không phải sản phẩm thật (phí vận chuyển, phí dịch vụ, chiết khấu,
    điều chỉnh thủ công, hàng mẫu, voucher). Giữ sản phẩm thật, kể cả mã ngoài mẫu.

    Tham số
        du_lieu      DataFrame gốc có đủ 8 cột của Online Retail.
        giu_cot_phu  True nếu muốn giữ thêm hai cột NhomMa và LaSanPham.
    Trả về
        DataFrame mới, không sửa du_lieu.
    """
    co_nhom = gan_nhom_ma(du_lieu)
    sach = co_nhom[co_nhom["LaSanPham"]]
    if not giu_cot_phu:
        sach = sach.drop(columns=["NhomMa", "LaSanPham"])
    return sach.reset_index(drop=True)



def tinh_dac_trung_san_pham(du_lieu):
    """
    Tính ba đặc trưng cho từng khách hàng, chỉ dựa trên dòng sản phẩm thật.

    SoSanPhamKhacNhau  số StockCode sản phẩm khác nhau đã mua
    TongSoLuong        tổng Quantity của dòng sản phẩm
    TongChiTieu        tổng Quantity x UnitPrice của dòng sản phẩm

    Phí vận chuyển, phí dịch vụ và chiết khấu không cộng vào TongChiTieu.
    Việc xử lý hóa đơn hủy và hoàn trả do NV2 quyết định; hàm này chỉ cộng
    những gì còn lại trong du_lieu.
    """
    co_nhom = gan_nhom_ma(du_lieu)
    san_pham = co_nhom[co_nhom["LaSanPham"] & co_nhom["CustomerID"].notna()].copy()
    san_pham["MaChuanHoa"] = san_pham["StockCode"].map(chuan_hoa_ma)
    san_pham["ThanhTien"] = san_pham["Quantity"] * san_pham["UnitPrice"]
    return san_pham.groupby("CustomerID").agg(
        SoSanPhamKhacNhau=("MaChuanHoa", "nunique"),
        TongSoLuong=("Quantity", "sum"),
        TongChiTieu=("ThanhTien", "sum"),
    ).reset_index()



def doc_du_lieu_goc(duong_dan):
    """Đọc file gốc, ép InvoiceNo và StockCode về chuỗi để không mất mã dạng chữ."""
    return pd.read_excel(duong_dan, dtype={"InvoiceNo": str, "StockCode": str})


def chay_chinh(duong_dan_file_goc, thu_muc_dau_ra):
    thu_muc = Path(thu_muc_dau_ra)
    thu_muc.mkdir(parents=True, exist_ok=True)

    du_lieu_goc = doc_du_lieu_goc(duong_dan_file_goc)
    du_lieu_sach = xu_ly_ma_dac_biet(du_lieu_goc)

    bao_cao = thong_ke_ma_dac_biet(du_lieu_goc)
    bao_cao.to_csv(thu_muc / "special_stockcode_report.csv", index=False, encoding="utf-8-sig")

    so_sanh = thong_ke_truoc_sau(du_lieu_goc, du_lieu_sach)
    so_sanh.to_csv(thu_muc / "special_stockcode_before_after.csv", index=False, encoding="utf-8-sig")

    print(f"Số dòng trước xử lý: {len(du_lieu_goc):,}")
    print(f"Số dòng sau xử lý:   {len(du_lieu_sach):,}")
    print(f"Số dòng bị loại:     {len(du_lieu_goc) - len(du_lieu_sach):,}")
    print()
    print(so_sanh.to_string(index=False))
    print()
    print(bao_cao[["MaSanPham", "NhomMa", "SoDong", "QuyTac"]].to_string(index=False))
    return du_lieu_sach


if __name__ == "__main__":
    file_goc = sys.argv[1] if len(sys.argv) > 1 else "Online Retail.xlsx"
    thu_muc_ra = sys.argv[2] if len(sys.argv) > 2 else "ket_qua"
    chay_chinh(file_goc, thu_muc_ra)
