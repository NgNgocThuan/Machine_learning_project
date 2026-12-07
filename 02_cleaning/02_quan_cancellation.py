import pandas as pd
import numpy as np


def phan_loai_va_xu_ly_huy(du_lieu_goc, giu_don_huy_de_tinh_tien=True):
    du_lieu = du_lieu_goc.copy()
    du_lieu['InvoiceNo'] = du_lieu['InvoiceNo'].astype(str).str.strip()

    la_ma_huy = du_lieu['InvoiceNo'].str.startswith('C', na=False)
    la_so_luong_am = du_lieu['Quantity'] < 0
    la_so_luong_duong = du_lieu['Quantity'] > 0

    dieu_kien = [
        la_ma_huy & la_so_luong_am,
        (~la_ma_huy) & la_so_luong_am,
        (~la_ma_huy) & la_so_luong_duong
    ]
    nhan_phan_loai = [
        'Huy_Don_Hoan_Tra',
        'Dieu_Chinh_Kho',
        'Mua_Hang_Hop_Le'
    ]

    du_lieu['LoaiGiaoDich'] = np.select(dieu_kien, nhan_phan_loai, default='Bat_Thuong_Khac')
    du_lieu['TinhDonHang'] = np.where(du_lieu['LoaiGiaoDich'] == 'Mua_Hang_Hop_Le', 1, 0)

    if giu_don_huy_de_tinh_tien:
        du_lieu_sach = du_lieu[du_lieu['LoaiGiaoDich'].isin(['Mua_Hang_Hop_Le', 'Huy_Don_Hoan_Tra'])].copy()
    else:
        du_lieu_sach = du_lieu[du_lieu['LoaiGiaoDich'] == 'Mua_Hang_Hop_Le'].copy()

    return du_lieu_sach


def tao_bao_cao_huy_don(duong_dan_file_goc, duong_dan_bao_cao_csv):
    du_lieu_goc = pd.read_excel(duong_dan_file_goc)

    bang_tam = du_lieu_goc.copy()
    bang_tam['MaHoaDon_Chuoi'] = bang_tam['InvoiceNo'].astype(str).str.strip()
    bang_tam['ThanhTien'] = bang_tam['Quantity'] * bang_tam['UnitPrice']

    la_ma_c = bang_tam['MaHoaDon_Chuoi'].str.startswith('C', na=False)
    la_am = bang_tam['Quantity'] < 0
    la_duong = bang_tam['Quantity'] > 0

    bang_tam['NhomGiaoDich'] = np.select(
        [la_ma_c & la_am, (~la_ma_c) & la_am, (~la_ma_c) & la_duong],
        ['Huy don / Hoan tra (Ma C, Qty < 0)', 'Dieu chinh kho / Loi (Khong ma C, Qty < 0)',
         'Mua hang hop le (Qty > 0)'],
        default='Bat thuong khac (Ma C nhung Qty >= 0 hoac Qty = 0)'
    )

    danh_sach_mua = bang_tam[bang_tam['NhomGiaoDich'] == 'Mua hang hop le (Qty > 0)'].copy()
    danh_sach_huy = bang_tam[bang_tam['NhomGiaoDich'] == 'Huy don / Hoan tra (Ma C, Qty < 0)'].copy()
    danh_sach_huy['SoLuongTuyetDoi'] = danh_sach_huy['Quantity'].abs()

    ket_qua_doi_chieu = pd.merge(
        danh_sach_huy,
        danh_sach_mua,
        left_on=['CustomerID', 'StockCode', 'SoLuongTuyetDoi'],
        right_on=['CustomerID', 'StockCode', 'Quantity'],
        suffixes=('_huy', '_mua'),
        how='inner'
    )

    doi_chieu_hop_le = ket_qua_doi_chieu[ket_qua_doi_chieu['InvoiceDate_huy'] >= ket_qua_doi_chieu['InvoiceDate_mua']]
    so_dong_khop_don_goc = len(
        doi_chieu_hop_le[['MaHoaDon_Chuoi_huy', 'StockCode', 'Quantity_huy', 'InvoiceDate_huy']].drop_duplicates())

    danh_sach_dong_bao_cao = []
    tong_so_dong = len(bang_tam)

    for ten_nhom, nhom_du_lieu in bang_tam.groupby('NhomGiaoDich'):
        so_dong = len(nhom_du_lieu)
        ty_le = round((so_dong / tong_so_dong) * 100, 4)
        so_hoa_don = nhom_du_lieu['MaHoaDon_Chuoi'].nunique()
        co_ma_kh = nhom_du_lieu['CustomerID'].notna().sum()
        thieu_ma_kh = nhom_du_lieu['CustomerID'].isna().sum()
        tong_so_luong = nhom_du_lieu['Quantity'].sum()
        tong_gia_tri = round(nhom_du_lieu['ThanhTien'].sum(), 2)

        if 'Huy don' in ten_nhom:
            so_khop = so_dong_khop_don_goc
            quyet_dinh = 'Giu lai voi nhan Huy_Don_Hoan_Tra de tinh doanh thu rong'
        elif 'Mua hang' in ten_nhom:
            so_khop = 0
            quyet_dinh = 'Giu lai (Giao dich mua hop le)'
        else:
            so_khop = 0
            quyet_dinh = 'Loai bo (Khong phai giao dich khach hang)'

        danh_sach_dong_bao_cao.append({
            'Phan_Loai_Giao_Dich': ten_nhom,
            'So_Luong_Dong': so_dong,
            'Ty_Le_Phan_Tram': ty_le,
            'So_Hoa_Don_Duy_Nhat': so_hoa_don,
            'So_Dong_Co_CustomerID': co_ma_kh,
            'So_Dong_Thieu_CustomerID': thieu_ma_kh,
            'So_Dong_Doi_Chieu_Duoc_Don_Goc': so_khop,
            'Tong_So_Luong_San_Pham': tong_so_luong,
            'Tong_Gia_Tri_Giao_Dich': tong_gia_tri,
            'Quy_Tac_Xu_Ly': quyet_dinh
        })

    bang_bao_cao = pd.DataFrame(danh_sach_dong_bao_cao)
    bang_bao_cao.to_csv(duong_dan_bao_cao_csv, index=False, encoding='utf-8-sig')

    du_lieu_sau_xu_ly = phan_loai_va_xu_ly_huy(du_lieu_goc, giu_don_huy_de_tinh_tien=True)
    return bang_bao_cao, du_lieu_sau_xu_ly


if __name__ == '__main__':
    ten_file_goc = 'Online Retail.xlsx'
    ten_file_bao_cao = 'cancellation_report.csv'

    bao_cao, du_lieu_da_loc = tao_bao_cao_huy_don(ten_file_goc, ten_file_bao_cao)
    print(bao_cao.to_string(index=False))
    print("Tong so dong ban dau:", len(pd.read_excel(ten_file_goc)))
    print("Tong so dong sau xu ly:", len(du_lieu_da_loc))
