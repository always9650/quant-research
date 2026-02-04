def load_txt_as_set(path: str) -> set[str]:
    with open(path, "r", encoding="utf-8") as f:
        return {
            line.strip()
            for line in f
            if line.strip()  # 忽略空行
        }

# 讀取 A, B 兩個檔案
set_a = load_txt_as_set("./Datas/processed_columns.txt")
set_b = load_txt_as_set("./Datas/temp.txt")

# 非交集（對稱差集）
non_intersection = set_a.symmetric_difference(set_b)

# 若希望輸出為排序後清單
result = sorted(non_intersection)

# 顯示結果
for name in result:
    print(name)
