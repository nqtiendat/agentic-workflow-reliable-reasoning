import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def plot_benchmark_results(csv_file):
    # Đọc file kết quả
    try:
        df = pd.read_csv(csv_file)
    except:
        print("Không tìm thấy file CSV. Hãy chắc chắn bạn đã chạy benchmark.py")
        return

    # Cấu hình giao diện biểu đồ
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(12, 6))

    # 1. Biểu đồ phân bố điểm Faithfulness
    plt.subplot(1, 2, 1)
    sns.histplot(df['final_faithfulness'], bins=5, kde=True, color="skyblue")
    plt.title('Phân bố điểm Faithfulness (Độ trung thực)')
    plt.xlabel('Score (0.0 - 1.0)')
    plt.ylabel('Số lượng mẫu')
    plt.axvline(x=df['final_faithfulness'].mean(), color='red', linestyle='--', label=f"Trung bình: {df['final_faithfulness'].mean():.2f}")
    plt.legend()

    # 2. Biểu đồ mối quan hệ giữa Số vòng lặp và Kết quả
    plt.subplot(1, 2, 2)
    sns.boxplot(x='faithful_bool', y='iterations', data=df, palette="Set2")
    plt.title('Số vòng lặp cần thiết để đạt kết quả')
    plt.xlabel('Đạt chuẩn (True/False)')
    plt.ylabel('Số Iterations')
    
    plt.tight_layout()
    plt.savefig('rag_benchmark_analysis.png')
    print("Đã lưu biểu đồ vào file 'rag_benchmark_analysis.png'")
    plt.show()

if __name__ == "__main__":
    plot_benchmark_results("benchmark_results_ollama.csv")