import pandas as pd
import random

def generate_large_dataset(file_path='data/raw_data.csv', num_users=100, num_interactions=1000):
    users = [f"User_{i}" for i in range(num_users)]
    
    # لیست جملات نمونه برای شبیه‌سازی احساسات مختلف
    positive_texts = [
        "I really love your content!", "Great job on the last post.", 
        "I totally agree with you.", "This is amazing, thanks for sharing.",
        "You are doing a wonderful job!", "I enjoy following your updates."
    ]
    negative_texts = [
        "I completely disagree with this.", "This is a terrible take.",
        "I don't like how you explain things.", "Stop spreading misinformation.",
        "This is very disappointing.", "I'm not a fan of this approach."
    ]
    neutral_texts = [
        "Interesting point of view.", "Can you explain more?",
        "I saw this yesterday.", "Thanks for the information.",
        "What do others think about this?", "Check out the link in bio."
    ]

    data = []
    
    print(f"building dataset with{num_interactions} interactions")

    for _ in range(num_interactions):
        u = random.choice(users)
        v = random.choice(users)
        
        while u == v: # prete
            v = random.choice(users)
            
        # انتخاب نوع متن به صورت تصادفی
        rand_val = random.random()
        if rand_val < 0.4:
            text = random.choice(positive_texts)
        elif rand_val < 0.7:
            text = random.choice(neutral_texts)
        else:
            text = random.choice(negative_texts)
            
        data.append([u, v, text])

    # ساخت دیتافریم و ذخیره در فایل CSV
    df = pd.DataFrame(data, columns=['user', 'target', 'text'])
    df.to_csv(file_path, index=False)
    print(f"دیتاست با موفقیت در مسیر {file_path} ذخیره شد.")

if __name__ == "__main__":
    import os
    # ایجاد پوشه data اگر وجود ندارد
    if not os.path.exists('data'):
        os.makedirs('data')
        
    generate_large_dataset()
