import pandas as pd
from sklearn.model_selection import train_test_split

YTC_df = pd.read_csv("YTClickbait21K.csv")
YTC_df = YTC_df.rename(columns={"final_label": "labels"})
YTC_df = YTC_df[["labels", "title"]]

train_val, test = train_test_split(YTC_df, test_size=0.10)
train, val      = train_test_split(train_val, test_size=1/9)

train.to_csv("YTC_train.csv", index=False)
val.to_csv("YTC_val.csv",   index=False)
test.to_csv("YTC_test.csv",  index=False)

BB_columns = ["title_debiased", "description_debiased", "thumbnail", "channel_url", "commentCount", "dislikeCount", "ai_labeled", "auto_labeled"]

BB_df = pd.read_excel("BaitBuster-Bangla.xlsx")
BB_df = BB_df.rename(columns={"auto_labeled": "labels"})
BB_df = BB_df[["labels", "title"]]
BB_df["labels"] = BB_df["labels"].map({"Clickbait": 1, "Not Clickbait": 0})

train_val, test = train_test_split(BB_df, test_size=0.10)
train, val      = train_test_split(train_val, test_size=1/9)

train.to_csv("BB_train.csv", index=False)
val.to_csv("BB_val.csv",   index=False)
test.to_csv("BB_test.csv",  index=False)

BBS_df =BB_df.sample(n=21238).reset_index(drop=True)

train_val, test = train_test_split(BBS_df, test_size=0.10)
train, val      = train_test_split(train_val, test_size=1/9)

train.to_csv("BBS_train.csv", index=False)
val.to_csv("BBS_val.csv",   index=False)
test.to_csv("BBS_test.csv",  index=False)
							
