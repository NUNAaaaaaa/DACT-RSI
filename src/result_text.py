"""汇总独立测试集上两种采集策略的差异。"""


def summary(row, *, cached):
    count = row['win'] + row['tie'] + row['loss']
    source = '已保存的逐图结果' if cached else '本次搜索结果'
    return (
        f"独立测试集（{count:,} 张地图，DACT 搜索 {row['steps']:,} 步）\n\n"
        f"平均缩短率差（递归采集 − 固定采集）为 {row['pp']:+.6f} 个百分点。\n"
        f"95% 置信区间为 [{row['low95']:.6f}, {row['high95']:.6f}] 个百分点。\n\n"
        f"与固定采集相比，递归采集在 {row['win']:,} 张地图上路线更短，"
        f"在 {row['tie']:,} 张地图上持平，在 {row['loss']:,} 张地图上路线更长。\n\n"
        f"数据来源　{source}\n"
    )
